"""Per-frame latency of `HotPathPipeline` on the TensorRT FP16 path, without any cache.

OWLv2 and SigLIP 2 vision run on the committed FP16 engines, like `ops/demo_server.py`. Each
configuration processes the same DAVIS frames with synchronous grounding and synchronous embedding,
so `process_frame` wall time includes everything a frame costs. Frame decoding is excluded.
Configurations are interleaved inside each repeat to spread thermal and clock drift over both.

    PYTHONPATH=src:. python -m eval.bench_davis_hot_path_latency \
        --config baseline='{}' --out <new.json>
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from cv_edge_sdk.ingest.protocol import VideoFrame

from eval import davis_quality_common as common
from ov_analytics.adapters.owlv2 import Owlv2Adapter
from ov_analytics.adapters.siglip2 import Siglip2Encoder
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline import hot_path
from ov_analytics.runtime import Siglip2EdgeVisionEncoder, TrtMultiTensorRunner

MODELS = common.REPO_ROOT / "data" / "models"


class _CountingGrounder:
    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls = 0
        self.estimated_vram_mb = 0

    def enable_objectness(self) -> None:
        self._inner.enable_objectness()

    def ground(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return self._inner.ground(*args, **kwargs)


def _parse_config(raw: str) -> tuple[str, dict[str, Any]]:
    name, _, payload = raw.partition("=")
    if not name or not payload:
        raise argparse.ArgumentTypeError(f"expected name=<pipeline overrides json>, got {raw!r}")
    return name, dict(json.loads(payload))


def _run_once(
    names: list[str],
    overrides: dict[str, Any],
    grounder: _CountingGrounder,
    encoder: Any,
    vocabulary: tuple[str, ...],
) -> dict[str, Any]:
    frame_ms: list[float] = []
    grounder.calls = 0
    for name in names:
        sequence = common.load_sequence(name)
        frames = [sequence.read_frame(i) for i in range(len(sequence.frame_paths))]
        pipeline_overrides = dict(overrides)
        tracker_overrides = pipeline_overrides.pop("tracker", {})
        config = common.build_pipeline_config(
            name,
            lag=0,
            pipeline_overrides=pipeline_overrides,
            tracker_overrides=tracker_overrides,
        )
        with common.scratch_dir() as tmp:
            index = SemanticVideoIndex(Path(tmp) / "index.sqlite3", max_entries=None)
            try:
                with hot_path.HotPathPipeline(
                    config,
                    grounder=grounder,
                    encoder=encoder,
                    index=index,
                    tracker_backend="rust",
                    publish_jpeg=False,
                ) as pipeline:
                    for idx, image in enumerate(frames):
                        frame = VideoFrame(
                            frame_idx=idx,
                            ts_ms=int(idx * 1000 / common.DAVIS_FPS),
                            frame_bgr=image,
                            cam_id=name,
                        )
                        t0 = time.perf_counter()
                        pipeline.process_frame(frame, vocabulary)
                        frame_ms.append((time.perf_counter() - t0) * 1e3)
            finally:
                index.close()
    arr = np.asarray(frame_ms)
    return {
        "frames": len(frame_ms),
        "grounding_calls": grounder.calls,
        "grounding_calls_per_frame": round(grounder.calls / len(frame_ms), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(arr.mean()), 2),
        "fps": round(1000.0 / float(arr.mean()), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        type=_parse_config,
        action="append",
        required=True,
        help=(
            "name=<PipelineConfig overrides as JSON>, with tracker preset overrides under "
            "'tracker'; repeat for several configurations"
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")

    cv2.setNumThreads(1)
    names = sorted(common.load_split()["dev"])
    vocabulary = tuple(common.load_queries()["index_vocabulary"])
    owl_runner = TrtMultiTensorRunner(
        MODELS / "owlv2_vision_fp16.engine", backend_name="trt_fp16", strict_meta=True
    )
    owl = Owlv2Adapter(vision_runner=owl_runner)
    owl.load()
    text_encoder = Siglip2Encoder(device="cpu", batch_size=8, estimated_vram_mb=0)
    text_encoder.load()
    encoder = Siglip2EdgeVisionEncoder(
        MODELS / "siglip2_vision_fp16.engine",
        backend="trt_fp16",
        require_cuda=True,
        batch_size=8,
        verify_sha256=True,
        strict_meta=True,
        estimated_vram_mb=0,
        text_encoder=text_encoder,
    )
    encoder.load()
    grounder = _CountingGrounder(owl)

    warmup = common.load_sequence(names[0]).read_frame(0)
    for _ in range(5):
        owl.ground(warmup, vocabulary, score_threshold=0.18)
        encoder.encode_crops([warmup[:224, :224]])

    runs: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in args.config}
    for repeat in range(args.repeats):
        for name, overrides in args.config:
            result = _run_once(names, overrides, grounder, encoder, vocabulary)
            runs[name].append(result)
            print(f"repeat {repeat} {name}: {json.dumps(result)}", flush=True)

    summary = {
        name: {
            key: round(statistics.median(r[key] for r in results), 4)
            for key in ("grounding_calls_per_frame", "p50_ms", "p95_ms", "mean_ms", "fps")
        }
        for name, results in runs.items()
    }
    report = {
        "benchmark": "HotPathPipeline per-frame latency, OWLv2 + SigLIP 2 vision on TRT FP16",
        "provenance": common.provenance(),
        "protocol": {
            "sequences": names,
            "frames": "all frames of the 15 dev sequences of split.json, preloaded",
            "grounding": "synchronous",
            "embedding": "synchronous",
            "repeats": args.repeats,
            "summary": "median over repeats",
            "configs": {name: overrides for name, overrides in args.config},
        },
        "summary": summary,
        "runs": runs,
    }
    common.write_artifact(args.out, report)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
