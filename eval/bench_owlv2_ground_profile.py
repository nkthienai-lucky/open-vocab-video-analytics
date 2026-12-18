"""Where the time of one `Owlv2Adapter.ground()` call goes on the TensorRT FP16 path.

Two passes over the same preloaded DAVIS dev frames. The first times `ground()` as the pipeline
calls it. The second wraps the stages of the call and synchronises the device around each one, so
a stage is charged for the GPU work it launches; the synchronisation itself makes that pass
slower, which is why the two totals are reported separately. JPEG decoding happens before
`ground()` and is timed on its own.

    PYTHONPATH=src:. python -m eval.bench_owlv2_ground_profile --out <new.json>
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eval import davis_quality_common as common
from ov_analytics.adapters import owlv2
from ov_analytics.runtime import TrtMultiTensorRunner

MODELS = common.REPO_ROOT / "data" / "models"
SPLIT = common.SPLIT_PATH.with_name("split_recall.json")


def describe(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(arr.mean()), 3),
    }


class StageTimer:
    """Accumulates synchronised wall time per named stage for the call in flight."""

    def __init__(self, probe: owlv2.CudaProbe) -> None:
        self._probe = probe
        self._current: dict[str, float] = defaultdict(float)
        self.calls: list[dict[str, float]] = []

    def wrap(self, stage: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def timed(*args: Any, **kwargs: Any) -> Any:
            self._probe.synchronize()
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            self._probe.synchronize()
            self._current[stage] += (time.perf_counter() - t0) * 1e3
            return out

        return timed

    def finish_call(self, total_ms: float) -> None:
        row = dict(self._current)
        row["unattributed"] = total_ms - sum(row.values())
        row["total"] = total_ms
        self.calls.append(row)
        self._current.clear()


def _instrument(adapter: Any, timer: StageTimer) -> None:
    owlv2._preprocess_owlv2_bgr_to_cuda_tensor = timer.wrap(
        "h2d_resize_pad_normalize", owlv2._preprocess_owlv2_bgr_to_cuda_tensor
    )
    owlv2.filter_and_nms_detections = timer.wrap("nms", owlv2.filter_and_nms_detections)
    adapter._run_vision_tensor_locked = timer.wrap(
        "vision_engine_with_box_head", adapter._run_vision_tensor_locked
    )
    adapter._get_cached_text_features = timer.wrap(
        "text_embedding_cache_lookup", adapter._get_cached_text_features
    )
    adapter._model.class_predictor = timer.wrap("class_head", adapter._model.class_predictor)
    adapter._with_objectness = timer.wrap("objectness_head", adapter._with_objectness)
    adapter._post_fn = timer.wrap("hf_postprocess", adapter._post_fn)
    adapter._append_post_result_detections = timer.wrap(
        "d2h_and_detection_objects", adapter._append_post_result_detections
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=MODELS / "owlv2_vision_fp16.engine")
    parser.add_argument("--videos", type=int, default=10)
    parser.add_argument("--frames-per-video", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=0.18)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")

    cv2.setNumThreads(1)
    vocabulary = tuple(common.load_queries()["index_vocabulary"])
    names = sorted(common.load_split(SPLIT)["dev"])[: args.videos]
    frames: list[np.ndarray] = []
    decode_ms: list[float] = []
    for name in names:
        sequence = common.load_sequence(name)
        for idx in range(min(args.frames_per_video, len(sequence.frame_paths))):
            t0 = time.perf_counter()
            frames.append(sequence.read_frame(idx))
            decode_ms.append((time.perf_counter() - t0) * 1e3)

    runner = TrtMultiTensorRunner(args.engine, backend_name="trt_fp16", strict_meta=True)
    # The stages wrapped below belong to the ordinary path; the CUDA-graph path has none of them.
    adapter = owlv2.Owlv2Adapter(vision_runner=runner, fast_path=False)
    adapter.load()
    probe = owlv2.CudaProbe()

    def ground(frame: np.ndarray) -> Any:
        return adapter.ground(frame, vocabulary, score_threshold=args.threshold)

    for frame in frames[:20]:
        ground(frame)

    plain_ms: list[float] = []
    detections = 0
    for frame in frames:
        t0 = time.perf_counter()
        detections += len(ground(frame))
        plain_ms.append((time.perf_counter() - t0) * 1e3)

    h2d_ms: list[float] = []
    for frame in frames:
        probe.synchronize()
        t0 = time.perf_counter()
        probe.upload(frame)
        probe.synchronize()
        h2d_ms.append((time.perf_counter() - t0) * 1e3)

    implicit_syncs = probe.implicit_sync_count(lambda: ground(frames[0]))
    engine_only = describe(probe.engine_execute_ms(runner, (1, 3, 960, 960)))

    timer = StageTimer(probe)
    _instrument(adapter, timer)
    for frame in frames:
        probe.synchronize()
        t0 = time.perf_counter()
        ground(frame)
        probe.synchronize()
        timer.finish_call((time.perf_counter() - t0) * 1e3)

    stage_names = sorted({k for row in timer.calls for k in row} - {"total", "unattributed"})
    stages = {
        stage: describe([row.get(stage, 0.0) for row in timer.calls])
        for stage in (*stage_names, "unattributed", "total")
    }
    report = {
        "benchmark": "Owlv2Adapter.ground() stage profile, TensorRT FP16 vision engine",
        "provenance": common.provenance(SPLIT),
        "environment": {
            "gpu": probe.device_name,
            "torch": probe.torch_version,
        },
        "protocol": {
            "engine": args.engine.name,
            "frames": len(frames),
            "videos": names,
            "prompts": len(vocabulary),
            "score_threshold": args.threshold,
            "note": (
                "stages are synchronised wall time from a second, instrumented pass; "
                "ground_uninstrumented is the call as the pipeline makes it"
            ),
        },
        "jpeg_decode_outside_ground": describe(decode_ms),
        "ground_uninstrumented": describe(plain_ms),
        "detections_per_call": round(detections / len(frames), 3),
        "stages_synchronised": stages,
        "h2d_uint8_frame_alone": describe(h2d_ms),
        "engine_execute_alone_cuda_events": engine_only,
        "implicit_torch_sync_points_one_call": implicit_syncs,
    }
    common.write_artifact(args.out, report)
    print(f"ground (uninstrumented): {report['ground_uninstrumented']}")
    for stage, row in stages.items():
        print(f"  {stage:32s} {row}")
    print(f"engine alone: {engine_only}; h2d: {report['h2d_uint8_frame_alone']}")
    print(f"decode: {report['jpeg_decode_outside_ground']}; implicit syncs: {implicit_syncs}")


if __name__ == "__main__":
    main()
