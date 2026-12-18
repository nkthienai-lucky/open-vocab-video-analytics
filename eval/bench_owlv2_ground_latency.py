"""Interleaved latency of `Owlv2Adapter.ground()` configurations, with an output comparison.

Every arm sees the same preloaded DAVIS dev frames. Arms are interleaved frame by frame and their
order rotates, so clock and thermal drift hit all of them alike. Outputs of the first repeat are
compared against the first arm: same detections in the same order, and if so how far apart their
scores and boxes are. An arm with `"rev"` runs `adapters/owlv2.py` as committed at that revision.

    PYTHONPATH=src:. python -m eval.bench_owlv2_ground_latency --out <new.json> \
        --arm base='{"engine": "owlv2_vision_fp16.engine"}' \
        --arm other='{"engine": "owlv2_vision_fp16.engine", "adapter": {"max_detections": 20}}'
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eval import davis_quality_common as common
from ov_analytics.adapters import owlv2
from ov_analytics.schemas import OpenVocabDetection

MODELS = common.REPO_ROOT / "data" / "models"
SPLIT = common.SPLIT_PATH.with_name("split_recall.json")


def describe(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(arr.mean()), 3),
    }


def compare_outputs(
    reference: Sequence[Sequence[OpenVocabDetection]],
    other: Sequence[Sequence[OpenVocabDetection]],
) -> dict[str, Any]:
    """How far `other` is from `reference`, frame by frame. Objectness is not compared."""
    identical = same_labels = 0
    max_score = max_box = 0.0
    ref_boxes = other_boxes = 0
    for ref, got in zip(reference, other, strict=True):
        ref_boxes += len(ref)
        other_boxes += len(got)
        if [d.prompt_index for d in ref] != [d.prompt_index for d in got]:
            continue
        same_labels += 1
        score_diff = max((abs(a.conf - b.conf) for a, b in zip(ref, got, strict=True)), default=0.0)
        box_diff = max(
            (
                abs(x - y)
                for a, b in zip(ref, got, strict=True)
                for x, y in zip(a.xyxy, b.xyxy, strict=True)
            ),
            default=0.0,
        )
        identical += score_diff == 0.0 and box_diff == 0.0
        max_score = max(max_score, score_diff)
        max_box = max(max_box, box_diff)
    return {
        "frames": len(reference),
        "frames_bitwise_identical": identical,
        "frames_with_same_labels_in_same_order": same_labels,
        "max_abs_score_diff_on_those_frames": max_score,
        "max_abs_box_diff_px_on_those_frames": max_box,
        "detections": {"reference": ref_boxes, "arm": other_boxes},
    }


def build_adapter(spec: dict[str, Any]) -> Any:
    runner = owlv2.open_owlv2_vision_runner(MODELS / str(spec["engine"]))
    revision = spec.get("rev")
    module: Any = owlv2 if revision is None else common.owlv2_module_at(str(revision))
    adapter = module.Owlv2Adapter(vision_runner=runner, **dict(spec.get("adapter", {})))
    adapter.load()
    return adapter


def _parse_arm(raw: str) -> tuple[str, dict[str, Any]]:
    name, _, payload = raw.partition("=")
    if not name or not payload:
        raise argparse.ArgumentTypeError(f"expected name=<json>, got {raw!r}")
    return name, dict(json.loads(payload))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", type=_parse_arm, action="append", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--frames-per-video", type=int, default=12)
    parser.add_argument("--threshold", type=float, default=0.18)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")

    cv2.setNumThreads(1)
    vocabulary = tuple(common.load_queries()["index_vocabulary"])
    names = sorted(common.load_split(SPLIT)["dev"])
    frames: list[np.ndarray] = []
    for name in names:
        sequence = common.load_sequence(name)
        count = len(sequence.frame_paths)
        step = max(1, count // args.frames_per_video)
        frames.extend(
            sequence.read_frame(i) for i in range(0, count, step)[: args.frames_per_video]
        )

    adapters = {name: build_adapter(spec) for name, spec in args.arm}
    order = list(adapters)
    for adapter in adapters.values():
        for frame in frames[:15]:
            adapter.ground(frame, vocabulary, score_threshold=args.threshold)

    runs: dict[str, list[dict[str, float]]] = {name: [] for name in order}
    outputs: dict[str, list[list[OpenVocabDetection]]] = {name: [] for name in order}
    for repeat in range(args.repeats):
        times: dict[str, list[float]] = {name: [] for name in order}
        for idx, frame in enumerate(frames):
            shift = (idx + repeat) % len(order)
            for name in order[shift:] + order[:shift]:
                t0 = time.perf_counter()
                dets = adapters[name].ground(frame, vocabulary, score_threshold=args.threshold)
                times[name].append((time.perf_counter() - t0) * 1e3)
                if repeat == 0:
                    outputs[name].append(dets)
        for name in order:
            runs[name].append(describe(times[name]))
            print(f"repeat {repeat} {name}: {runs[name][-1]}", flush=True)

    summary = {
        name: {
            key: round(statistics.median(r[key] for r in results), 3)
            for key in ("p50_ms", "p95_ms", "mean_ms")
        }
        for name, results in runs.items()
    }
    reference = order[0]
    probe = owlv2.CudaProbe()
    report = {
        "benchmark": "Owlv2Adapter.ground() latency, interleaved arms",
        "provenance": common.provenance(SPLIT),
        "environment": {"gpu": probe.device_name, "torch": probe.torch_version},
        "protocol": {
            "frames": len(frames),
            "videos": f"{len(names)} dev videos of split_recall.json, evenly spaced frames",
            "prompts": len(vocabulary),
            "score_threshold": args.threshold,
            "repeats": args.repeats,
            "summary": "median over repeats",
            "arms": dict(args.arm),
        },
        "summary": summary,
        "runs": runs,
        "outputs_vs_first_arm": {
            name: compare_outputs(outputs[reference], outputs[name]) for name in order[1:]
        },
    }
    common.write_artifact(args.out, report)
    print(json.dumps({"summary": summary, "outputs": report["outputs_vs_first_arm"]}, indent=2))


if __name__ == "__main__":
    main()
