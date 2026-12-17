"""Pipeline-level accuracy of one CPU edge arm on the DAVIS recall protocol.

`HotPathPipeline` with keyframe interval 2 over every video of a split, at fixed detection lags, and
once more with the absent-class prompts. Scores are raw, or mapped with the operating point from the
dev comparison (dev) or from the frozen selection (test). Detections and embeddings are memoised on
disk, so an interrupted run continues cheaply.

    PYTHONPATH=src:. python -m eval.bench_cpu_edge_tracking --arm owlvit768_card --split dev \
        --score-maps docs/benchmarks/cpu_edge_dev_comparison.json --lags 0 16 --out <new.json>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2

from eval import cpu_edge_arms as arms
from eval import davis_quality_common as common
from eval.bench_davis_absent_prompts import ABSENT_PROMPTS, _NullEncoder
from eval.cpu_edge_freeze import require_frozen
from ov_analytics.eval_metrics.tracking_eval import (
    TrackingCounts,
    score_tracking_sequence,
    summarize_tracking,
)
from ov_analytics.index.semantic_store import SemanticVideoIndex

SPLIT = common.SPLIT_PATH.with_name("split_recall.json")
PIPELINE = {"keyframe_interval": 2}


def _anchors(args: argparse.Namespace) -> list[list[float]] | None:
    if args.raw:
        return None
    anchors: list[list[float]] | None
    if args.split == "test":
        frozen = require_frozen(args.arm)
        roles = [frozen[r] for r in ("B", "selected") if frozen.get(r)]
        matching = [r for r in roles if r["arm"] == args.arm]
        if not matching:
            raise SystemExit(f"{args.arm} has no frozen score map; run it with --raw")
        anchors = matching[0]["score_map"]
    else:
        if args.score_maps is None:
            raise SystemExit("--score-maps is required unless --raw is given")
        anchors = json.loads(args.score_maps.read_text())["arms"][args.arm]["score_map"]
    if anchors is None:
        raise SystemExit(f"{args.arm} has no operating point t*; run it with --raw")
    return anchors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", choices=arms.arm_names(), required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lags", type=int, nargs="+", required=True)
    parser.add_argument("--raw", action="store_true", help="feed raw scores to the pipeline")
    parser.add_argument("--score-maps", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0", help="device of the SigLIP 2 encoder")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")
    if args.split == "test":
        require_frozen(args.arm)

    cv2.setNumThreads(1)
    t0 = time.perf_counter()
    anchors = _anchors(args)
    arm = arms.get_arm(args.arm)
    fingerprint = arm.fingerprint()

    def factory(*, device: str, **_kwargs: Any) -> Any:
        grounder = arm.build(arms.THREADS)
        return grounder if anchors is None else arms.Mapped(grounder, anchors)

    names = sorted(common.load_split(SPLIT)[args.split])
    vocabulary = tuple(common.load_queries()["index_vocabulary"])
    grounder = common.CachedGrounder(
        kwargs={"cpu_edge_arm": args.arm, "model": fingerprint, "score_map": anchors},
        device="cpu",
        cache_path=common.CACHE_DIR / "cpu_edge_detections.sqlite3",
        factory=factory,
    )
    encoder = common.CachedEncoder(
        device=args.device, cache_path=common.CACHE_DIR / "embeddings.sqlite3"
    )
    lags: dict[str, Any] = {}
    absent: dict[str, dict[str, int]] = {}
    try:
        for lag in args.lags:
            per_sequence: dict[str, TrackingCounts] = {}
            for name in names:
                sequence = common.load_sequence(name)
                config = common.build_pipeline_config(
                    name, lag=lag, pipeline_overrides=PIPELINE, tracker_overrides={}
                )
                with common.scratch_dir() as tmp:
                    index = SemanticVideoIndex(Path(tmp) / "index.sqlite3", max_entries=None)
                    try:
                        emitted = common.run_sequence(
                            sequence,
                            config,
                            lag=lag,
                            grounder=grounder,
                            encoder=encoder,
                            index=index,
                            vocabulary=vocabulary,
                        )
                    finally:
                        index.close()
                per_sequence[name] = score_tracking_sequence(
                    list(zip(sequence.gt, emitted, strict=True)), iou_threshold=0.5
                )
                print(f"L={lag} {name}: {per_sequence[name]}", flush=True)
            lags[str(lag)] = summarize_tracking(per_sequence)

        for name in names:
            sequence = common.load_sequence(name)
            config = common.build_pipeline_config(
                name,
                lag=0,
                pipeline_overrides={**PIPELINE, "enable_reid_recovery": False},
                tracker_overrides={},
            )
            with common.scratch_dir() as tmp:
                index = SemanticVideoIndex(Path(tmp) / "index.sqlite3", max_entries=None)
                try:
                    emitted = common.run_sequence(
                        sequence,
                        config,
                        lag=0,
                        grounder=grounder,
                        encoder=_NullEncoder(),
                        index=index,
                        vocabulary=ABSENT_PROMPTS,
                    )
                finally:
                    index.close()
            absent[name] = {
                "frames": len(emitted),
                "boxes": sum(len(frame) for frame in emitted),
                "tracks": len({tid for frame in emitted for tid, _box in frame}),
            }
            print(f"absent {name}: {absent[name]}", flush=True)
    finally:
        grounder.close()
        encoder.close()

    frames = sum(row["frames"] for row in absent.values())
    boxes = sum(row["boxes"] for row in absent.values())
    report: dict[str, Any] = {
        "benchmark": "davis2017-trainval CPU edge tracking, fixed detection lag",
        "arm": args.arm,
        "description": arm.description,
        "model_fingerprint": fingerprint,
        "split": args.split,
        "provenance": common.provenance(SPLIT),
        "protocol": {
            "vocabulary": list(vocabulary),
            "pipeline": "HotPathPipeline, PipelineConfig.for_open_vocab, sync embedding",
            "overrides": PIPELINE,
            "score_map": anchors,
            "lag": "L=0 sync grounding; L>0 async path, detections delivered L frames late",
            "matching": "class-agnostic CLEAR MOT matching at IoU >= 0.5",
            "ci": "95% percentile bootstrap, 10000 resamples of sequences, seed 0",
        },
        "lags": lags,
        "absent_prompts": {
            "vocabulary": list(ABSENT_PROMPTS),
            "lag": 0,
            "frames": frames,
            "false_boxes": boxes,
            "false_boxes_per_frame": round(boxes / frames, 4),
            "false_tracks": sum(row["tracks"] for row in absent.values()),
            "videos_with_a_false_track": sum(row["tracks"] > 0 for row in absent.values()),
            "per_sequence": absent,
        },
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    common.write_artifact(args.out, report)
    for lag_key, summary in lags.items():
        line = {k: v for k, v in summary.items() if k != "per_sequence"}
        print(f"L={lag_key} {json.dumps(line)}")


if __name__ == "__main__":
    main()
