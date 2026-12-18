"""Deterministic tracking quality on DAVIS-2017 val with a fixed detection lag.

Runs `HotPathPipeline` over every sequence of one split. L=0 is synchronous grounding; L>0 is the
async code path with detections delivered exactly L frames after they were requested (one worker,
1-slot drop-oldest queue), so results do not depend on wall-clock speed. Detections and embeddings
are memoised on disk, see `eval/davis_quality_common.py`.

    PYTHONPATH=src:. python -m eval.bench_davis_tracking --split dev --lags 0 3 6 --out <new.json>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2

from eval import davis_quality_common as common
from ov_analytics.eval_metrics.tracking_eval import (
    TrackingCounts,
    score_tracking_sequence,
    summarize_tracking,
)
from ov_analytics.index.semantic_store import SemanticVideoIndex


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--split-file",
        type=Path,
        default=common.SPLIT_PATH,
        help="split definition; split_recall.json is the 90-sequence recall protocol",
    )
    parser.add_argument(
        "--profile",
        choices=sorted(common.PROFILES),
        default="default",
        help="PipelineConfig factory the overrides are applied to",
    )
    parser.add_argument(
        "--vocabulary-json",
        type=json.loads,
        default=None,
        help="prompts to use instead of the index vocabulary of retrieval_queries.json",
    )
    parser.add_argument("--lags", type=int, nargs="+", default=[0, 3, 6])
    parser.add_argument(
        "--shard",
        default=None,
        metavar="I/N",
        help="run only sequences I, I+N, I+2N, ... of the sorted split; combine the partial "
        "artifacts with eval/merge_davis_shards.py (per-sequence counts, so the merge is exact)",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--pipeline-json", type=json.loads, default={})
    parser.add_argument("--tracker-json", type=json.loads, default={})
    parser.add_argument("--grounder-json", type=json.loads, default={})
    args = parser.parse_args()

    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")
    if any(lag < 0 for lag in args.lags):
        parser.error("--lags must be >= 0")

    cv2.setNumThreads(1)
    t0 = time.perf_counter()
    names = sorted(common.load_split(args.split_file)[args.split])
    shard = common.parse_shard(args.shard)
    if shard is not None:
        names = names[shard[0] :: shard[1]]
    vocabulary = tuple(args.vocabulary_json or common.load_queries()["index_vocabulary"])
    grounder = common.CachedGrounder(
        kwargs=args.grounder_json,
        device=args.device,
        cache_path=common.CACHE_DIR / "detections.sqlite3",
    )
    encoder = common.CachedEncoder(
        device=args.device, cache_path=common.CACHE_DIR / "embeddings.sqlite3"
    )
    lags: dict[str, Any] = {}
    try:
        for lag in args.lags:
            per_sequence: dict[str, TrackingCounts] = {}
            for name in names:
                sequence = common.load_sequence(name)
                config = common.build_pipeline_config(
                    name,
                    lag=lag,
                    pipeline_overrides=args.pipeline_json,
                    tracker_overrides=args.tracker_json,
                    profile=args.profile,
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
                    list(zip(sequence.gt, emitted, strict=True)),
                    iou_threshold=args.iou_threshold,
                )
                print(f"L={lag} {name}: {per_sequence[name]}", flush=True)
            lags[str(lag)] = summarize_tracking(per_sequence)
    finally:
        grounder.close()
        encoder.close()

    report: dict[str, Any] = {
        "benchmark": (
            "davis2017-val tracking, fixed detection lag"
            if args.split_file.resolve() == common.SPLIT_PATH
            else "davis2017-trainval tracking, fixed detection lag"
        ),
        "split": args.split,
        "shard": args.shard,
        "provenance": common.provenance(args.split_file),
        "protocol": {
            "vocabulary": list(vocabulary),
            "pipeline": "HotPathPipeline, PipelineConfig.for_open_vocab, sync embedding",
            "profile": args.profile,
            "lag": "L=0 sync grounding; L>0 async path, detections delivered L frames late",
            "overrides": {
                "pipeline": args.pipeline_json,
                "tracker": args.tracker_json,
                "grounder": args.grounder_json,
            },
            "device": args.device,
            "matching": (
                f"class-agnostic CLEAR MOT matching of emitted track boxes to tight boxes of DAVIS "
                f"object masks at IoU >= {args.iou_threshold}; DAVIS annotates foreground objects "
                "only, so tracks on unannotated objects count as false positives"
            ),
            "ci": "95% percentile bootstrap, 10000 resamples of sequences, seed 0",
        },
        "lags": lags,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    common.write_artifact(args.out, report)
    for lag_key, summary in lags.items():
        line = {k: v for k, v in summary.items() if k != "per_sequence"}
        print(f"L={lag_key} {json.dumps(line)}")


if __name__ == "__main__":
    main()
