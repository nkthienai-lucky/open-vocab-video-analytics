"""Pipeline-level accuracy of one CPU edge arm on the DAVIS recall protocol.

`run` puts `HotPathPipeline` with keyframe interval 2 over every video of a split, at fixed
detection lags, and once more with the absent-class prompts. Scores are raw, or mapped with the
operating point from the dev comparison (dev) or from the frozen selection (test). Finished videos
are checkpointed; `--shard i/n` processes run side by side and a final run without it assembles the
artifact. `compare` pairs two artifacts, each at L=0 and at its own lag.

    PYTHONPATH=src:. python -m eval.bench_cpu_edge_tracking run --arm owlvit768_shipped \\
        --split dev --score-maps docs/benchmarks/cpu_edge_dev_comparison.json --lags 0 11 \\
        --out <new.json>
    PYTHONPATH=src:. python -m eval.bench_cpu_edge_tracking compare <before.json> <after.json> \\
        --out <new.json>
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2

from eval import cpu_edge_arms as arms
from eval import davis_quality_common as common
from eval.bench_davis_absent_prompts import ABSENT_PROMPTS, _NullEncoder
from eval.cpu_edge_freeze import require_frozen
from ov_analytics.eval_metrics.bootstrap import paired_cluster_bootstrap_ci
from ov_analytics.eval_metrics.detector_curves import paired_rate_delta
from ov_analytics.eval_metrics.tracking_eval import (
    TRACKING_METRICS,
    TrackingCounts,
    score_tracking_sequence,
    summarize_tracking,
)
from ov_analytics.index.semantic_store import SemanticVideoIndex

SPLIT = common.SPLIT_PATH.with_name("split_recall.json")
PIPELINE = {"keyframe_interval": 2}


def _emit(
    name: str,
    lag: int,
    grounder: Any,
    encoder: Any,
    vocabulary: Sequence[str],
    overrides: dict[str, Any],
) -> tuple[common.DavisSequence, list[Any]]:
    sequence = common.load_sequence(name)
    config = common.build_pipeline_config(
        name, lag=lag, pipeline_overrides=overrides, tracker_overrides={}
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
    return sequence, emitted


def _score_video(
    name: str, lags: Sequence[int], grounder: Any, encoder: Any, vocabulary: tuple[str, ...]
) -> dict[str, Any]:
    counts: dict[str, Any] = {}
    for lag in lags:
        sequence, emitted = _emit(name, lag, grounder, encoder, vocabulary, dict(PIPELINE))
        scored = score_tracking_sequence(
            list(zip(sequence.gt, emitted, strict=True)), iou_threshold=0.5
        )
        counts[str(lag)] = dataclasses.asdict(scored)
    _sequence, emitted = _emit(
        name,
        0,
        grounder,
        _NullEncoder(),
        ABSENT_PROMPTS,
        {**PIPELINE, "enable_reid_recovery": False},
    )
    absent = {
        "frames": len(emitted),
        "boxes": sum(len(frame) for frame in emitted),
        "tracks": len({tid for frame in emitted for tid, _box in frame}),
    }
    return {"lags": counts, "absent": absent}


def run(args: argparse.Namespace) -> None:
    arm = arms.get_arm(args.arm)
    fingerprint = arm.fingerprint()
    anchors: list[list[float]] | None = None
    if args.split == "test":
        if args.videos or args.checkpoint_root:
            raise SystemExit("--videos and --checkpoint-root are for checks on dev")
        entry = require_frozen(
            args.arm,
            fingerprint=fingerprint,
            lags=args.lags,
            strict_fingerprint=arm.strict_fingerprint(),
        )
        if not args.raw:
            anchors = entry["score_map"]
    elif not args.raw:
        if args.score_maps is None:
            raise SystemExit("--score-maps is required unless --raw is given")
        anchors = json.loads(args.score_maps.read_text())["arms"][args.arm]["score_map"]
    if not args.raw and anchors is None:
        raise SystemExit(f"{args.arm} has no operating point t*; run it with --raw")

    cv2.setNumThreads(1)
    t0 = time.perf_counter()

    def factory(*, device: str, **_kwargs: Any) -> Any:
        grounder = arm.build(args.threads)
        return grounder if anchors is None else arms.Mapped(grounder, anchors)

    split_names = common.load_split(SPLIT)[args.split]
    if args.videos:
        if not set(args.videos) <= set(split_names):
            raise SystemExit("--videos must be videos of the split")
        split_names = list(args.videos)
    names = arms.shard_of(split_names, args.shard)
    mode = "raw" if args.raw else "mapped"
    lag_tag = "-".join(str(lag) for lag in args.lags)
    root = args.checkpoint_root or arms.EDGE_DATA / "eval-checkpoints"
    key = f"{fingerprint[:16]}-{arms.code_key()[:12]}"
    checkpoint_dir = root / f"tracking-{args.arm}-{key}-{args.split}-{mode}-L{lag_tag}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    per_video: dict[str, Any] = {}
    missing = []
    for name in names:
        checkpoint = checkpoint_dir / f"{name}.json"
        if checkpoint.is_file():
            per_video[name] = json.loads(checkpoint.read_text(encoding="utf-8"))
        else:
            missing.append(name)
    vocabulary = tuple(common.load_queries()["index_vocabulary"])
    if missing:
        # One cache per shard: SQLite files are not shared between concurrent writers.
        shard = "" if args.shard is None else "." + args.shard.replace("/", "of")
        tag = f".{args.arm}.{mode}.{args.split}{shard}"
        cache_dir = args.checkpoint_root or common.CACHE_DIR
        grounder = common.CachedGrounder(
            kwargs={
                "cpu_edge_arm": args.arm,
                "model": fingerprint,
                "code": arms.code_key(),
                "score_map": anchors,
            },
            device="cpu",
            cache_path=cache_dir / f"cpu_edge_detections{tag}.sqlite3",
            factory=factory,
        )
        encoder = common.CachedEncoder(
            device=args.device, cache_path=cache_dir / f"cpu_edge_embeddings{tag}.sqlite3"
        )
        try:
            for name in missing:
                per_video[name] = _score_video(name, args.lags, grounder, encoder, vocabulary)
                checkpoint = checkpoint_dir / f"{name}.json"
                tmp = checkpoint.with_suffix(".tmp")
                tmp.write_text(json.dumps(per_video[name]), encoding="utf-8")
                os.replace(tmp, checkpoint)
                print(f"{args.arm} {mode} {name} ({time.perf_counter() - t0:.0f} s)", flush=True)
        finally:
            grounder.close()
            encoder.close()
    if args.out is None:
        return

    lags = {
        str(lag): summarize_tracking(
            {name: TrackingCounts(**per_video[name]["lags"][str(lag)]) for name in names}
        )
        for lag in args.lags
    }
    absent = {name: per_video[name]["absent"] for name in names}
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
            "pipeline": "HotPathPipeline, PipelineConfig.for_open_vocab_classic, sync embedding",
            "overrides": PIPELINE,
            "score_map": anchors,
            "lag": "L=0 sync grounding; L>0 async path, detections delivered L frames late",
            "matching": "class-agnostic CLEAR MOT matching at IoU >= 0.5",
            "ci": "95% percentile bootstrap, 10000 resamples of sequences, seed 0",
            "execution": "not timed; videos may be sharded over processes",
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
    }
    common.write_artifact(args.out, report)
    for lag_key, summary in lags.items():
        line = {k: v for k, v in summary.items() if k != "per_sequence"}
        print(f"L={lag_key} {json.dumps(line)}")


def compare(args: argparse.Namespace) -> None:
    before = json.loads(args.before.read_text(encoding="utf-8"))
    after = json.loads(args.after.read_text(encoding="utf-8"))
    for key in ("benchmark", "split"):
        if before[key] != after[key]:
            raise ValueError(f"artifacts differ in {key}")

    def own_lag(report: dict[str, Any]) -> str:
        return max(report["lags"], key=int)

    deltas: dict[str, Any] = {}
    for label, lag_b, lag_a in (("L=0", "0", "0"), ("L_arm", own_lag(before), own_lag(after))):
        runs = [
            {
                seq: (seq, TrackingCounts(**counts))
                for seq, counts in report["lags"][lag]["per_sequence"].items()
            }
            for report, lag in ((before, lag_b), (after, lag_a))
        ]
        metrics: dict[str, Any] = {"lag_frames": {"before": int(lag_b), "after": int(lag_a)}}
        for name in ("recall", "precision", "f1", "fp_per_frame", "mota"):
            stat = TRACKING_METRICS[name]
            b = stat([runs[0][k][1] for k in sorted(runs[0])])
            a = stat([runs[1][k][1] for k in sorted(runs[1])])
            ci = paired_cluster_bootstrap_ci(runs[0], runs[1], stat)
            metrics[name] = {
                "before": round(b, 4),
                "after": round(a, 4),
                "delta": round(a - b, 4),
                "delta_ci95": None if ci is None else [round(ci[0], 4), round(ci[1], 4)],
            }
        deltas[label] = metrics
    absent = paired_rate_delta(
        *(
            {
                name: (int(row["boxes"]), int(row["frames"]))
                for name, row in report["absent_prompts"]["per_sequence"].items()
            }
            for report in (before, after)
        )
    )
    report = {
        "benchmark": "davis2017-trainval CPU edge tracking, paired comparison",
        "split": before["split"],
        "provenance": common.provenance(SPLIT),
        "before": {"artifact": args.before.name, "arm": before["arm"]},
        "after": {"artifact": args.after.name, "arm": after["arm"]},
        "ci": "95% paired percentile bootstrap, 10000 resamples of videos, seed 0",
        "deltas": deltas,
        "false_boxes_per_frame_absent_prompts": absent,
    }
    common.write_artifact(args.out, report)
    print(json.dumps({"deltas": deltas, "absent": absent}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("run")
    p.add_argument("--arm", choices=arms.arm_names(), required=True)
    p.add_argument("--split", choices=("dev", "test"), required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--shard", default=None, help="i/n: checkpoint only these videos, no --out")
    p.add_argument("--threads", type=int, default=arms.THREADS)
    p.add_argument("--videos", nargs="+", default=None, help="dev videos, for equality checks")
    p.add_argument("--checkpoint-root", type=Path, default=None)
    p.add_argument("--lags", type=int, nargs="+", required=True)
    p.add_argument("--raw", action="store_true", help="feed raw scores to the pipeline")
    p.add_argument("--score-maps", type=Path, default=None)
    p.add_argument("--device", default="cuda:0", help="device of the SigLIP 2 encoder")
    p.set_defaults(fn=run)
    c = sub.add_parser("compare")
    c.add_argument("before", type=Path)
    c.add_argument("after", type=Path)
    c.add_argument("--out", type=Path, required=True)
    c.set_defaults(fn=compare)
    args = parser.parse_args()
    partial = getattr(args, "shard", None) or getattr(args, "videos", None)
    if args.out is None:
        if not partial:
            parser.error("--out is required unless --shard or --videos is given")
    elif args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")
    elif partial:
        parser.error("--shard and --videos only write checkpoints; run without them for --out")
    args.fn(args)


if __name__ == "__main__":
    main()
