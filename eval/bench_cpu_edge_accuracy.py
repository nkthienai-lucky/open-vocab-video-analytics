"""Detector-level accuracy of the CPU edge arms on the DAVIS recall protocol.

`run` scores one arm on one split: every frame with the 15-prompt vocabulary and again with the 10
absent-class prompts, stored as per-video score histograms. Finished videos are checkpointed, so an
interrupted run continues where it stopped. `compare` applies
`eval/davis_quality/selection_rule_cpu_edge.json` to dev runs; `compare-test` compares two test runs
at the thresholds frozen in `eval/davis_quality/selected_cpu_edge.json`.

    PYTHONPATH=src:. python -m eval.bench_cpu_edge_accuracy run \
        --arm owlvit768_card --split dev --out <new.json>
    PYTHONPATH=src:. python -m eval.bench_cpu_edge_accuracy compare \
        --runs <a.json> <b.json> ... --out <new.json>
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eval import cpu_edge_arms as arms
from eval import davis_quality_common as common
from eval.bench_davis_absent_prompts import ABSENT_PROMPTS
from eval.cpu_edge_freeze import load_frozen, require_frozen
from ov_analytics.eval_metrics import constrained_curves as constrained
from ov_analytics.eval_metrics import detector_curves as curves

SPLIT = common.SPLIT_PATH.with_name("split_recall.json")
RULE = common.SPLIT_PATH.with_name("selection_rule_cpu_edge.json")
FLOOR = 0.02


def _score_video(grounder: Any, name: str, vocabulary: tuple[str, ...]) -> dict[str, Any]:
    sequence = common.load_sequence(name)
    tp = np.zeros(curves.SCORE_BINS + 1, dtype=np.int64)
    fp = np.zeros_like(tp)
    absent = np.zeros_like(tp)
    gt_count = 0
    for idx in range(len(sequence.frame_paths)):
        frame = sequence.read_frame(idx)
        found = grounder.ground(frame, vocabulary, score_threshold=FLOOR)
        gt = list(sequence.gt[idx].values())
        gt_count += len(gt)
        for score, hit in curves.match_frame(gt, [(d.conf, d.xyxy) for d in found]):
            (tp if hit else fp)[curves.score_bin(score)] += 1
        for det in grounder.ground(frame, ABSENT_PROMPTS, score_threshold=FLOOR):
            absent[curves.score_bin(det.conf)] += 1
    return {
        "frames": len(sequence.frame_paths),
        "gt": gt_count,
        "tp": curves.to_sparse(tp),
        "fp": curves.to_sparse(fp),
        "absent": curves.to_sparse(absent),
    }


def run(args: argparse.Namespace) -> None:
    arms.MEMOISE_VISION = True
    arm = arms.get_arm(args.arm)
    fingerprint = arm.fingerprint()
    if args.split == "test":
        if args.videos or args.checkpoint_root:
            raise SystemExit("--videos and --checkpoint-root are for checks on dev")
        require_frozen(
            args.arm, fingerprint=fingerprint, strict_fingerprint=arm.strict_fingerprint()
        )
    vocabulary = tuple(common.load_queries()["index_vocabulary"])
    split_names = common.load_split(SPLIT)[args.split]
    if args.videos:
        if not set(args.videos) <= set(split_names):
            raise SystemExit("--videos must be videos of the split")
        split_names = list(args.videos)
    names = arms.shard_of(split_names, args.shard)
    root = args.checkpoint_root or arms.EDGE_DATA / "eval-checkpoints"
    checkpoint_dir = root / f"{args.arm}-{fingerprint[:16]}-{arms.code_key()[:12]}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    grounder: Any = None
    per_video: dict[str, Any] = {}
    t_start = time.perf_counter()
    for name in names:
        checkpoint = checkpoint_dir / f"{name}.json"
        if checkpoint.is_file():
            per_video[name] = json.loads(checkpoint.read_text(encoding="utf-8"))
            continue
        if grounder is None:
            grounder = arm.build(args.threads)
        per_video[name] = _score_video(grounder, name, vocabulary)
        tmp = checkpoint.with_suffix(".tmp")
        tmp.write_text(json.dumps(per_video[name]), encoding="utf-8")
        os.replace(tmp, checkpoint)
        print(f"{args.arm} {name} ({time.perf_counter() - t_start:.0f} s)", flush=True)
    if grounder is not None:
        grounder.unload()
    if args.out is None:
        return

    report = {
        "benchmark": "davis2017-trainval CPU edge detector accuracy, one arm",
        "arm": args.arm,
        "description": arm.description,
        "model_fingerprint": fingerprint,
        "split": args.split,
        "provenance": common.provenance(SPLIT),
        "protocol": {
            "vocabulary": list(vocabulary),
            "absent_prompts": list(ABSENT_PROMPTS),
            "score_floor": FLOOR,
            "matching": "class-agnostic, greedy in descending score order, IoU >= 0.5",
            "postprocessing": "filter_and_nms_detections with its defaults",
            "runtime": "OpenVINO CPU; accuracy run, not timed, videos may be sharded",
        },
        "per_video": per_video,
    }
    common.write_artifact(args.out, report)


def compare(args: argparse.Namespace) -> None:
    rule = json.loads(RULE.read_text(encoding="utf-8"))
    p0 = float(rule["accuracy_on_dev"]["P0"])
    a0 = float(rule["accuracy_on_dev"]["A0"])
    runs = {}
    for path in args.runs:
        artifact = json.loads(path.read_text(encoding="utf-8"))
        if artifact["split"] != "dev":
            raise ValueError(f"{path} is not a dev run")
        runs[artifact["arm"]] = artifact
    baselines = [a for a in ("owlvit768_shipped", "owlvit768_card") if a in runs]
    if len(baselines) != 2:
        raise ValueError("both baseline prompt formats must be among --runs")
    videos = {name: curves.videos_from_json(r["per_video"]) for name, r in runs.items()}
    star = {name: constrained.recall_star(v, p0, a0) for name, v in videos.items()}
    b_name = max(baselines, key=lambda a: (star[a][0], a == "owlvit768_shipped"))

    rows: dict[str, Any] = {}
    for name, artifact in runs.items():
        recall, threshold_bin = star[name]
        total = curves.pooled(videos[name])
        row: dict[str, Any] = {
            "description": artifact["description"],
            "model_fingerprint": artifact["model_fingerprint"],
            "recall_star": round(recall, 4),
            "t_star": None if threshold_bin is None else threshold_bin / curves.SCORE_BINS,
            "at_t_star": None
            if threshold_bin is None
            else curves.operating_point(videos[name], threshold_bin),
            "recall_at_precision": {},
            "max_recall_at_score_floor": round(float(total.tp.sum() / total.gt), 4),
            "score_map": constrained.score_map_anchors(videos[name], threshold_bin),
            "curve": [
                {"threshold": b / curves.SCORE_BINS, **curves.operating_point(videos[name], b)}
                for b in range(20, 801, 20)
            ],
        }
        for precision in (0.3, 0.4, 0.5, 0.6, 0.7):
            r, b = curves.recall_at_precision(total.tp, total.fp, total.gt, precision)
            row["recall_at_precision"][f"{precision:.1f}"] = {
                "recall": round(r, 4),
                "false_boxes_per_frame_absent_prompts": None
                if b is None
                else round(float(total.absent[b:].sum() / total.frames), 4),
            }
        if name != b_name:
            row["recall_star_delta_vs_B"] = constrained.paired_recall_star_delta(
                videos[b_name], videos[name], p0, a0
            )
        rows[name] = row
        summary = {
            "Recall*": row["recall_star"],
            "t*": row["t_star"],
            "at t*": row["at_t_star"],
            "delta vs B": row.get("recall_star_delta_vs_B"),
        }
        print(name, json.dumps(summary))

    report = {
        "benchmark": "davis2017-trainval CPU edge detector accuracy, dev comparison",
        "split": "dev",
        "provenance": common.provenance(SPLIT),
        "selection_rule": RULE.name,
        "P0": p0,
        "A0": a0,
        "comparison_baseline_B": b_name,
        "arms": rows,
    }
    common.write_artifact(args.out, report)


def compare_test(args: argparse.Namespace) -> None:
    frozen = load_frozen()
    candidate_role = "selected" if frozen.get("selected") else "report_only"
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    bins = {}
    for role, artifact in (("B", reference), (candidate_role, candidate)):
        entry = frozen[role]
        if (artifact["arm"], artifact["split"]) != (entry["arm"], "test"):
            raise ValueError(f"{role} must be the test run of {entry['arm']}")
        if artifact["model_fingerprint"] != entry["model_fingerprint"]:
            raise ValueError(f"{role} was run with model files other than the frozen ones")
        bins[role] = curves.score_bin(float(entry["t_star"]))
    deltas = curves.paired_fixed_threshold_deltas(
        curves.videos_from_json(reference["per_video"]),
        bins["B"],
        curves.videos_from_json(candidate["per_video"]),
        bins[candidate_role],
    )
    report = {
        "benchmark": "davis2017-trainval CPU edge detector accuracy, held-out test",
        "provenance": common.provenance(SPLIT),
        "arms": {"reference": reference["arm"], "candidate": candidate["arm"]},
        "candidate_role": candidate_role,
        "thresholds": {role: frozen[role]["t_star"] for role in ("B", candidate_role)},
        "bootstrap": "paired over videos, 10000 resamples, seed 0, 95% percentile interval",
        "deltas": deltas,
    }
    common.write_artifact(args.out, report)
    print(json.dumps(deltas, indent=2))


def main() -> None:
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--arm", choices=arms.arm_names(), required=True)
    p_run.add_argument("--split", choices=("dev", "test"), required=True)
    p_run.add_argument("--out", type=Path, default=None)
    p_run.add_argument("--shard", default=None, help="i/n: checkpoint only these videos, no --out")
    p_run.add_argument("--threads", type=int, default=arms.THREADS)
    p_run.add_argument("--videos", nargs="+", default=None, help="dev videos, for equality checks")
    p_run.add_argument("--checkpoint-root", type=Path, default=None)
    p_run.set_defaults(fn=run)
    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--runs", type=Path, nargs="+", required=True)
    p_cmp.add_argument("--out", type=Path, required=True)
    p_cmp.set_defaults(fn=compare)
    p_test = sub.add_parser("compare-test")
    p_test.add_argument("--reference", type=Path, required=True)
    p_test.add_argument("--candidate", type=Path, required=True)
    p_test.add_argument("--out", type=Path, required=True)
    p_test.set_defaults(fn=compare_test)
    args = parser.parse_args()
    if args.out is None:
        if not getattr(args, "shard", None) and not getattr(args, "videos", None):
            parser.error("--out is required unless --shard or --videos is given")
    elif args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")
    elif getattr(args, "shard", None) or getattr(args, "videos", None):
        parser.error("--shard and --videos only write checkpoints; run without them for --out")
    args.fn(args)


if __name__ == "__main__":
    main()
