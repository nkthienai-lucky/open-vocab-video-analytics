"""U2 of selection_rule_student_distill.json: the 12 sequences outside the 15-prompt vocabulary.

`run` scores one arm on the 12 sequences of `split_unseen.json` with the vocabulary declared in
`selection_rule_ingest.json` (unseen_extra), as per-video score histograms; it needs the arm to be
frozen (`CPU_EDGE_FREEZE_FILE`). `compare` takes B and one arm at their frozen dev thresholds and
gives the paired bootstrap over videos of the pooled F1 difference.

    CPU_EDGE_FREEZE_FILE=selected_student_distill.json PYTHONPATH=src:. \
        python -m eval.bench_student_unseen12 run --arm owlvit768_shipped --out <new.json>
    CPU_EDGE_FREEZE_FILE=selected_student_distill.json PYTHONPATH=src:. \
        python -m eval.bench_student_unseen12 compare --reference <B.json> --candidate <a.json> \
        --out <new.json>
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
from eval.cpu_edge_freeze import load_frozen, require_frozen
from ov_analytics.eval_metrics import detector_curves as curves

SPLIT = common.SPLIT_PATH.with_name("split_unseen.json")
FLOOR = 0.02
VOCABULARY = (
    "bear", "boat", "bus", "elephant", "koala", "airplane", "rhino", "sheep", "ball", "tractor",
    "train", "lizard", "person", "car", "dog",
)  # fmt: skip
MARGIN = -0.10


def prompts() -> tuple[str, ...]:
    return tuple(f"a {name}" for name in VOCABULARY)


def run(args: argparse.Namespace) -> None:
    arm = arms.get_arm(args.arm)
    require_frozen(
        args.arm, fingerprint=arm.fingerprint(), strict_fingerprint=arm.strict_fingerprint()
    )
    names = json.loads(SPLIT.read_text(encoding="utf-8"))["test"]
    grounder = arm.build(args.threads)
    per_video: dict[str, Any] = {}
    t0 = time.perf_counter()
    for name in names:
        sequence = common.load_sequence(name)
        tp = np.zeros(curves.SCORE_BINS + 1, dtype=np.int64)
        fp = np.zeros_like(tp)
        gt_count = 0
        for idx in range(len(sequence.frame_paths)):
            frame = sequence.read_frame(idx)
            found = grounder.ground(frame, prompts(), score_threshold=FLOOR)
            gt = list(sequence.gt[idx].values())
            gt_count += len(gt)
            for score, hit in curves.match_frame(gt, [(d.conf, d.xyxy) for d in found]):
                (tp if hit else fp)[curves.score_bin(score)] += 1
        per_video[name] = {
            "frames": len(sequence.frame_paths),
            "gt": gt_count,
            "tp": curves.to_sparse(tp),
            "fp": curves.to_sparse(fp),
            "absent": curves.to_sparse(np.zeros_like(tp)),
        }
        print(f"{args.arm} {name} ({time.perf_counter() - t0:.0f} s)", flush=True)
    grounder.unload()
    report = {
        "benchmark": "davis2017-trainval unseen-12 sequences, detector level, one arm",
        "arm": args.arm,
        "description": arm.description,
        "model_fingerprint": arm.fingerprint(),
        "provenance": common.provenance(SPLIT),
        "protocol": {
            "vocabulary": list(prompts()),
            "score_floor": FLOOR,
            "matching": "class-agnostic, greedy in descending score order, IoU >= 0.5",
            "postprocessing": "filter_and_nms_detections with its defaults",
        },
        "per_video": per_video,
    }
    common.write_artifact(args.out, report)


def _f1(totals: np.ndarray) -> np.ndarray:
    tp, fp, gt = totals[..., 0], totals[..., 1], totals[..., 2]
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, gt, out=np.zeros_like(tp), where=gt > 0)
    denom = precision + recall
    return np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)


def compare(args: argparse.Namespace) -> None:
    frozen = load_frozen()
    candidate_role = "selected" if frozen.get("selected") else "report_only"
    runs = {}
    for role, path in (("B", args.reference), (candidate_role, args.candidate)):
        art = json.loads(path.read_text(encoding="utf-8"))
        if (
            art["arm"] != frozen[role]["arm"]
            or art["model_fingerprint"] != frozen[role]["model_fingerprint"]
        ):
            raise SystemExit(f"{path} is not the frozen {role} arm")
        videos = curves.videos_from_json(art["per_video"])
        threshold_bin = curves.score_bin(float(frozen[role]["t_star"]))
        names = sorted(videos)
        runs[role] = (
            names,
            np.asarray(
                [
                    [
                        videos[n].tp[threshold_bin:].sum(),
                        videos[n].fp[threshold_bin:].sum(),
                        videos[n].gt,
                    ]
                    for n in names
                ],
                dtype=np.float64,
            ),
        )
    if runs["B"][0] != runs[candidate_role][0]:
        raise SystemExit("the two runs cover different videos")
    ref, cand = runs["B"][1], runs[candidate_role][1]
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(ref), size=(10_000, len(ref)))
    delta = _f1(cand[draws].sum(axis=1)) - _f1(ref[draws].sum(axis=1))
    low, high = np.percentile(delta, [2.5, 97.5])
    point = float(_f1(cand.sum(axis=0)) - _f1(ref.sum(axis=0)))

    def prf(totals: np.ndarray) -> dict[str, float]:
        tp, fp, gt = totals.sum(axis=0)
        return {
            "precision": float(tp / max(tp + fp, 1)),
            "recall": float(tp / max(gt, 1)),
            "f1": float(_f1(totals.sum(axis=0))),
        }

    report = {
        "benchmark": "U2 of selection_rule_student_distill.json",
        "provenance": common.provenance(SPLIT),
        "candidate_role": candidate_role,
        "thresholds": {
            "B": frozen["B"]["t_star"],
            candidate_role: frozen[candidate_role]["t_star"],
        },
        "B": prf(ref),
        candidate_role: prf(cand),
        "f1_delta": point,
        "ci95": [float(low), float(high)],
        "margin": MARGIN,
        "passes_U2": bool(low >= MARGIN),
        "bootstrap": "paired over videos, 10000 resamples, seed 0, 95% percentile",
    }
    common.write_artifact(args.out, report)
    print(json.dumps(report, indent=1))


def main() -> None:
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--arm", choices=arms.arm_names(), required=True)
    p_run.add_argument("--threads", type=int, default=arms.THREADS)
    p_run.add_argument("--out", type=Path, required=True)
    p_run.set_defaults(fn=run)
    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--reference", type=Path, required=True)
    p_cmp.add_argument("--candidate", type=Path, required=True)
    p_cmp.add_argument("--out", type=Path, required=True)
    p_cmp.set_defaults(fn=compare)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")
    if os.environ.get("CPU_EDGE_FREEZE_FILE") is None:
        parser.error("set CPU_EDGE_FREEZE_FILE to this phase's freeze file")
    args.fn(args)


if __name__ == "__main__":
    main()
