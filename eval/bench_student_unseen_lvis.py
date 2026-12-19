"""U1 of selection_rule_student_distill.json: AP50 on LVIS names held out of training.

`run` scores one arm on the held-out names (or the control names of the trained vocabulary) on one
half of the LVIS v1 val images that belong to COCO val2017: `sel` (even image ids) for selection,
`conf` (odd ids) once after the freeze. `compare` applies the rule: paired percentile bootstrap over
categories of mean(AP50_arm - 0.5 * AP50_B), 10000 resamples, seed 0, lower 95% bound > 0.

    PYTHONPATH=src:. python -m eval.bench_student_unseen_lvis run --arm owlvit768_shipped \
        --half sel --names held_out --out <new.json>
    PYTHONPATH=src:. python -m eval.bench_student_unseen_lvis compare --ref <B.json> \
        --arms <a.json> ... --out <new.json>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eval import bench_cpu_edge_open_vocab as openvocab
from eval import cpu_edge_arms as arms
from eval import davis_quality_common as common
from eval.bench_cpu_edge_open_vocab import IMAGE_DIR, SCORE_FLOOR, VAL_JSON, _evaluate

SPLIT = common.REPO_ROOT / "eval" / "davis_quality" / "split_unseen_names.json"
RULE = common.REPO_ROOT / "eval" / "davis_quality" / "selection_rule_student_distill.json"
MIN_BOXES_IN_HALF = 5
GROUP = 20
IMAGES_PER_GROUP = 300
MARGIN_FRACTION = 0.5


def load_val() -> tuple[dict[int, dict[str, Any]], dict[int, dict[int, list[tuple[float, ...]]]]]:
    lvis = json.loads(VAL_JSON.read_text(encoding="utf-8"))
    val2017 = {int(im["id"]): im for im in lvis["images"] if "/val2017/" in im["coco_url"]}
    gt: dict[int, dict[int, list[tuple[float, ...]]]] = {}
    for ann in lvis["annotations"]:
        image_id = int(ann["image_id"])
        if image_id in val2017:
            x, y, w, h = ann["bbox"]
            gt.setdefault(image_id, {}).setdefault(int(ann["category_id"]), []).append(
                (x, y, x + w, y + h)
            )
    return val2017, gt


def build_groups(
    names: list[dict[str, Any]],
    half: str,
    val2017: dict[int, dict[str, Any]],
    gt: dict[int, dict[int, list[tuple[float, ...]]]],
) -> list[dict[str, Any]]:
    """Prompt groups of GROUP scored names and up to IMAGES_PER_GROUP images each (seeded)."""
    parity = 0 if half == "sel" else 1
    in_half = sorted(i for i in val2017 if i % 2 == parity)
    scored = [
        n
        for n in names
        if sum(len(gt.get(i, {}).get(int(n["id"]), [])) for i in in_half) >= MIN_BOXES_IN_HALF
    ]
    rng = np.random.default_rng(0)
    order = [scored[i] for i in rng.permutation(len(scored))]
    groups = []
    for g in range(0, len(order), GROUP):
        members = sorted(order[g : g + GROUP], key=lambda n: n["name"])
        wanted = {int(n["id"]) for n in members}
        with_gt = [i for i in in_half if wanted & gt.get(i, {}).keys()]
        chosen = sorted(rng.permutation(with_gt)[:IMAGES_PER_GROUP].tolist())
        groups.append(
            {
                "names": [n["name"] for n in members],
                "ids": {n["name"]: int(n["id"]) for n in members},
                "images": [val2017[int(i)] for i in chosen],
            }
        )
    return groups


def run(args: argparse.Namespace) -> None:
    if args.half == "conf":
        from eval.cpu_edge_freeze import load_frozen

        frozen = load_frozen()
        entries = {frozen[r]["arm"] for r in ("B", "selected", "report_only") if frozen.get(r)}
        if args.arm not in entries:
            raise SystemExit(f"{args.arm} is not frozen; the confirmation half is read after it")
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    val2017, gt = load_val()
    groups = build_groups(split[args.names], args.half, val2017, gt)
    missing = [
        im["id"]
        for g in groups
        for im in g["images"]
        if not (IMAGE_DIR / f"{int(im['id']):012d}.jpg").is_file()
    ]
    if missing:
        raise SystemExit(f"{len(missing)} val images are missing under {IMAGE_DIR}")
    openvocab.MIN_BOXES_PER_CATEGORY = MIN_BOXES_IN_HALF
    arm = arms.get_arm(args.arm)
    grounder = arm.build(args.threads)
    per_category: dict[str, Any] = {}
    t0 = time.perf_counter()
    for k, group in enumerate(groups):
        result = _evaluate(grounder, group["names"], group["ids"], group["images"], gt)
        for name, row in result["per_category"].items():
            per_category[name] = {**row, "group": k}
        print(
            f"{args.arm} {args.names}/{args.half} group {k + 1}/{len(groups)}: "
            f"{result['categories_scored']} categories, mean AP50 {result['mean_ap50']} "
            f"({time.perf_counter() - t0:.0f} s)",
            flush=True,
        )
    grounder.unload()
    aps = [row["ap50"] for row in per_category.values()]
    report = {
        "benchmark": (
            f"LVIS v1 val (COCO val2017 images) AP50, {args.names} names, {args.half} half"
        ),
        "arm": args.arm,
        "description": arm.description,
        "model_fingerprint": arm.fingerprint(),
        "provenance": common.provenance(),
        "protocol": {
            "split_file": SPLIT.name,
            "names": args.names,
            "half": args.half,
            "scored_names": len(per_category),
            "groups": [
                {"names": g["names"], "images": [int(i["id"]) for i in g["images"]]} for g in groups
            ],
            "min_boxes_in_half": MIN_BOXES_IN_HALF,
            "prompts": "'a {name}'",
            "score_floor": SCORE_FLOOR,
            "ap": "class-aware federated AP50 as eval/bench_cpu_edge_open_vocab.py",
            "threads": args.threads,
        },
        "mean_ap50": round(float(np.mean(aps)), 4) if aps else None,
        "per_category": per_category,
    }
    common.write_artifact(args.out, report)
    print(f"mean AP50 {report['mean_ap50']} over {len(aps)} categories")


def paired_margin(
    ref: dict[str, float], arm: dict[str, float], fraction: float = MARGIN_FRACTION
) -> dict[str, Any]:
    """Bootstrap over categories of mean(AP_arm - fraction * AP_ref) and of the ratio of means."""
    shared = sorted(set(ref) & set(arm))
    a = np.asarray([arm[n] for n in shared])
    b = np.asarray([ref[n] for n in shared])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(shared), size=(10000, len(shared)))
    margin = (a[idx] - fraction * b[idx]).mean(axis=1)
    denom = b[idx].mean(axis=1)
    ratio = np.where(denom > 0, a[idx].mean(axis=1) / np.maximum(denom, 1e-12), np.nan)
    lo, hi = np.percentile(margin, [2.5, 97.5])
    r_lo, r_hi = np.nanpercentile(ratio, [2.5, 97.5])
    point = float((a - fraction * b).mean())
    return {
        "categories": len(shared),
        "mean_ap50_arm": round(float(a.mean()), 4),
        "mean_ap50_ref": round(float(b.mean()), 4),
        "ratio_of_means": round(float(a.mean() / b.mean()), 4) if b.mean() > 0 else None,
        "ratio_ci95": [round(float(r_lo), 4), round(float(r_hi), 4)],
        "margin_fraction": fraction,
        "mean_margin": round(point, 4),
        "margin_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "passes_U1": bool(lo > 0),
    }


def compare(args: argparse.Namespace) -> None:
    ref = json.loads(args.ref.read_text(encoding="utf-8"))
    ref_ap = {n: r["ap50"] for n, r in ref["per_category"].items()}
    rows = {}
    for path in args.arms:
        art = json.loads(path.read_text(encoding="utf-8"))
        for key in ("half", "names"):
            if art["protocol"][key] != ref["protocol"][key]:
                raise SystemExit(f"{path} differs from the reference in {key}")
        rows[art["arm"]] = paired_margin(
            ref_ap, {n: r["ap50"] for n, r in art["per_category"].items()}
        )
        print(art["arm"], json.dumps(rows[art["arm"]]))
    report = {
        "benchmark": "U1 of selection_rule_student_distill.json",
        "provenance": common.provenance(),
        "reference": ref["arm"],
        "half": ref["protocol"]["half"],
        "names": ref["protocol"]["names"],
        "bootstrap": "paired over categories, 10000 resamples, seed 0, 95% percentile",
        "arms": rows,
    }
    common.write_artifact(args.out, report)


def main() -> None:
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--arm", choices=arms.arm_names(), required=True)
    p_run.add_argument("--half", choices=("sel", "conf"), required=True)
    p_run.add_argument("--names", choices=("held_out", "control_trained"), default="held_out")
    p_run.add_argument("--threads", type=int, default=arms.THREADS)
    p_run.add_argument("--out", type=Path, required=True)
    p_run.set_defaults(fn=run)
    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--ref", type=Path, required=True)
    p_cmp.add_argument("--arms", type=Path, nargs="+", required=True)
    p_cmp.add_argument("--out", type=Path, required=True)
    p_cmp.set_defaults(fn=compare)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")
    args.fn(args)


if __name__ == "__main__":
    main()
