"""What a CPU edge arm does for class names, trained on or not: AP50 on LVIS v1 val.

Two prompt sets of 24 LVIS categories each: the `UNSEEN` names of the student's vocabulary, which
got no boxes, pseudo-labels or name supervision, and the 24 distilled names with the most boxes in
the evaluated images, as the trained-on contrast. Images are LVIS v1 val images that belong to COCO
val2017 (none is a training image). Scoring is class-aware and federated: a category is evaluated
only on images where LVIS marks it present or verified absent. Not a selection criterion.

    PYTHONPATH=src:. python -m eval.bench_cpu_edge_open_vocab \
        --arms owlvit768_card dfine_n_text_640 --out <new.json>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eval import cpu_edge_arms as arms
from eval import davis_quality_common as common

VAL_JSON = common.REPO_ROOT / "data" / "raw" / "lvis" / "lvis_v1_val.json"
IMAGE_DIR = arms.EDGE_DATA / "val2017"
IMAGES_PER_SET = 400
MIN_BOXES_PER_CATEGORY = 10
SCORE_FLOOR = 0.02
# Kept out of the training vocabulary, but their classes are COCO's `bird` and `bear`, whose human
# boxes the student was trained on: not unseen in any useful sense.
INDIRECTLY_SUPERVISED = ("duck", "owl", "pigeon", "parrot", "polar bear")


def _vocabulary() -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    path = common.REPO_ROOT / "training" / "cpu_edge" / "vocabulary.py"
    exec(path.read_text(encoding="utf-8"), namespace)
    return namespace


def _normalise(text: str) -> str:
    text = re.sub(r"_?\(.*?\)", "", text).replace("_", " ").replace("-", " ")
    return " ".join(text.lower().split())


def _category_ids(names: list[str], categories: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for name in names:
        hits = [
            int(c["id"])
            for c in categories
            if _normalise(name) in {_normalise(s) for s in c["synonyms"]}
        ]
        if len(hits) == 1:
            out[name] = hits[0]
    return out


def _fetch(image: dict[str, Any]) -> None:
    dest = IMAGE_DIR / f"{int(image['id']):012d}.jpg"
    if dest.is_file():
        return
    url = str(image["coco_url"])
    if not url.startswith("http://images.cocodataset.org/val2017/"):
        raise ValueError(f"unexpected image url {url}")
    part = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as response:
        part.write_bytes(response.read())
    os.replace(part, dest)


def average_precision(scored: list[tuple[float, bool]], positives: int) -> float:
    """All-point interpolated AP of `(score, is_true_positive)` against `positives` GT boxes."""
    if positives <= 0:
        raise ValueError("AP is undefined without ground-truth boxes")
    if not scored:
        return 0.0
    ordered = sorted(scored, key=lambda item: -item[0])
    hits = np.asarray([hit for _score, hit in ordered], dtype=np.float64)
    tp = np.cumsum(hits)
    precision = tp / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float((envelope * hits).sum() / positives)


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0.0 else 0.0


def _evaluate(
    grounder: Any,
    names: list[str],
    ids: dict[str, int],
    images: list[dict[str, Any]],
    gt: dict[int, dict[int, list[tuple[float, ...]]]],
) -> dict[str, Any]:
    prompts = [f"a {name}" for name in names]
    scored: dict[str, list[tuple[float, bool]]] = {name: [] for name in names}
    positives = dict.fromkeys(names, 0)
    for image in images:
        image_id = int(image["id"])
        frame = cv2.imread(str(IMAGE_DIR / f"{image_id:012d}.jpg"))
        if frame is None:
            raise ValueError(f"cannot decode val image {image_id}")
        found = grounder.ground(frame, prompts, score_threshold=SCORE_FLOOR)
        present = gt.get(image_id, {})
        verified_absent = {int(c) for c in image["neg_category_ids"]}
        incomplete = {int(c) for c in image["not_exhaustive_category_ids"]}
        for index, name in enumerate(names):
            category = ids[name]
            targets = list(present.get(category, []))
            if not targets and category not in verified_absent:
                continue
            positives[name] += len(targets)
            for det in sorted(found, key=lambda d: -d.conf):
                if det.prompt_index != index:
                    continue
                best, best_iou = None, 0.5
                for j, box in enumerate(targets):
                    overlap = _iou(det.xyxy, box)
                    if overlap >= best_iou:
                        best, best_iou = j, overlap
                if best is not None:
                    targets.pop(best)
                    scored[name].append((det.conf, True))
                elif category not in incomplete:
                    scored[name].append((det.conf, False))
    per_name = {
        name: {"gt_boxes": positives[name], "ap50": round(average_precision(scored[name], n), 4)}
        for name, n in positives.items()
        if n >= MIN_BOXES_PER_CATEGORY
    }
    return {
        "categories_scored": len(per_name),
        "mean_ap50": round(float(np.mean([row["ap50"] for row in per_name.values()])), 4),
        "per_category": per_name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")
    cv2.setNumThreads(1)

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

    vocabulary = _vocabulary()
    unseen = _category_ids(
        [n for n in vocabulary["UNSEEN"] if n not in INDIRECTLY_SUPERVISED], lvis["categories"]
    )
    distilled = _category_ids(vocabulary["DISTILLED"], lvis["categories"])
    box_counts = {
        name: sum(len(cats.get(cid, [])) for cats in gt.values()) for name, cid in distilled.items()
    }
    seen_names = sorted(box_counts, key=lambda n: (-box_counts[n], n))[:24]
    sets = {
        "unseen": (sorted(unseen), unseen),
        "trained_distilled": (seen_names, {n: distilled[n] for n in seen_names}),
    }
    images: dict[str, list[dict[str, Any]]] = {}
    for key, (_names, ids) in sets.items():
        wanted = set(ids.values())
        with_gt = sorted(i for i, cats in gt.items() if wanted & cats.keys())
        rng = np.random.default_rng(0)
        chosen = sorted(rng.permutation(with_gt)[:IMAGES_PER_SET].tolist())
        images[key] = [val2017[int(i)] for i in chosen]
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(_fetch, [im for group in images.values() for im in group]))

    results: dict[str, Any] = {}
    for arm_name in args.arms:
        arm = arms.get_arm(arm_name)
        grounder = arm.build(arms.THREADS)
        results[arm_name] = {
            "description": arm.description,
            "model_fingerprint": arm.fingerprint(),
        }
        for key, (names, ids) in sets.items():
            t0 = time.perf_counter()
            results[arm_name][key] = _evaluate(grounder, names, ids, images[key], gt)
            print(
                f"{arm_name} {key}: mean AP50 {results[arm_name][key]['mean_ap50']} over "
                f"{results[arm_name][key]['categories_scored']} categories "
                f"({time.perf_counter() - t0:.0f} s)",
                flush=True,
            )
        grounder.unload()

    report = {
        "benchmark": "LVIS v1 val (COCO val2017 images) class-aware AP50, 24-prompt sets",
        "provenance": common.provenance(),
        "protocol": {
            "images_per_set": {key: len(group) for key, group in images.items()},
            "image_choice": "seeded sample of val2017 images with >= 1 box of a category in the "
            "set; this enriches for positives, so the AP is not comparable to LVIS AP",
            "min_boxes_per_category": MIN_BOXES_PER_CATEGORY,
            "score_floor": SCORE_FLOOR,
            "postprocessing": "filter_and_nms_detections with its defaults",
            "prompt_sets": {key: names for key, (names, _ids) in sets.items()},
            "unseen_names_dropped": list(INDIRECTLY_SUPERVISED),
            "single_run": "one run, no confidence intervals",
        },
        "results": results,
    }
    common.write_artifact(args.out, report)


if __name__ == "__main__":
    main()
