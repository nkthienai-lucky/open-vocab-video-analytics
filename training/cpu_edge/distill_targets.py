"""Build the distillation targets: human boxes + teacher proposals, each with a region embedding.

Per manifest image a target is one of
  * a COCO human box (80 COCO names),
  * an LVIS v1 human box of a training category that is not a COCO name (federated negatives as in
    merge_labels.py),
  * a teacher proposal (OWL-ViT v1 base/32, `distill_teacher.py`) whose best TRAINING name is not
    a COCO name, that no human box already covers (IoU < 0.7), and whose class LVIS does not settle
    for the image, weighted by min(1, p / REF_SCORE).
Every target also gets the teacher embedding of the teacher box with the highest IoU (>= 0.5), or
none. Held-out names appear nowhere: not as a class, not in the teacher's best-name choice.

Writes `<data>/train_targets_distill.npz` (+ `.embeds.npy` for memory mapping). `python -I`.

    python -I training/cpu_edge/distill_targets.py --data <repo>/data/cpu-edge
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.append(str(HERE))
from distill_vocab import claimed_categories, normalise, surface_names  # noqa: E402
from merge_labels import UNKNOWN_WEIGHT, LVIS_OVERRIDES, map_names  # noqa: E402,F401
from vocabulary import COCO, DISTILLED  # noqa: E402

REF_SCORE = 0.3
MIN_TARGET_SCORE = 0.02
MAX_TEACHER_TARGETS = 100
SAME_OBJECT_IOU = 0.70
EMBED_IOU = 0.5


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    out: np.ndarray = inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)
    return out


def category_to_name(
    names: list[str], categories: list[dict[str, Any]], held_out_ids: set[int]
) -> dict[int, int]:
    """LVIS category id -> index in `names` for every category that carries human boxes."""
    index = {normalise(n): i for i, n in enumerate(names)}
    coco_claimed = {i for ids in claimed_categories(COCO, categories).values() for i in ids}
    mapping: dict[int, int] = {}
    for name, ids in map_names(DISTILLED, categories).items():
        for cid in ids:
            mapping[cid] = names.index(name)
    surface = surface_names(categories)
    for c in categories:
        cid = int(c["id"])
        if cid in held_out_ids or cid in coco_claimed or cid in mapping:
            continue
        i = index.get(normalise(surface[cid]))
        if i is not None:
            mapping[cid] = i
    if held_out_ids & set(mapping):
        raise ValueError("a held-out category would be supervised")
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    split = json.loads((REPO / "eval" / "davis_quality" / "split_unseen_names.json").read_text())
    names: list[str] = split["train_names"]
    held_out_ids = {int(h["id"]) for h in split["held_out"]}
    n_coco = len(COCO)
    n_classes = len(names)

    ids = [int(x) for x in (HERE / "manifest_image_ids.txt").read_text().split()]
    row_of = {i: r for r, i in enumerate(ids)}
    wanted = set(ids)
    ann_dir = args.data / "annotations"

    coco = json.loads((ann_dir / "instances_train2017.json").read_text())
    coco_class = {c: i for i, c in enumerate(sorted(c["id"] for c in coco["categories"]))}
    size_of = {
        int(im["id"]): (float(im["width"]), float(im["height"]))
        for im in coco["images"]
        if int(im["id"]) in wanted
    }
    human: dict[int, list[list[float]]] = {}
    for ann in coco["annotations"]:
        iid = int(ann["image_id"])
        if iid in wanted and not ann.get("iscrowd"):
            x, y, w, h = ann["bbox"]
            if w >= 2 and h >= 2:
                human.setdefault(iid, []).append(
                    [x, y, x + w, y + h, float(coco_class[int(ann["category_id"])])]
                )
    del coco

    lvis = json.loads((ann_dir / "lvis_v1_train.json").read_text())
    cat_to_name = category_to_name(names, lvis["categories"], held_out_ids)
    lvis_images = {
        int(im["id"]): (
            {int(c) for c in im["neg_category_ids"]},
            {int(c) for c in im["not_exhaustive_category_ids"]},
        )
        for im in lvis["images"]
        if int(im["id"]) in wanted
    }
    lvis_boxes: dict[int, list[list[float]]] = {}
    for ann in lvis["annotations"]:
        iid, cid = int(ann["image_id"]), int(ann["category_id"])
        if iid in wanted and cid in cat_to_name and not ann.get("iscrowd"):
            x, y, w, h = ann["bbox"]
            if w >= 2 and h >= 2:
                lvis_boxes.setdefault(iid, []).append([x, y, x + w, y + h, float(cat_to_name[cid])])
    names_of_cat: dict[int, list[int]] = {}
    for cid, i in cat_to_name.items():
        names_of_cat.setdefault(i, []).append(cid)
    del lvis

    teacher = np.load(args.data / "teacher_manifest.npz")
    if [int(i) for i in teacher["ids"]] != ids:
        raise SystemExit("teacher dump was made for another image list")
    t_off, t_boxes = teacher["offsets"], teacher["boxes"]
    t_obj = teacher["objectness"].astype(np.float32)
    t_cls = teacher["best_name"].astype(np.int64)
    t_embeds = teacher["embeds"]

    weights = np.ones((len(ids), n_classes), dtype=np.float32)
    weights[:, n_coco:] = UNKNOWN_WEIGHT
    rows: list[np.ndarray] = []
    embed_index: list[np.ndarray] = []
    offsets = [0]
    counts = {
        "coco_human": 0,
        "lvis_human": 0,
        "lvis_human_dropped_same_box_as_coco": 0,
        "teacher_kept": 0,
        "teacher_dropped_coco_name": 0,
        "teacher_dropped_below_score": 0,
        "teacher_dropped_lvis_settles_class": 0,
        "teacher_dropped_same_box_as_human": 0,
        "teacher_dropped_over_cap": 0,
        "human_with_embedding": 0,
    }
    for r, image_id in enumerate(ids):
        w_img, h_img = size_of[image_id]
        scale = np.asarray([w_img, h_img, w_img, h_img], dtype=np.float32)
        coco_rows = np.asarray(human.get(image_id, []), dtype=np.float32).reshape(-1, 5)
        lvis_rows = np.asarray(lvis_boxes.get(image_id, []), dtype=np.float32).reshape(-1, 5)
        settled: set[int] = set()
        ignore: set[int] = set()
        if image_id in lvis_images:
            negative, not_exhaustive = lvis_images[image_id]
            annotated = {int(c) for c in lvis_rows[:, 4]}
            for cls, cats in names_of_cat.items():
                if any(c in not_exhaustive for c in cats):
                    ignore.add(cls)
                elif cls in annotated or all(c in negative for c in cats):
                    settled.add(cls)
                    weights[r, cls] = 1.0
        if len(lvis_rows) and len(coco_rows):
            same = iou_matrix(lvis_rows[:, :4], coco_rows[:, :4]).max(axis=1) >= SAME_OBJECT_IOU
            ignore.update(int(c) for c in lvis_rows[same, 4])
            counts["lvis_human_dropped_same_box_as_coco"] += int(same.sum())
            lvis_rows = lvis_rows[~same]
        for cls in ignore:
            weights[r, cls] = 0.0
        human_rows = np.concatenate([coco_rows, lvis_rows], axis=0)
        counts["coco_human"] += len(coco_rows)
        counts["lvis_human"] += len(lvis_rows)

        sl = slice(int(t_off[r]), int(t_off[r + 1]))
        tb = t_boxes[sl] * scale
        tp, tc = t_obj[sl], t_cls[sl]
        keep = np.zeros(len(tb), dtype=bool)
        for j in np.argsort(-tp):
            cls = int(tc[j])
            if cls < n_coco:
                counts["teacher_dropped_coco_name"] += 1
            elif tp[j] < MIN_TARGET_SCORE:
                counts["teacher_dropped_below_score"] += 1
            elif cls in settled:
                counts["teacher_dropped_lvis_settles_class"] += 1
            elif keep.sum() >= MAX_TEACHER_TARGETS:
                counts["teacher_dropped_over_cap"] += 1
            else:
                keep[j] = True
        if len(human_rows) and keep.any():
            covered = iou_matrix(tb[keep], human_rows[:, :4]).max(axis=1) >= SAME_OBJECT_IOU
            idx = np.flatnonzero(keep)
            counts["teacher_dropped_same_box_as_human"] += int(covered.sum())
            keep[idx[covered]] = False
        counts["teacher_kept"] += int(keep.sum())

        # Rows: x1 y1 x2 y2 class weight. Human weight 1, teacher min(1, p / REF_SCORE).
        h_part = np.concatenate([human_rows, np.ones((len(human_rows), 1), np.float32)], axis=1)
        t_part = np.concatenate(
            [
                tb[keep],
                tc[keep, None].astype(np.float32),
                np.minimum(1.0, tp[keep, None] / REF_SCORE),
            ],
            axis=1,
        )
        merged = np.concatenate([h_part, t_part], axis=0).astype(np.float32)
        # Embedding index: the teacher box with the highest IoU (>= 0.5) to the target.
        if len(merged) and len(tb):
            overlap = iou_matrix(merged[:, :4], tb)
            best = overlap.argmax(axis=1)
            has = overlap[np.arange(len(merged)), best] >= EMBED_IOU
            index = np.where(has, int(t_off[r]) + best, -1).astype(np.int64)
        else:
            index = np.full(len(merged), -1, dtype=np.int64)
        counts["human_with_embedding"] += int((index[: len(human_rows)] >= 0).sum())
        rows.append(merged)
        embed_index.append(index)
        offsets.append(offsets[-1] + len(merged))
        if r % 5000 == 0:
            print(f"{r}/{len(ids)}", flush=True)

    out = args.data / "train_targets_distill.npz"
    tmp = out.with_name("train_targets_distill.tmp.npz")
    np.savez(
        tmp,
        ids=np.asarray(ids, dtype=np.int64),
        offsets=np.asarray(offsets, dtype=np.int64),
        boxes=np.concatenate(rows, axis=0),
        embed_index=np.concatenate(embed_index),
        negative_weights=weights.astype(np.float16),
        names_sha256=np.asarray(split["train_names_sha256"]),
    )
    os.replace(tmp, out)
    np.save(args.data / "teacher_manifest_embeds.npy", t_embeds)
    summary = {"images": len(ids), "targets": int(offsets[-1]), "classes": n_classes, **counts}
    (args.data / "train_targets_distill.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
