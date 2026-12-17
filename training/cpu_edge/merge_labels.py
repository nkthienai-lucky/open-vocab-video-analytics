"""Build the student's training targets from human boxes and teacher pseudo-labels.

- COCO names: COCO 2017 human boxes.
- Distilled names that are also an LVIS v1 category: LVIS human boxes, plus teacher boxes only where
  LVIS does not settle the class for that image (not annotated either way, or marked
  non-exhaustive). The teacher alone recovers only about a quarter of these human boxes.
- Distilled names without an LVIS category: teacher boxes.
- UNSEEN names: nothing.

LVIS is federated, so every image also gets a weight per class for the "this class is not here"
term of the loss: 1 where absence is verified or the annotation is exhaustive, 0 where LVIS says
the class is present but not exhaustively boxed, and UNKNOWN_WEIGHT where nobody looked.

Writes `<data>/train_targets.npz` and records the counts in manifest.json. `python -I`.

    python -I training/cpu_edge/merge_labels.py --data <repo>/data/cpu-edge
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))
from vocabulary import COCO, DISTILLED, TRAIN_NAMES, UNSEEN  # noqa: E402

TEACHER_MIN_SCORE = 0.35
SAME_OBJECT_IOU = 0.70
UNKNOWN_WEIGHT = 0.25
# Names whose LVIS category cannot be found by an unambiguous synonym match. An empty list keeps
# the name teacher-only: "fireplug" is LVIS's word for the COCO class "fire hydrant".
LVIS_OVERRIDES: dict[str, list[str]] = {
    "fish": ["fish"],
    "bow": ["bow_(weapon)"],
    "pan": ["pan_(for_cooking)"],
    "mailbox": ["mailbox_(at_home)", "postbox_(public)"],
    "pig": ["hog"],
    "fireplug": [],
    "jeans": ["jean"],
    "golf cart": ["golfcart"],
    "street light": ["streetlight"],
    "chainsaw": ["chainsaw"],
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _normalise(text: str) -> str:
    text = re.sub(r"_?\(.*?\)", "", text).replace("_", " ").replace("-", " ")
    return " ".join(text.lower().split())


def map_names(names: list[str], categories: list[dict[str, Any]]) -> dict[str, list[int]]:
    """LVIS category ids of each name that has any; every category goes to at most one name."""
    by_name = {c["name"]: int(c["id"]) for c in categories}
    out: dict[str, list[int]] = {}
    for name in names:
        if name in LVIS_OVERRIDES:
            ids = [by_name[n] for n in LVIS_OVERRIDES[name] if n in by_name]
        else:
            ids = [
                int(c["id"])
                for c in categories
                if _normalise(name) in {_normalise(s) for s in c["synonyms"]}
            ]
            if len(ids) > 1:
                raise ValueError(f"{name!r} matches several LVIS categories; add an override")
        if ids:
            out[name] = ids
    claimed = [i for ids in out.values() for i in ids]
    if len(claimed) != len(set(claimed)):
        raise ValueError("one LVIS category was mapped to two names")
    return out


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    out: np.ndarray = inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)
    return out


def _boxes_by_image(
    annotations: list[dict[str, Any]], wanted: set[int], class_of: dict[int, int]
) -> dict[int, list[list[float]]]:
    out: dict[int, list[list[float]]] = {}
    for ann in annotations:
        image_id = int(ann["image_id"])
        cls = class_of.get(int(ann["category_id"]))
        if image_id not in wanted or cls is None or ann.get("iscrowd"):
            continue
        x, y, w, h = ann["bbox"]
        if w < 2 or h < 2:
            continue
        out.setdefault(image_id, []).append([x, y, x + w, y + h, float(cls)])
    return out


def _rows(boxes: list[list[float]] | None) -> np.ndarray:
    return np.asarray(boxes or [], dtype=np.float32).reshape(-1, 5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()

    ids = [int(x) for x in (HERE / "manifest_image_ids.txt").read_text().split()]
    wanted = set(ids)
    ann_dir = args.data / "annotations"

    coco = json.loads((ann_dir / "instances_train2017.json").read_text())
    coco_class = {c: i for i, c in enumerate(sorted(c["id"] for c in coco["categories"]))}
    assert len(coco_class) == len(COCO)
    coco_boxes = _boxes_by_image(coco["annotations"], wanted, coco_class)
    del coco

    lvis = json.loads((ann_dir / "lvis_v1_train.json").read_text())
    mapping = map_names(DISTILLED, lvis["categories"])
    unseen_ids = {i for v in map_names(UNSEEN, lvis["categories"]).values() for i in v}
    mapped_ids = {i for v in mapping.values() for i in v}
    if mapped_ids & unseen_ids:
        raise ValueError("an UNSEEN LVIS category would be supervised")
    lvis_class = {i: TRAIN_NAMES.index(name) for name, v in mapping.items() for i in v}
    lvis_boxes = _boxes_by_image(lvis["annotations"], wanted, lvis_class)
    lvis_images = {
        int(im["id"]): (
            {int(c) for c in im["neg_category_ids"]},
            {int(c) for c in im["not_exhaustive_category_ids"]},
        )
        for im in lvis["images"]
        if int(im["id"]) in wanted
    }
    del lvis

    teacher: dict[int, np.ndarray] = {}
    with (args.data / "teacher_labels.jsonl").open() as fh:
        for line in fh:
            row = json.loads(line)
            if int(row["id"]) in wanted:
                raw = np.asarray(row["boxes"], dtype=np.float32).reshape(-1, 6)
                raw = raw[raw[:, 4] >= TEACHER_MIN_SCORE]
                teacher[int(row["id"])] = np.concatenate(
                    [raw[:, :4], raw[:, 5:6] + len(COCO)], axis=1
                )
    if len(teacher) != len(ids):
        raise RuntimeError(f"teacher labels cover {len(teacher)} of {len(ids)} manifest images")

    n_classes = len(TRAIN_NAMES)
    weights = np.ones((len(ids), n_classes), dtype=np.float32)
    weights[:, len(COCO) :] = UNKNOWN_WEIGHT
    all_boxes: list[np.ndarray] = []
    offsets = [0]
    counts = {
        "coco_human": 0,
        "lvis_human": 0,
        "lvis_human_dropped_same_box_as_coco": 0,
        "teacher_kept": 0,
        "teacher_dropped_lvis_settles_class": 0,
        "teacher_dropped_same_box_as_human": 0,
    }
    for row_index, image_id in enumerate(ids):
        human_coco = _rows(coco_boxes.get(image_id))
        human_lvis = _rows(lvis_boxes.get(image_id))
        settled: set[int] = set()
        ignore: set[int] = set()
        if image_id in lvis_images:
            negative, not_exhaustive = lvis_images[image_id]
            annotated = {int(c) for c in human_lvis[:, 4]}
            for name, category_ids in mapping.items():
                cls = TRAIN_NAMES.index(name)
                if any(c in not_exhaustive for c in category_ids):
                    ignore.add(cls)
                elif cls in annotated or all(c in negative for c in category_ids):
                    settled.add(cls)
                    weights[row_index, cls] = 1.0

        if len(human_lvis) and len(human_coco):
            same = _iou_matrix(human_lvis[:, :4], human_coco[:, :4]).max(axis=1) >= SAME_OBJECT_IOU
            # "pony" on a COCO horse: keep the COCO box, and do not teach that it is not a pony.
            ignore.update(int(c) for c in human_lvis[same, 4])
            counts["lvis_human_dropped_same_box_as_coco"] += int(same.sum())
            human_lvis = human_lvis[~same]

        pseudo = teacher[image_id]
        if len(pseudo):
            unsettled = np.asarray([int(c) not in settled for c in pseudo[:, 4]], dtype=bool)
            counts["teacher_dropped_lvis_settles_class"] += int((~unsettled).sum())
            pseudo = pseudo[unsettled]
        human = np.concatenate([human_coco, human_lvis], axis=0)
        if len(pseudo) and len(human):
            new = _iou_matrix(pseudo[:, :4], human[:, :4]).max(axis=1) < SAME_OBJECT_IOU
            counts["teacher_dropped_same_box_as_human"] += int((~new).sum())
            pseudo = pseudo[new]

        for cls in ignore:
            weights[row_index, cls] = 0.0
        counts["coco_human"] += len(human_coco)
        counts["lvis_human"] += len(human_lvis)
        counts["teacher_kept"] += len(pseudo)
        merged = np.concatenate([human, pseudo], axis=0)
        all_boxes.append(merged)
        offsets.append(offsets[-1] + len(merged))

    out_path = args.data / "train_targets.npz"
    tmp = out_path.with_name("train_targets.tmp.npz")
    np.savez_compressed(
        tmp,
        ids=np.asarray(ids, dtype=np.int64),
        offsets=np.asarray(offsets, dtype=np.int64),
        boxes=np.concatenate(all_boxes, axis=0),
        negative_weights=weights,
    )
    os.replace(tmp, out_path)

    manifest_path = HERE / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["supervision"] = {
        "description": "Human boxes (COCO for the 80 COCO names, LVIS v1 for the distilled names "
        "that are LVIS categories) merged with OmDet-Turbo pseudo-labels for the distilled names. "
        "No supervision of any kind for the unseen names.",
        "teacher": "omlab/omdet-turbo-swin-tiny-hf at 0baefcd002897ce30b1f5e840591fe0e7b99d3fb, "
        "Apache-2.0",
        "teacher_min_score": TEACHER_MIN_SCORE,
        "same_object_iou": SAME_OBJECT_IOU,
        "negative_weight_when_class_unknown": UNKNOWN_WEIGHT,
        "negative_weight_when_class_not_exhaustive": 0.0,
        "names": {
            "coco": len(COCO),
            "distilled": len(DISTILLED),
            "distilled_with_lvis_human_boxes": len(mapping),
            "distilled_teacher_only": sorted(set(DISTILLED) - set(mapping)),
            "unseen": list(UNSEEN),
        },
        "images_in_lvis_train": len(lvis_images),
        "boxes": counts,
        "targets_sha256": sha256_file(out_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["supervision"], indent=2))


if __name__ == "__main__":
    main()
