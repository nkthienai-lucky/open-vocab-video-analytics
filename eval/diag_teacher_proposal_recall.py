"""Diagnostic: do the teacher's proposals cover boxes of held-out and trained LVIS categories?

On the training manifest images (LVIS v1 train boxes), the share of GT boxes of the held-out and of
the trained non-COCO categories that a dumped teacher box hits at IoU >= 0.5, over the 100 dumped
boxes and over the subset that becomes a training target (objectness >= 0.05, best 40). The teacher
objectness is the maximum over the TRAINING names, so this is the recall the student can learn from
for names it never sees. Report-only; not a selection criterion.

    python eval/diag_teacher_proposal_recall.py --data data/cpu-edge --out <new.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training" / "cpu_edge"))
from distill_targets import MAX_TEACHER_TARGETS, MIN_TARGET_SCORE, iou_matrix  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    split = json.loads((REPO / "eval" / "davis_quality" / "split_unseen_names.json").read_text())
    held = {int(h["id"]) for h in split["held_out"]}
    ids = [int(x) for x in (REPO / "training/cpu_edge/manifest_image_ids.txt").read_text().split()]
    row = {i: r for r, i in enumerate(ids)}
    lvis = json.loads((args.data / "annotations" / "lvis_v1_train.json").read_text())
    coco = json.loads((args.data / "annotations" / "instances_train2017.json").read_text())
    size = {int(im["id"]): (float(im["width"]), float(im["height"])) for im in coco["images"]}
    del coco
    teacher = np.load(args.data / "teacher_manifest.npz")
    off, boxes, obj = teacher["offsets"], teacher["boxes"], teacher["objectness"].astype(np.float32)
    hits = {"held_out": [0, 0, 0], "trained": [0, 0, 0]}  # total, in 100, in targets
    for ann in lvis["annotations"]:
        iid = int(ann["image_id"])
        if iid not in row:
            continue
        w, h = size[iid]
        x, y, bw, bh = ann["bbox"]
        if bw < 2 or bh < 2:
            continue
        gt = np.asarray([[x, y, x + bw, y + bh]], dtype=np.float32)
        r = row[iid]
        sl = slice(int(off[r]), int(off[r + 1]))
        tb = boxes[sl] * np.asarray([w, h, w, h], dtype=np.float32)
        iou = iou_matrix(gt, tb)[0] if len(tb) else np.zeros(0)
        order = np.argsort(-obj[sl])
        target = [j for j in order if obj[sl][j] >= MIN_TARGET_SCORE][:MAX_TEACHER_TARGETS]
        key = "held_out" if int(ann["category_id"]) in held else "trained"
        hits[key][0] += 1
        hits[key][1] += int(len(iou) and iou.max() >= 0.5)
        hits[key][2] += int(len(target) and iou[target].max() >= 0.5)
    out = {
        k: {
            "gt_boxes": v[0],
            "recall_top100_dumped": round(v[1] / v[0], 4),
            "recall_training_targets": round(v[2] / v[0], 4),
        }
        for k, v in hits.items()
    }
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
