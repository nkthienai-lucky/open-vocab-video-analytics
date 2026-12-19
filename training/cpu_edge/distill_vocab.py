"""Vocabulary and the a-priori held-out name split of the ViLD-style distillation phase.

Training names (`names`) are what the student's text-space region embeddings are evaluated against
during training: the 80 COCO names, the 133 names of the earlier phase (`vocabulary.DISTILLED`), the
remaining LVIS v1 categories that are not held out, and 67 "stuff" names that keep the teacher from
calling grass or sky an object.

Held-out names (`held_out`) are LVIS categories drawn by a seeded random choice, before any
training, from the categories that
  * are not claimed by a COCO name, a name of the earlier phase, a DAVIS prompt or an absent prompt,
  * have at least `MIN_VAL_BOXES` boxes in the LVIS v1 val images that belong to COCO val2017.
They get no boxes, no text embedding in any training step and no pseudo-label name. A control set
of trained LVIS names is drawn the same way. `python -I`, no torch needed.

    python -I training/cpu_edge/distill_vocab.py --lvis-train <lvis_v1_train.json> \
        --lvis-val <lvis_v1_val.json> --out eval/davis_quality/split_unseen_names.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))
from vocabulary import COCO, DISTILLED  # noqa: E402

SEED = 20261219
N_HELD_OUT = 100
N_CONTROL = 60
MIN_VAL_BOXES = 15

DAVIS_PROMPTS = [
    "person", "car", "bicycle", "motorcycle", "dog", "horse", "cow", "camel", "goat", "pig",
    "fish", "bird", "box", "backpack", "gun",
]  # fmt: skip
ABSENT = [
    "elephant", "giraffe", "zebra", "penguin", "piano", "violin", "refrigerator", "microwave oven",
    "pizza", "submarine",
]  # fmt: skip

STUFF = [
    "sky", "cloud", "grass", "tree", "bush", "plant", "flower", "leaves", "hill", "mountain",
    "rock", "stone", "sand", "dirt", "gravel", "mud", "snow", "ice", "water", "river", "lake",
    "sea", "wave", "waterfall", "fog", "smoke", "fire", "road", "pavement", "sidewalk", "street",
    "railroad track", "floor", "carpet", "rug", "tile", "wall", "ceiling", "roof", "window",
    "door", "building", "bridge", "tower", "house", "fence post", "field", "meadow", "forest",
    "beach", "desert", "table top", "counter", "shelf", "curtain", "wood", "metal", "paper",
    "cardboard", "plastic", "fabric", "glass", "concrete", "brick", "background", "shadow",
    "reflection",
]  # fmt: skip
assert len(STUFF) == 67 and len(set(STUFF)) == 67


def normalise(text: str) -> str:
    text = re.sub(r"_?\(.*?\)", "", text).replace("_", " ").replace("-", " ")
    return " ".join(text.lower().split())


def surface_names(categories: list[dict[str, Any]]) -> dict[int, str]:
    """One distinct text name per LVIS category id.

    The normalised category name, or, when two categories collapse to the same string, the name
    with its parenthesised qualifier ("bow weapon").
    """
    base = {int(c["id"]): normalise(c["name"]) for c in categories}
    counts: dict[str, int] = {}
    for name in base.values():
        counts[name] = counts.get(name, 0) + 1
    out: dict[int, str] = {}
    for c in categories:
        cid = int(c["id"])
        name = base[cid]
        if counts[name] > 1:
            qualifier = re.search(r"\((.*?)\)", c["name"])
            name = normalise(f"{name} {qualifier.group(1)}") if qualifier else name
        out[cid] = name
    if len(set(out.values())) != len(out):
        raise ValueError("surface names are not distinct")
    return out


def claimed_categories(names: list[str], categories: list[dict[str, Any]]) -> dict[str, list[int]]:
    """LVIS category ids whose name or synonym equals one of `names` (normalised)."""
    index: dict[str, list[int]] = {}
    for c in categories:
        for s in {normalise(c["name"]), *(normalise(s) for s in c["synonyms"])}:
            index.setdefault(s, []).append(int(c["id"]))
    return {n: sorted(index[normalise(n)]) for n in names if normalise(n) in index}


def val_box_counts(lvis_val: dict[str, Any]) -> dict[int, int]:
    """Boxes per category over the LVIS v1 val images that are COCO val2017 images."""
    images = {int(im["id"]) for im in lvis_val["images"] if "/val2017/" in im["coco_url"]}
    counts: dict[int, int] = {}
    for ann in lvis_val["annotations"]:
        if int(ann["image_id"]) in images:
            counts[int(ann["category_id"])] = counts.get(int(ann["category_id"]), 0) + 1
    return counts


def build_split(
    categories: list[dict[str, Any]], counts: dict[int, int], seed: int = SEED
) -> dict[str, Any]:
    surface = surface_names(categories)
    protected = COCO + DISTILLED + DAVIS_PROMPTS + ABSENT + STUFF
    claimed = {i for ids in claimed_categories(protected, categories).values() for i in ids}
    eligible = sorted(
        int(c["id"])
        for c in categories
        if int(c["id"]) not in claimed and counts.get(int(c["id"]), 0) >= MIN_VAL_BOXES
    )
    rng = np.random.default_rng(seed)
    held = sorted(int(i) for i in rng.choice(eligible, size=N_HELD_OUT, replace=False))
    trained_pool = sorted(
        int(c["id"])
        for c in categories
        if int(c["id"]) not in set(held) and counts.get(int(c["id"]), 0) >= MIN_VAL_BOXES
    )
    control = sorted(int(i) for i in rng.choice(trained_pool, size=N_CONTROL, replace=False))

    coco_claimed = {
        i for ids in claimed_categories(COCO, categories).values() for i in ids
    }  # LVIS categories whose boxes COCO's human boxes already cover
    names: list[str] = list(COCO)
    seen = {normalise(n) for n in names}
    for n in DISTILLED:
        names.append(n)
        seen.add(normalise(n))
    distilled_claimed = {
        i for ids in claimed_categories(DISTILLED, categories).values() for i in ids
    }
    for c in categories:
        cid = int(c["id"])
        if cid in set(held) or cid in coco_claimed or cid in distilled_claimed:
            continue
        name = surface[cid]
        if normalise(name) in seen:
            continue
        names.append(name)
        seen.add(normalise(name))
    for n in STUFF:
        if normalise(n) not in seen:
            names.append(n)
            seen.add(normalise(n))
    held_names = [surface[i] for i in held]
    if {normalise(n) for n in names} & {normalise(n) for n in held_names}:
        raise ValueError(f"held-out name in training vocabulary: {({normalise(n) for n in names} & {normalise(n) for n in held_names})}")
    return {
        "seed": seed,
        "eligible_categories": len(eligible),
        "held_out": [{"id": i, "name": surface[i]} for i in held],
        "control_trained": [{"id": i, "name": surface[i]} for i in control],
        "train_names": names,
        "n_train_names": len(names),
        "n_coco": len(COCO),
        "n_distilled_phase1": len(DISTILLED),
        "n_stuff": len(STUFF),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lvis-train", type=Path, required=True)
    parser.add_argument("--lvis-val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists; the split is written once")
    categories = json.loads(args.lvis_train.read_text())["categories"]
    counts = val_box_counts(json.loads(args.lvis_val.read_text()))
    split = build_split(categories, counts)
    split["description"] = (
        "A-priori split of LVIS v1 categories for the ViLD-style distillation phase "
        "(selection_rule_student_distill.json). held_out: no boxes, no text embedding and no "
        "pseudo-label name in any training step. control_trained: trained names drawn the same "
        "way, for contrast. Written before any training or evaluation run of this phase."
    )
    split["train_names_sha256"] = hashlib.sha256("\n".join(split["train_names"]).encode()).hexdigest()
    args.out.write_text(json.dumps(split, indent=1) + "\n")
    print(
        f"{split['n_train_names']} training names, {len(split['held_out'])} held out of "
        f"{split['eligible_categories']} eligible, {len(split['control_trained'])} control"
    )


if __name__ == "__main__":
    main()
