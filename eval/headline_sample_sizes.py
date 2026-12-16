"""Derive the sample sizes quoted next to the retrieval R@1 and distillation F1 headlines.

CPU only. Reuses the selection code of the M2 and M4 benchmarks; no model is loaded.
Run from the repo root: `PYTHONPATH=. python -m eval.headline_sample_sizes`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval.bench_m2_grounding_siglip2 import (
    DEFAULT_COCO_VAL_DIR,
    _git_revision,
    _load_stratified_lvis_minival,
    _select_retrieval_crops,
)
from eval.bench_m4_vlm_distillation import _build_split_queries


def _retrieval(lvis_json: Path, coco_val_dir: Path) -> dict[str, Any]:
    cats, images, image_paths, annotations = _load_stratified_lvis_minival(
        lvis_json, coco_val_dir, num_images=100, seed=42
    )
    crops, labels, image_ids = _select_retrieval_crops(cats, image_paths, annotations)
    return {
        "source": "eval/bench_m2_grounding_siglip2.py::_select_retrieval_crops (seed 42)",
        "images_in_subset": len(images),
        "crops": len(crops),
        "images_contributing_crops": len(set(image_ids)),
        "unique_query_labels": len(set(labels)),
        "image_ids_contributing_crops": sorted(set(image_ids)),
    }


def _distillation(davis_root: Path) -> dict[str, Any]:
    val_txt = davis_root / "ImageSets" / "2017" / "val.txt"
    sequences = sorted(ln.strip() for ln in val_txt.read_text().splitlines() if ln.strip())
    # Same even/odd split as bench_m4_vlm_distillation.main().
    train = _build_split_queries(sequences[0::2], split_name="train")
    held_out = _build_split_queries(sequences[1::2], split_name="eval")
    train_queries = {item["question"] for item in train}
    eval_queries = {item["question"] for item in held_out}
    return {
        "source": "eval/bench_m4_vlm_distillation.py::_build_split_queries",
        "eval_videos": len({item["seq"] for item in held_out}),
        "eval_video_query_pairs": len(held_out),
        "eval_positive_pairs": sum(bool(item["ground_truth"]) for item in held_out),
        "eval_pairs_whose_query_string_is_in_train": sum(
            item["question"] in train_queries for item in held_out
        ),
        "unique_eval_query_strings": len(eval_queries),
        "unique_eval_query_strings_in_train": len(eval_queries & train_queries),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("docs/benchmarks/headline_sample_sizes.json")
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")

    report = {
        "git": _git_revision(),
        "retrieval_r_at_1": _retrieval(
            Path("data/raw/lvis/lvis_v1_val.json"), DEFAULT_COCO_VAL_DIR
        ),
        "distillation_f1": _distillation(Path("data/raw/davis2017/DAVIS")),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
