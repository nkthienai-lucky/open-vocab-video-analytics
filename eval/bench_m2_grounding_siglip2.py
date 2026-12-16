"""Real RTX 5060 benchmark for Grounding-DINO-Tiny, OWLv2, and SigLIP 2 + VectorGallery.

Three grounding protocols, selected with `--vocab`:

* `oracle` (default): each image is prompted with its ground-truth positive categories plus
  negatives/distractors (~20 prompts). This is the protocol behind the committed
  `m2_grounding_siglip2_benchmark.json`. Its AP is NOT comparable to standard LVIS AP.
* `full`: OWLv2 only, every image is prompted with all LVIS v1 categories, low score threshold,
  per-class NMS and top-300 detections per image.
* `oracle-matched`: the control for `full`. Same model call, threshold, NMS and detection cap,
  but each image is prompted with the `oracle` candidate categories. `full` minus
  `oracle-matched` is the cost of the vocabulary; `full` minus `oracle` is not.

All use the same seeded image subset and the repo's NumPy federated AP (not lvis-api).
Existing output files are never overwritten; pass a new `--out`.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np
from cv_edge_sdk.reid.gallery import VectorGallery

from ov_analytics.adapters import GroundingDinoAdapter, Owlv2Adapter, Siglip2Encoder
from ov_analytics.eval_metrics import (
    LvisAnnotation,
    LvisCategory,
    LvisImageInfo,
    LvisPrediction,
    compute_lvis_ap,
    compute_recall_at_k,
)
from ov_analytics.eval_metrics.lvis_full_vocab import select_topk_detections
from ov_analytics.runtime import NvmlGpuProbe, VramBudgetGovernor
from ov_analytics.schemas import VramBudgetConfig

DEFAULT_OUT_PATHS = {
    "oracle": Path("docs/benchmarks/m2_grounding_siglip2_benchmark.json"),
    "full": Path("docs/benchmarks/m2_lvis_owlv2_full_vocab.json"),
    "oracle-matched": Path("docs/benchmarks/m2_lvis_owlv2_oracle_matched.json"),
}
LVIS_VAL_URL = "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip"
DEFAULT_COCO_VAL_DIR = Path(
    "/home/ad1/Code/AI-Engineer-CV/smart-traffic-vn/data/raw/coco_val2017/val2017"
)


def _ensure_lvis_val_json(lvis_dir: Path) -> Path:
    json_path = lvis_dir / "lvis_v1_val.json"
    if json_path.is_file():
        return json_path
    lvis_dir.mkdir(parents=True, exist_ok=True)
    zip_path = lvis_dir / "lvis_v1_val.json.zip"
    if not zip_path.is_file():
        print(f"Downloading LVIS v1.0 val annotations to {zip_path}...")
        urllib.request.urlretrieve(LVIS_VAL_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(lvis_dir)
    if not json_path.is_file():
        raise FileNotFoundError(f"Expected {json_path} after extracting {zip_path}")
    return json_path


def _image_filename(img_raw: dict[str, Any]) -> str:
    if "file_name" in img_raw and img_raw["file_name"]:
        return str(img_raw["file_name"])
    url = str(img_raw.get("coco_url", ""))
    return Path(urlparse(url).path).name


def _load_stratified_lvis_minival(
    lvis_json: Path,
    coco_val_dir: Path,
    *,
    num_images: int = 100,
    seed: int = 42,
) -> tuple[
    dict[int, LvisCategory],
    list[LvisImageInfo],
    dict[int, Path],
    list[LvisAnnotation],
]:
    raw = json.loads(lvis_json.read_text(encoding="utf-8"))
    cats: dict[int, LvisCategory] = {}
    for c in raw["categories"]:
        freq = str(c["frequency"])
        if freq not in ("r", "c", "f"):
            continue
        cats[int(c["id"])] = LvisCategory(
            id=int(c["id"]),
            name=str(c["name"]),
            frequency=freq,  # type: ignore[arg-type]
            image_count=int(c.get("image_count", 0)),
        )

    available_imgs: dict[int, tuple[LvisImageInfo, Path]] = {}
    for img in raw["images"]:
        fname = _image_filename(img)
        fpath = coco_val_dir / fname
        if not fpath.is_file():
            continue
        img_id = int(img["id"])
        info = LvisImageInfo(
            id=img_id,
            pos_category_ids=frozenset(int(x) for x in img.get("pos_category_ids", ())),
            neg_category_ids=frozenset(int(x) for x in img.get("neg_category_ids", ())),
            not_exhaustive_category_ids=frozenset(
                int(x) for x in img.get("not_exhaustive_category_ids", ())
            ),
        )
        available_imgs[img_id] = (info, fpath)

    anns_by_img: dict[int, list[LvisAnnotation]] = defaultdict(list)
    pos_cids_by_img: dict[int, set[int]] = defaultdict(set)
    for ann in raw["annotations"]:
        img_id = int(ann["image_id"])
        if img_id not in available_imgs:
            continue
        bbox = ann["bbox"]
        cid = int(ann["category_id"])
        pos_cids_by_img[img_id].add(cid)
        anns_by_img[img_id].append(
            LvisAnnotation(
                image_id=img_id,
                category_id=cid,
                bbox_xywh=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                is_crowd=bool(ann.get("iscrowd", 0)),
                ignore=bool(ann.get("ignore", 0)),
            )
        )

    # Populate pos_category_ids from annotations (lvis_v1_val.json omits it at image level).
    for img_id, (info, fpath) in list(available_imgs.items()):
        merged_pos = info.pos_category_ids | frozenset(pos_cids_by_img.get(img_id, ()))
        available_imgs[img_id] = (
            LvisImageInfo(
                id=info.id,
                pos_category_ids=merged_pos,
                neg_category_ids=info.neg_category_ids,
                not_exhaustive_category_ids=info.not_exhaustive_category_ids,
            ),
            fpath,
        )

    # Stratified deterministic sampling covering rare, common, and frequent categories.
    rng = random.Random(seed)
    rare_imgs: list[int] = []
    common_imgs: list[int] = []
    freq_imgs: list[int] = []
    for img_id, (info, _) in available_imgs.items():
        if not anns_by_img.get(img_id):
            continue
        freqs = {cats[cid].frequency for cid in info.pos_category_ids if cid in cats}
        if "r" in freqs:
            rare_imgs.append(img_id)
        elif "c" in freqs:
            common_imgs.append(img_id)
        elif "f" in freqs:
            freq_imgs.append(img_id)

    for bucket in (rare_imgs, common_imgs, freq_imgs):
        bucket.sort()
        rng.shuffle(bucket)

    selected_ids: list[int] = []
    seen: set[int] = set()
    for target_list, quota in ((rare_imgs, 35), (common_imgs, 35), (freq_imgs, 30)):
        for img_id in target_list:
            if len(selected_ids) >= num_images:
                break
            if img_id not in seen:
                selected_ids.append(img_id)
                seen.add(img_id)
            if sum(1 for x in selected_ids if x in target_list) >= quota:
                break

    all_pool = sorted(anns_by_img.keys())
    rng.shuffle(all_pool)
    for img_id in all_pool:
        if len(selected_ids) >= num_images:
            break
        if img_id not in seen:
            selected_ids.append(img_id)
            seen.add(img_id)

    selected_set = set(selected_ids)
    selected_infos = [available_imgs[iid][0] for iid in selected_ids]
    selected_paths = {iid: available_imgs[iid][1] for iid in selected_ids}
    selected_anns = [a for iid in selected_set for a in anns_by_img[iid]]
    return cats, selected_infos, selected_paths, selected_anns


def _oracle_candidate_ids(
    img_info: LvisImageInfo, cats: dict[int, LvisCategory], rng: random.Random
) -> list[int]:
    """Ground-truth positives first, then negatives, padded with random distractors to 20."""
    # Prioritize positive categories first so cap[:30] never drops GT classes.
    pos_ids = sorted(img_info.pos_category_ids & cats.keys())
    neg_ids = sorted((img_info.neg_category_ids & cats.keys()) - set(pos_ids))
    cand_ids = pos_ids + neg_ids
    if len(cand_ids) < 20:
        used_set = set(cand_ids)
        extras = [cid for cid in sorted(cats.keys()) if cid not in used_set]
        cand_ids.extend(rng.sample(extras, min(20 - len(cand_ids), len(extras))))
    return cand_ids[: max(30, len(pos_ids))]


def _bench_grounder(
    name: str,
    adapter: GroundingDinoAdapter | Owlv2Adapter,
    *,
    cats: dict[int, LvisCategory],
    images: list[LvisImageInfo],
    image_paths: dict[int, Path],
    annotations: list[LvisAnnotation],
    governor: VramBudgetGovernor,
    probe: NvmlGpuProbe,
    score_threshold: float,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    preds: list[LvisPrediction] = []
    latencies_ms: list[float] = []
    prompt_counts: list[int] = []
    total_prompt_chunks = 0
    peak_nvml_mb = probe.used_vram_mb()
    peak_torch_mb = 0.0

    # Warm up weights & CUDA kernels on a tiny dummy frame so latency reflects steady-state.
    adapter.ground(np.zeros((64, 64, 3), dtype=np.uint8), ["person"], score_threshold=0.5)

    for img_info in images:
        frame_bgr = cv2.imread(str(image_paths[img_info.id]))
        if frame_bgr is None:
            continue

        cand_ids = _oracle_candidate_ids(img_info, cats, rng)

        prompt_to_cid: dict[str, int] = {}
        prompts: list[str] = []
        for cid in cand_ids:
            clean_name = cats[cid].name.replace("_", " ").strip()
            if clean_name and clean_name not in prompt_to_cid:
                prompt_to_cid[clean_name] = cid
                prompts.append(clean_name)
        prompt_counts.append(len(prompts))
        total_prompt_chunks += (
            len(prompts) + adapter.max_prompts_per_call - 1
        ) // adapter.max_prompts_per_call

        t0 = time.perf_counter()
        dets = adapter.ground(frame_bgr, prompts, score_threshold=score_threshold)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())
        if adapter.last_peak_vram_mb is not None:
            peak_torch_mb = max(peak_torch_mb, adapter.last_peak_vram_mb)

        for det in dets:
            cid_opt = prompt_to_cid.get(det.label)
            if cid_opt is None:
                continue
            preds.append(
                LvisPrediction(
                    image_id=img_info.id,
                    category_id=cid_opt,
                    bbox_xyxy=det.xyxy,
                    score=det.conf,
                )
            )

    eval_res = compute_lvis_ap(
        categories=list(cats.values()),
        images=images,
        annotations=annotations,
        predictions=preds,
    )
    adapter.unload()
    governor.evict_tier("hot")

    return {
        "model_id": adapter.model_id,
        "display_name": name,
        "precision": "bf16",
        "score_threshold": score_threshold,
        "num_images": len(images),
        "mean_prompts_per_image": round(float(np.mean(prompt_counts)), 2),
        "total_prompt_chunks": int(total_prompt_chunks),
        "ap": round(eval_res.ap, 4),
        "ap_rare": round(eval_res.ap_rare, 4) if eval_res.ap_rare is not None else None,
        "ap_common": round(eval_res.ap_common, 4) if eval_res.ap_common is not None else None,
        "ap_frequent": round(eval_res.ap_frequent, 4) if eval_res.ap_frequent is not None else None,
        "num_evaluated_categories": eval_res.num_evaluated_categories,
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 2),
        "peak_torch_vram_mb": round(peak_torch_mb, 1),
        "peak_nvml_vram_mb": int(peak_nvml_mb),
    }


def _bench_owlv2_full_vocab(
    *,
    cats: dict[int, LvisCategory],
    images: list[LvisImageInfo],
    image_paths: dict[int, Path],
    annotations: list[LvisAnnotation],
    governor: VramBudgetGovernor,
    probe: NvmlGpuProbe,
    score_threshold: float,
    nms_iou: float,
    max_dets: int,
    chunk_size: int,
    vocab: str = "full",
    seed: int = 42,
) -> dict[str, Any]:
    all_cat_ids = sorted(cats)
    all_prompts = [cats[cid].name.replace("_", " ").strip() for cid in all_cat_ids]
    prompt_of = dict(zip(all_cat_ids, all_prompts, strict=True))
    rng = random.Random(seed)
    num_chunks = -(-len(all_prompts) // chunk_size)
    if num_chunks > 64:
        raise ValueError(
            f"{num_chunks} prompt chunks do not fit the adapter's 64-entry text-embedding cache; "
            f"raise --chunk-size (got {chunk_size})"
        )

    adapter = Owlv2Adapter(governor=governor, max_prompts_per_call=chunk_size)
    # First call loads weights and encodes all category prompts; later images hit the cache.
    t_warm = time.perf_counter()
    adapter.score_vocabulary(np.zeros((64, 64, 3), dtype=np.uint8), all_prompts)
    load_and_text_encode_ms = (time.perf_counter() - t_warm) * 1000.0

    preds: list[LvisPrediction] = []
    infer_ms: list[float] = []
    post_ms: list[float] = []
    dets_per_image: list[int] = []
    prompted_per_image: list[int] = []
    peak_nvml_mb = probe.used_vram_mb()
    peak_torch_mb = 0.0

    for done, img_info in enumerate(images, start=1):
        frame_bgr = cv2.imread(str(image_paths[img_info.id]))
        if frame_bgr is None:
            raise RuntimeError(f"Failed to read {image_paths[img_info.id]}")

        if vocab == "full":
            cat_ids, prompts = all_cat_ids, all_prompts
        else:
            cat_ids = _oracle_candidate_ids(img_info, cats, rng)
            prompts = [prompt_of[cid] for cid in cat_ids]
        prompted_per_image.append(len(prompts))

        t0 = time.perf_counter()
        boxes, scores = adapter.score_vocabulary(frame_bgr, prompts)
        t1 = time.perf_counter()
        sel = select_topk_detections(
            boxes, scores, score_threshold=score_threshold, nms_iou=nms_iou, max_dets=max_dets
        )
        t2 = time.perf_counter()
        infer_ms.append((t1 - t0) * 1000.0)
        post_ms.append((t2 - t1) * 1000.0)
        dets_per_image.append(int(sel.scores.size))

        peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())
        if adapter.last_peak_vram_mb is not None:
            peak_torch_mb = max(peak_torch_mb, adapter.last_peak_vram_mb)

        for box, cls_idx, score in zip(sel.boxes_xyxy, sel.class_indices, sel.scores, strict=True):
            x1, y1, x2, y2 = (float(v) for v in box)
            preds.append(
                LvisPrediction(
                    image_id=img_info.id,
                    category_id=cat_ids[int(cls_idx)],
                    bbox_xyxy=(x1, y1, x2, y2),
                    score=float(score),
                )
            )
        if done % 10 == 0 or done == len(images):
            print(f"[{vocab}] {done}/{len(images)} images", flush=True)

    eval_res = compute_lvis_ap(
        categories=list(cats.values()),
        images=images,
        annotations=annotations,
        predictions=preds,
        max_dets_per_img=max_dets,
    )
    adapter.unload()
    governor.evict_tier("hot")

    return {
        "model_id": adapter.model_id,
        "precision": "bf16",
        "vocabulary": vocab,
        "num_categories": len(all_prompts),
        "mean_prompted_categories_per_image": round(float(np.mean(prompted_per_image)), 2),
        "prompt_chunk_size": chunk_size,
        "score_threshold": score_threshold,
        "per_class_nms_iou": nms_iou,
        "max_dets_per_image": max_dets,
        "num_images": len(images),
        "mean_detections_per_image": round(float(np.mean(dets_per_image)), 2),
        "ap": round(eval_res.ap, 4),
        "ap_rare": round(eval_res.ap_rare, 4) if eval_res.ap_rare is not None else None,
        "ap_common": round(eval_res.ap_common, 4) if eval_res.ap_common is not None else None,
        "ap_frequent": round(eval_res.ap_frequent, 4) if eval_res.ap_frequent is not None else None,
        "num_evaluated_categories": eval_res.num_evaluated_categories,
        "load_and_text_encode_ms": round(load_and_text_encode_ms, 2),
        "mean_inference_ms": round(float(np.mean(infer_ms)), 2),
        "mean_postprocess_ms": round(float(np.mean(post_ms)), 2),
        "peak_torch_vram_mb": round(peak_torch_mb, 1),
        "peak_nvml_vram_mb": int(peak_nvml_mb),
    }


def _git_revision() -> dict[str, Any]:
    def _git(*argv: str) -> str:
        return subprocess.run(
            ["git", *argv], check=True, capture_output=True, text=True
        ).stdout.strip()

    return {
        "sha": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
    }


def _select_retrieval_crops(
    cats: dict[int, LvisCategory],
    image_paths: dict[int, Path],
    annotations: list[LvisAnnotation],
    max_crops: int = 250,
) -> tuple[list[np.ndarray], list[str], list[int]]:
    """First `max_crops` eligible GT-box crops with their labels and source image ids."""
    crops: list[np.ndarray] = []
    crop_labels: list[str] = []
    crop_image_ids: list[int] = []
    img_cache: dict[int, np.ndarray] = {}

    for ann in annotations:
        if len(crops) >= max_crops:
            break
        if ann.ignore or ann.is_crowd or ann.category_id not in cats:
            continue
        x, y, w, h = ann.bbox_xywh
        if w < 24.0 or h < 24.0:
            continue
        if ann.image_id not in img_cache:
            loaded = cv2.imread(str(image_paths[ann.image_id]))
            if loaded is None:
                continue
            img_cache[ann.image_id] = loaded
        img = img_cache[ann.image_id]
        ih, iw = img.shape[:2]
        x1 = max(0, min(iw, int(round(x))))
        y1 = max(0, min(ih, int(round(y))))
        x2 = max(0, min(iw, int(round(x + w))))
        y2 = max(0, min(ih, int(round(y + h))))
        if (x2 - x1) < 16 or (y2 - y1) < 16:
            continue
        crops.append(img[y1:y2, x1:x2])
        crop_labels.append(cats[ann.category_id].name.replace("_", " ").strip())
        crop_image_ids.append(ann.image_id)

    return crops, crop_labels, crop_image_ids


def _bench_siglip2_retrieval(
    *,
    cats: dict[int, LvisCategory],
    image_paths: dict[int, Path],
    annotations: list[LvisAnnotation],
    governor: VramBudgetGovernor,
    probe: NvmlGpuProbe,
    max_crops: int = 250,
) -> dict[str, Any]:
    crops, crop_labels, _ = _select_retrieval_crops(cats, image_paths, annotations, max_crops)

    encoder = Siglip2Encoder(governor=governor, batch_size=32)
    # Warm up model load + CUDA kernels before timing crop/text encoding.
    encoder.encode_text(["warmup"])

    t_enc0 = time.perf_counter()
    crop_embs = encoder.encode_crops(crops)
    encode_crops_ms = (time.perf_counter() - t_enc0) * 1000.0

    unique_labels = sorted(set(crop_labels))
    t_txt0 = time.perf_counter()
    text_embs = encoder.encode_text(unique_labels)
    encode_text_ms = (time.perf_counter() - t_txt0) * 1000.0

    peak_nvml_mb = probe.used_vram_mb()
    peak_torch_mb = encoder.last_peak_vram_mb or 0.0

    py_gal = VectorGallery(dim=encoder.dim, max_entries=len(crops) + 10, backend="python")
    rs_gal = VectorGallery(dim=encoder.dim, max_entries=len(crops) + 10, backend="rust")
    for idx, (lbl, emb) in enumerate(zip(crop_labels, crop_embs, strict=True)):
        uid = f"crop:{idx}"
        py_gal.upsert(uid, str(idx), "lvis", lbl, idx, idx, emb, part_vis=(1.0, 1.0))
        rs_gal.upsert(uid, str(idx), "lvis", lbl, idx, idx, emb, part_vis=(1.0, 1.0))

    t_py = time.perf_counter()
    py_hits = [
        py_gal.search(q_emb, top_k=5, min_sim=-1.0, part_vis_q=(1.0, 1.0)) for q_emb in text_embs
    ]
    py_ms = (time.perf_counter() - t_py) * 1000.0

    t_rs = time.perf_counter()
    rs_hits = [
        rs_gal.search(q_emb, top_k=5, min_sim=-1.0, part_vis_q=(1.0, 1.0)) for q_emb in text_embs
    ]
    rs_ms = (time.perf_counter() - t_rs) * 1000.0

    max_abs_diff = 0.0
    ranked_labels: list[list[str]] = []
    for ph_list, rh_list in zip(py_hits, rs_hits, strict=True):
        for ph, rh in zip(ph_list, rh_list, strict=True):
            max_abs_diff = max(max_abs_diff, abs(ph.sim - rh.sim))
        ranked_labels.append([h.class_label for h in rh_list])

    recalls = compute_recall_at_k(ranked_labels, unique_labels, ks=(1, 5))

    encoder.unload()
    governor.evict_tier("hot")

    return {
        "model_id": encoder.model_id,
        "dim": encoder.dim,
        "logit_scale": round(encoder.logit_scale, 4),
        "logit_bias": round(encoder.logit_bias, 4),
        "num_crops_indexed": len(crops),
        "num_queries": len(unique_labels),
        "recall_at_1": round(recalls[1], 4),
        "recall_at_5": round(recalls[5], 4),
        "encode_crops_total_ms": round(encode_crops_ms, 2),
        "encode_ms_per_crop": round(encode_crops_ms / max(1, len(crops)), 3),
        "encode_text_total_ms": round(encode_text_ms, 2),
        "python_gallery_total_ms": round(py_ms, 3),
        "rust_gallery_total_ms": round(rs_ms, 3),
        "rust_per_query_ms": round(rs_ms / max(1, len(unique_labels)), 4),
        "speedup_x": round(py_ms / max(rs_ms, 1e-6), 2),
        "max_abs_diff": max_abs_diff,
        "peak_torch_vram_mb": round(peak_torch_mb, 1),
        "peak_nvml_vram_mb": int(peak_nvml_mb),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M2 RTX 5060 benchmarks.")
    parser.add_argument("--coco-val-dir", type=Path, default=DEFAULT_COCO_VAL_DIR)
    parser.add_argument("--lvis-dir", type=Path, default=Path("data/raw/lvis"))
    parser.add_argument("--num-images", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vocab", choices=("oracle", "full", "oracle-matched"), default="oracle")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--score-threshold", type=float, default=0.001, help="full mode only")
    parser.add_argument("--nms-iou", type=float, default=0.5, help="full mode only")
    parser.add_argument("--max-dets", type=int, default=300, help="full mode only")
    parser.add_argument("--chunk-size", type=int, default=64, help="full mode only")
    args = parser.parse_args()

    out_path: Path = args.out if args.out is not None else DEFAULT_OUT_PATHS[args.vocab]
    if out_path.exists():
        parser.error(f"{out_path} already exists and will not be overwritten; pass a new --out")

    lvis_json = _ensure_lvis_val_json(args.lvis_dir)
    cats, images, image_paths, annotations = _load_stratified_lvis_minival(
        lvis_json,
        args.coco_val_dir,
        num_images=args.num_images,
        seed=args.seed,
    )

    probe = NvmlGpuProbe(device_index=0)
    governor = VramBudgetGovernor(VramBudgetConfig(), probe=probe)

    if args.vocab != "oracle":
        full_report = {
            "git": _git_revision(),
            "hardware": {
                "gpu_total_vram_mb": probe.total_vram_mb(),
                "hard_ceiling_mb": governor.config.hard_ceiling_mb,
            },
            "dataset": {
                "name": "LVIS v1.0 val (COCO val2017 minival stratified subset)",
                "seed": args.seed,
                "num_images": len(images),
                "num_annotations": len(annotations),
                "note": (
                    "Stratified subset (rare/common/frequent image quotas), scored with the "
                    "repo's NumPy federated AP. Not the official LVIS val/minival number."
                ),
            },
            "owlv2_base": _bench_owlv2_full_vocab(
                cats=cats,
                images=images,
                image_paths=image_paths,
                annotations=annotations,
                governor=governor,
                probe=probe,
                score_threshold=args.score_threshold,
                nms_iou=args.nms_iou,
                max_dets=args.max_dets,
                chunk_size=args.chunk_size,
                vocab=args.vocab,
                seed=args.seed,
            ),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(full_report, indent=2))
        return

    dino_res = _bench_grounder(
        "Grounding-DINO-Tiny",
        GroundingDinoAdapter(governor=governor),
        cats=cats,
        images=images,
        image_paths=image_paths,
        annotations=annotations,
        governor=governor,
        probe=probe,
        score_threshold=0.15,
        seed=args.seed,
    )
    owl_res = _bench_grounder(
        "OWLv2-Base-Patch16-Ensemble",
        Owlv2Adapter(governor=governor),
        cats=cats,
        images=images,
        image_paths=image_paths,
        annotations=annotations,
        governor=governor,
        probe=probe,
        score_threshold=0.10,
        seed=args.seed,
    )
    siglip_res = _bench_siglip2_retrieval(
        cats=cats,
        image_paths=image_paths,
        annotations=annotations,
        governor=governor,
        probe=probe,
    )

    report = {
        "hardware": {
            "gpu_total_vram_mb": probe.total_vram_mb(),
            "hard_ceiling_mb": governor.config.hard_ceiling_mb,
        },
        "dataset": {
            "name": "LVIS v1.0 val (COCO val2017 minival stratified subset)",
            "seed": args.seed,
            "num_images": len(images),
            "num_annotations": len(annotations),
        },
        "grounding_dino_tiny": dino_res,
        "owlv2_base": owl_res,
        "siglip2_retrieval": siglip_res,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
