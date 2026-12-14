"""Pure-NumPy LVIS v1.0 Federated AP evaluator (AP, APr, APc, APf)."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

LvisFrequency = Literal["r", "c", "f"]


@dataclass(frozen=True, slots=True)
class LvisCategory:
    """LVIS category metadata."""

    id: int
    name: str
    frequency: LvisFrequency
    image_count: int = 0


@dataclass(frozen=True, slots=True)
class LvisImageInfo:
    """Federated image-level annotation coverage for LVIS v1.0."""

    id: int
    pos_category_ids: frozenset[int] = frozenset()
    neg_category_ids: frozenset[int] = frozenset()
    not_exhaustive_category_ids: frozenset[int] = frozenset()


@dataclass(frozen=True, slots=True)
class LvisAnnotation:
    """Ground-truth LVIS bounding-box annotation in [x, y, w, h] format."""

    image_id: int
    category_id: int
    bbox_xywh: tuple[float, float, float, float]
    is_crowd: bool = False
    ignore: bool = False


@dataclass(frozen=True, slots=True)
class LvisPrediction:
    """Predicted detection in [x1, y1, x2, y2] pixel coordinates."""

    image_id: int
    category_id: int
    bbox_xyxy: tuple[float, float, float, float]
    score: float


@dataclass(frozen=True, slots=True)
class LvisEvalResult:
    """Aggregated LVIS federated AP metrics."""

    ap: float
    ap_rare: float | None
    ap_common: float | None
    ap_frequent: float | None
    num_evaluated_categories: int
    per_category_ap: dict[int, float]


def _box_iou_matrix(preds: np.ndarray, gts: np.ndarray) -> np.ndarray:
    """Compute (N, M) pairwise IoU matrix between xyxy boxes."""
    if preds.shape[0] == 0 or gts.shape[0] == 0:
        return np.zeros((preds.shape[0], gts.shape[0]), dtype=np.float64)

    ix1 = np.maximum(preds[:, None, 0], gts[None, :, 0])
    iy1 = np.maximum(preds[:, None, 1], gts[None, :, 1])
    ix2 = np.minimum(preds[:, None, 2], gts[None, :, 2])
    iy2 = np.minimum(preds[:, None, 3], gts[None, :, 3])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_p = np.maximum(0.0, preds[:, 2] - preds[:, 0]) * np.maximum(0.0, preds[:, 3] - preds[:, 1])
    area_g = np.maximum(0.0, gts[:, 2] - gts[:, 0]) * np.maximum(0.0, gts[:, 3] - gts[:, 1])
    union = area_p[:, None] + area_g[None, :] - inter
    out = np.zeros_like(inter, dtype=np.float64)
    np.divide(inter, union, out=out, where=union > 1e-12)
    return out


def _compute_101_point_ap(tp: np.ndarray, fp: np.ndarray, npig: int) -> float:
    if npig <= 0:
        return 0.0
    tp_cum = np.cumsum(tp, dtype=np.float64)
    fp_cum = np.cumsum(fp, dtype=np.float64)
    recalls = tp_cum / float(npig)
    denom = tp_cum + fp_cum
    precisions = np.zeros_like(tp_cum, dtype=np.float64)
    np.divide(tp_cum, denom, out=precisions, where=denom > 1e-12)

    # Monotonically decreasing precision envelope from right to left.
    for idx in range(precisions.size - 2, -1, -1):
        if precisions[idx + 1] > precisions[idx]:
            precisions[idx] = precisions[idx + 1]

    rec_thresholds = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    inds = np.searchsorted(recalls, rec_thresholds, side="left")
    q = np.zeros(101, dtype=np.float64)
    valid = inds < precisions.size
    q[valid] = precisions[inds[valid]]
    return float(np.mean(q))


def compute_lvis_ap(
    *,
    categories: Sequence[LvisCategory],
    images: Sequence[LvisImageInfo],
    annotations: Sequence[LvisAnnotation],
    predictions: Sequence[LvisPrediction],
    max_dets_per_img: int = 300,
    iou_thresholds: Sequence[float] | None = None,
) -> LvisEvalResult:
    """Evaluate predictions using LVIS v1.0 federated AP rules across IoU 0.50:0.95."""
    if max_dets_per_img < 1:
        raise ValueError(f"max_dets_per_img must be >= 1, got {max_dets_per_img}")
    ious_th = (
        tuple(float(t) for t in iou_thresholds)
        if iou_thresholds is not None
        else tuple(0.50 + 0.05 * i for i in range(10))
    )

    img_map: dict[int, LvisImageInfo] = {img.id: img for img in images}

    # Group valid GTs by (category_id, image_id), separating non-ignored vs ignored.
    gt_by_cat_img: dict[tuple[int, int], list[tuple[tuple[float, float, float, float], bool]]] = (
        defaultdict(list)
    )
    gt_pos_imgs_by_cat: dict[int, set[int]] = defaultdict(set)
    npig_by_cat: dict[int, int] = defaultdict(int)

    for ann in annotations:
        if ann.image_id not in img_map:
            continue
        x, y, w, h = ann.bbox_xywh
        if (
            not (math.isfinite(x) and math.isfinite(y) and math.isfinite(w) and math.isfinite(h))
            or w <= 0.0
            or h <= 0.0
        ):
            continue
        is_ign = bool(ann.ignore or ann.is_crowd)
        gt_by_cat_img[(ann.category_id, ann.image_id)].append(((x, y, x + w, y + h), is_ign))
        gt_pos_imgs_by_cat[ann.category_id].add(ann.image_id)
        if not is_ign:
            npig_by_cat[ann.category_id] += 1

    # Cap max_dets_per_img across all categories per image.
    preds_by_img: dict[int, list[LvisPrediction]] = defaultdict(list)
    for pred in predictions:
        if pred.image_id not in img_map:
            continue
        px1, py1, px2, py2 = pred.bbox_xyxy
        if not (
            math.isfinite(pred.score)
            and math.isfinite(px1)
            and math.isfinite(py1)
            and math.isfinite(px2)
            and math.isfinite(py2)
        ):
            continue
        preds_by_img[pred.image_id].append(pred)

    preds_by_cat_img: dict[tuple[int, int], list[LvisPrediction]] = defaultdict(list)
    for img_id, img_preds in preds_by_img.items():
        img_preds.sort(key=lambda p: p.score, reverse=True)
        for pred in img_preds[:max_dets_per_img]:
            preds_by_cat_img[(pred.category_id, img_id)].append(pred)

    per_category_ap: dict[int, float] = {}
    freq_buckets: dict[LvisFrequency, list[float]] = {"r": [], "c": [], "f": []}

    for cat in categories:
        npig = npig_by_cat.get(cat.id, 0)
        if npig <= 0:
            continue

        # Federated image set for category c: positive images or verified negatives.
        eval_img_ids: set[int] = set(gt_pos_imgs_by_cat.get(cat.id, set()))
        for img_id, img_info in img_map.items():
            if cat.id in img_info.pos_category_ids or cat.id in img_info.neg_category_ids:
                eval_img_ids.add(img_id)

        # Gather all predictions in evaluated images sorted by score descending.
        cat_preds: list[LvisPrediction] = []
        for img_id in eval_img_ids:
            cat_preds.extend(preds_by_cat_img.get((cat.id, img_id), ()))
        cat_preds.sort(key=lambda p: p.score, reverse=True)

        if not cat_preds:
            per_category_ap[cat.id] = 0.0
            freq_buckets[cat.frequency].append(0.0)
            continue

        # Precompute sorted GTs (non-ignored first, ignored after) and IoU per image.
        img_gt_boxes: dict[int, np.ndarray] = {}
        img_gt_ignore: dict[int, np.ndarray] = {}
        img_pred_ious: dict[int, np.ndarray] = {}
        img_pred_indices: dict[int, list[int]] = defaultdict(list)

        for global_idx, pred in enumerate(cat_preds):
            img_pred_indices[pred.image_id].append(global_idx)

        for img_id, global_idxs in img_pred_indices.items():
            gt_list = gt_by_cat_img.get((cat.id, img_id), [])
            if not gt_list:
                continue
            gt_list_sorted = sorted(gt_list, key=lambda item: item[1])
            gt_arr = np.asarray([item[0] for item in gt_list_sorted], dtype=np.float64)
            ign_arr = np.asarray([item[1] for item in gt_list_sorted], dtype=bool)
            pred_arr = np.asarray(
                [cat_preds[idx].bbox_xyxy for idx in global_idxs],
                dtype=np.float64,
            )
            img_gt_boxes[img_id] = gt_arr
            img_gt_ignore[img_id] = ign_arr
            img_pred_ious[img_id] = _box_iou_matrix(pred_arr, gt_arr)

        ap_per_th: list[float] = []
        for iou_th in ious_th:
            tp = np.zeros(len(cat_preds), dtype=np.float64)
            fp = np.zeros(len(cat_preds), dtype=np.float64)
            gt_matched: dict[int, np.ndarray] = {
                img_id: np.zeros(boxes.shape[0], dtype=bool)
                for img_id, boxes in img_gt_boxes.items()
            }
            local_cursor: dict[int, int] = defaultdict(int)

            for global_idx, pred in enumerate(cat_preds):
                img_id = pred.image_id
                local_idx = local_cursor[img_id]
                local_cursor[img_id] = local_idx + 1

                img_info = img_map[img_id]
                is_not_exhaustive = cat.id in img_info.not_exhaustive_category_ids

                ious_row = img_pred_ious.get(img_id)
                if ious_row is None:
                    if not is_not_exhaustive:
                        fp[global_idx] = 1.0
                    continue

                gt_ign = img_gt_ignore[img_id]
                matched = gt_matched[img_id]
                row = ious_row[local_idx]

                best_iou = iou_th - 1e-12
                best_gt = -1
                for g_idx in range(row.shape[0]):
                    if matched[g_idx] and not gt_ign[g_idx]:
                        continue
                    # Prefer non-ignored GTs over ignored ones once matched.
                    if best_gt >= 0 and not gt_ign[best_gt] and gt_ign[g_idx]:
                        continue
                    if row[g_idx] >= best_iou:
                        best_iou = float(row[g_idx])
                        best_gt = g_idx

                if best_gt >= 0:
                    if not gt_ign[best_gt]:
                        matched[best_gt] = True
                        tp[global_idx] = 1.0
                    # Matched an ignored GT -> neither TP nor FP.
                else:
                    # Unmatched prediction: ignore if image is not exhaustively annotated for cat.
                    if not is_not_exhaustive:
                        fp[global_idx] = 1.0

            ap_per_th.append(_compute_101_point_ap(tp, fp, npig))

        cat_ap = float(np.mean(ap_per_th))
        per_category_ap[cat.id] = cat_ap
        freq_buckets[cat.frequency].append(cat_ap)

    if not per_category_ap:
        return LvisEvalResult(
            ap=0.0,
            ap_rare=None,
            ap_common=None,
            ap_frequent=None,
            num_evaluated_categories=0,
            per_category_ap={},
        )

    return LvisEvalResult(
        ap=float(np.mean(list(per_category_ap.values()))),
        ap_rare=float(np.mean(freq_buckets["r"])) if freq_buckets["r"] else None,
        ap_common=float(np.mean(freq_buckets["c"])) if freq_buckets["c"] else None,
        ap_frequent=float(np.mean(freq_buckets["f"])) if freq_buckets["f"] else None,
        num_evaluated_categories=len(per_category_ap),
        per_category_ap=per_category_ap,
    )
