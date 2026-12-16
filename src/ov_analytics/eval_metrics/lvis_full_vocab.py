"""Post-processing for full-vocabulary LVIS evaluation: per-class NMS and a per-image cap."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class TopKDetections:
    """Detections for one image, sorted by descending score."""

    boxes_xyxy: np.ndarray
    class_indices: np.ndarray
    scores: np.ndarray


def _nms_keep(boxes: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy NMS over `boxes` already sorted by descending score."""
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    order = np.arange(boxes.shape[0])
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        lt = np.maximum(boxes[i, :2], boxes[rest, :2])
        rb = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        wh = np.maximum(0.0, rb - lt)
        inter = wh[:, 0] * wh[:, 1]
        union = areas[i] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0.0)
        order = rest[iou < iou_threshold]
    return keep


def select_topk_detections(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    *,
    score_threshold: float,
    nms_iou: float,
    max_dets: int,
    pre_nms_topk: int = 20_000,
) -> TopKDetections:
    """Turn dense `(P, 4)` boxes and `(P, C)` class scores into at most `max_dets` detections.

    Every (box, class) pair above `score_threshold` is a candidate (a box may fire for several
    classes), limited to the `pre_nms_topk` best pairs. NMS runs within each class only, and the
    per-image cap is applied last, across all classes.
    """
    if boxes_xyxy.ndim != 2 or boxes_xyxy.shape[1] != 4:
        raise ValueError(f"boxes_xyxy must have shape (P, 4), got {boxes_xyxy.shape}")
    if scores.ndim != 2 or scores.shape[0] != boxes_xyxy.shape[0]:
        raise ValueError(
            f"scores must have shape (P, C) with P={boxes_xyxy.shape[0]}, got {scores.shape}"
        )

    box_idx, cls_idx = np.nonzero(scores >= score_threshold)
    cand_scores = scores[box_idx, cls_idx]
    order = np.argsort(-cand_scores, kind="stable")[:pre_nms_topk]
    box_idx, cls_idx, cand_scores = box_idx[order], cls_idx[order], cand_scores[order]

    keep: list[int] = []
    for cls in np.unique(cls_idx):
        members = np.flatnonzero(cls_idx == cls)
        kept = _nms_keep(boxes_xyxy[box_idx[members]], nms_iou)
        keep.extend(members[kept].tolist())
    # Candidate positions are already in descending-score order.
    final = np.sort(np.asarray(keep, dtype=np.int64))[:max_dets]
    return TopKDetections(
        boxes_xyxy=boxes_xyxy[box_idx[final]].reshape(-1, 4),
        class_indices=cls_idx[final],
        scores=cand_scores[final],
    )
