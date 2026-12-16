"""Metrics for text -> moment retrieval against per-object ground-truth boxes."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ov_analytics.eval_metrics.bootstrap import cluster_bootstrap_ci

Box = tuple[float, float, float, float]


def _voc_color_to_index() -> dict[int, int]:
    """Packed `b | g << 8 | r << 16` colour -> index of the PASCAL VOC palette DAVIS uses."""
    table: dict[int, int] = {}
    for index in range(256):
        r = g = b = 0
        c = index
        for bit in range(8):
            r |= (c & 1) << (7 - bit)
            g |= ((c >> 1) & 1) << (7 - bit)
            b |= ((c >> 2) & 1) << (7 - bit)
            c >>= 3
        table[b | (g << 8) | (r << 16)] = index
    return table


_COLOR_TO_INDEX = _voc_color_to_index()


def gt_boxes_by_object_id(mask_bgr: np.ndarray) -> dict[int, Box]:
    """Tight xyxy box per object id of a DAVIS palette annotation decoded to BGR.

    Object ids are the palette indices, so they are stable across the frames of a sequence.
    Background (index 0) is skipped.
    """
    packed = (
        mask_bgr[..., 0].astype(np.uint32)
        | (mask_bgr[..., 1].astype(np.uint32) << 8)
        | (mask_bgr[..., 2].astype(np.uint32) << 16)
    )
    boxes: dict[int, Box] = {}
    for value in np.unique(packed):
        index = _COLOR_TO_INDEX.get(int(value))
        if index is None:
            raise ValueError(f"colour 0x{int(value):06x} is not in the DAVIS annotation palette")
        if index == 0:
            continue
        ys, xs = np.nonzero(packed == value)
        boxes[index] = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
    return boxes


def box_iou(a: Box, b: Box) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0.0 else 0.0


@dataclass(frozen=True, slots=True)
class RetrievedMoment:
    """One ranked result: the best observation of one indexed track."""

    sequence: str
    frame_idx: int
    box: Box


def first_hit_ranks(
    ranked: Sequence[RetrievedMoment],
    targets: Mapping[str, frozenset[int]],
    gt_for_frame: Callable[[str, int], Mapping[int, Box]],
    *,
    iou_threshold: float,
) -> tuple[int | None, int | None]:
    """Return 1-based `(moment_rank, video_rank)` of the first hit, or None where there is none.

    A moment hit needs a target sequence and IoU >= `iou_threshold` between the returned box and
    the ground-truth box of a target object in that frame. The video rank is the position of the
    first target sequence once the ranked tracks are collapsed to distinct sequences.
    """
    moment_rank: int | None = None
    video_rank: int | None = None
    seen_sequences: list[str] = []
    for rank, item in enumerate(ranked, start=1):
        if item.sequence not in seen_sequences:
            seen_sequences.append(item.sequence)
            if video_rank is None and item.sequence in targets:
                video_rank = len(seen_sequences)
        if moment_rank is None and item.sequence in targets:
            gt = gt_for_frame(item.sequence, item.frame_idx)
            if any(
                box_iou(item.box, gt[obj]) >= iou_threshold
                for obj in targets[item.sequence]
                if obj in gt
            ):
                moment_rank = rank
    return moment_rank, video_rank


RankPair = tuple[int | None, int | None]


def _recall_at(k: int, which: int) -> Callable[[Sequence[RankPair]], float]:
    def stat(sample: Sequence[RankPair]) -> float:
        hits = sum(1 for pair in sample if pair[which] is not None and int(pair[which] or 0) <= k)
        return hits / len(sample) if sample else 0.0

    return stat


def _moment_mrr(sample: Sequence[RankPair]) -> float:
    if not sample:
        return 0.0
    return sum(1.0 / m for m, _v in sample if m is not None) / len(sample)


POSITIVE_METRICS: dict[str, Callable[[Sequence[RankPair]], float]] = {
    "video_r_at_1": _recall_at(1, 1),
    "video_r_at_5": _recall_at(5, 1),
    "moment_r_at_1": _recall_at(1, 0),
    "moment_r_at_5": _recall_at(5, 0),
    "moment_mrr": _moment_mrr,
}


def summarize_positive_queries(
    units: Sequence[tuple[str, RankPair]], *, n_boot: int = 10_000, seed: int = 0
) -> dict[str, Any]:
    """Point estimate and cluster-bootstrap 95% CI for every metric in `POSITIVE_METRICS`."""
    pairs = [pair for _cluster, pair in units]
    out: dict[str, Any] = {
        "queries": len(units),
        "clusters": len({cluster for cluster, _pair in units}),
    }
    for name, stat in POSITIVE_METRICS.items():
        ci = cluster_bootstrap_ci(units, stat, n_boot=n_boot, seed=seed)
        out[name] = {
            "value": round(stat(pairs), 4),
            "ci95": None if ci is None else [round(ci[0], 4), round(ci[1], 4)],
        }
    return out


def threshold_for_false_accept_rate(absent_scores: Sequence[float], max_far: float) -> float:
    """Lowest acceptance threshold whose false-accept rate on `absent_scores` is <= `max_far`.

    A query is accepted when its top score is >= the threshold.
    """
    if not absent_scores:
        raise ValueError("need at least one absent-query score")
    if not 0.0 <= max_far < 1.0:
        raise ValueError(f"max_far must be in [0, 1), got {max_far!r}")
    ordered = sorted(absent_scores, reverse=True)
    allowed = int(max_far * len(ordered) + 1e-9)
    # Just above the highest score that must be rejected.
    return float(np.nextafter(ordered[allowed], np.inf))


def accept_rate(top_scores: Sequence[float | None], threshold: float) -> float:
    """Fraction of queries whose top score reaches `threshold` (None = empty result, rejected)."""
    if not top_scores:
        return 0.0
    return sum(1 for s in top_scores if s is not None and s >= threshold) / len(top_scores)


def auroc(positive_scores: Sequence[float], negative_scores: Sequence[float]) -> float | None:
    """Probability that a random positive outranks a random negative (ties count one half)."""
    if not positive_scores or not negative_scores:
        return None
    pos = np.asarray(positive_scores, dtype=np.float64)[:, None]
    neg = np.asarray(negative_scores, dtype=np.float64)[None, :]
    return float(np.mean((pos > neg) + 0.5 * (pos == neg)))
