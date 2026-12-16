"""Class-agnostic tracking metrics: recall, precision, false positives and identity switches."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from ov_analytics.eval_metrics.bootstrap import cluster_bootstrap_ci
from ov_analytics.eval_metrics.moment_retrieval import Box, box_iou


@dataclass(frozen=True, slots=True)
class TrackingCounts:
    frames: int
    gt: int
    tp: int
    fp: int
    id_switches: int


def score_tracking_sequence(
    frames: Sequence[tuple[Mapping[int, Box], Sequence[tuple[int, Box]]]],
    *,
    iou_threshold: float,
) -> TrackingCounts:
    """Count matches over one sequence of `(gt boxes by object id, emitted (track_id, box))`.

    Matching follows CLEAR MOT: a ground-truth object keeps the track it was last matched to while
    their IoU stays above the threshold, the rest is assigned one-to-one by maximum total IoU. An
    identity switch is a match to a different track id than that object's previous match, also
    across frames where the object was missed.
    """
    last_track: dict[int, int] = {}
    n_gt = tp = fp = switches = 0
    for gt, predictions in frames:
        n_gt += len(gt)
        free_gt = set(gt)
        free_pred = set(range(len(predictions)))
        matches: list[tuple[int, int]] = []
        for obj in sorted(free_gt):
            prev = last_track.get(obj)
            if prev is None:
                continue
            for p in sorted(free_pred):
                track_id, box = predictions[p]
                if track_id == prev and box_iou(gt[obj], box) >= iou_threshold:
                    matches.append((obj, p))
                    free_gt.discard(obj)
                    free_pred.discard(p)
                    break
        rest_gt, rest_pred = sorted(free_gt), sorted(free_pred)
        if rest_gt and rest_pred:
            iou = np.array(
                [[box_iou(gt[o], predictions[p][1]) for p in rest_pred] for o in rest_gt]
            )
            # Pairs under the threshold get a cost no valid assignment can compete with.
            cost = np.where(iou >= iou_threshold, -iou, 1e6)
            for r, c in zip(*linear_sum_assignment(cost), strict=True):
                if iou[r, c] >= iou_threshold:
                    matches.append((rest_gt[r], rest_pred[c]))
        for obj, p in matches:
            track_id = predictions[p][0]
            if obj in last_track and last_track[obj] != track_id:
                switches += 1
            last_track[obj] = track_id
        tp += len(matches)
        fp += len(predictions) - len(matches)
    return TrackingCounts(frames=len(frames), gt=n_gt, tp=tp, fp=fp, id_switches=switches)


def _recall(sample: Sequence[TrackingCounts]) -> float:
    gt = sum(c.gt for c in sample)
    return sum(c.tp for c in sample) / gt if gt else 0.0


def _precision(sample: Sequence[TrackingCounts]) -> float:
    emitted = sum(c.tp + c.fp for c in sample)
    return sum(c.tp for c in sample) / emitted if emitted else 0.0


def _f1(sample: Sequence[TrackingCounts]) -> float:
    tp = sum(c.tp for c in sample)
    denom = sum(c.gt + c.tp + c.fp for c in sample)
    return 2.0 * tp / denom if denom else 0.0


def _fp_per_frame(sample: Sequence[TrackingCounts]) -> float:
    frames = sum(c.frames for c in sample)
    return sum(c.fp for c in sample) / frames if frames else 0.0


def _id_switches_per_1k_gt(sample: Sequence[TrackingCounts]) -> float:
    gt = sum(c.gt for c in sample)
    return 1000.0 * sum(c.id_switches for c in sample) / gt if gt else 0.0


def _mota(sample: Sequence[TrackingCounts]) -> float:
    gt = sum(c.gt for c in sample)
    if not gt:
        return 0.0
    errors = sum(c.gt - c.tp + c.fp + c.id_switches for c in sample)
    return 1.0 - errors / gt


TRACKING_METRICS: dict[str, Callable[[Sequence[TrackingCounts]], float]] = {
    "recall": _recall,
    "precision": _precision,
    "f1": _f1,
    "fp_per_frame": _fp_per_frame,
    "id_switches_per_1k_gt": _id_switches_per_1k_gt,
    "mota": _mota,
}


def summarize_tracking(
    per_sequence: Mapping[str, TrackingCounts], *, n_boot: int = 10_000, seed: int = 0
) -> dict[str, Any]:
    """Pooled metrics with a 95% bootstrap CI over sequences, plus the raw counts."""
    units = sorted(per_sequence.items())
    counts = [c for _seq, c in units]
    out: dict[str, Any] = {
        "sequences": len(units),
        "frames": sum(c.frames for c in counts),
        "gt_boxes": sum(c.gt for c in counts),
        "true_positives": sum(c.tp for c in counts),
        "false_positives": sum(c.fp for c in counts),
        "id_switches": sum(c.id_switches for c in counts),
    }
    for name, stat in TRACKING_METRICS.items():
        ci = cluster_bootstrap_ci(units, stat, n_boot=n_boot, seed=seed)
        out[name] = {
            "value": round(stat(counts), 4),
            "ci95": None if ci is None else [round(ci[0], 4), round(ci[1], 4)],
        }
    out["per_sequence"] = {seq: asdict(c) for seq, c in units}
    return out
