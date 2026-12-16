"""Quality axis for paced video-stream benchmarks: detection freshness, age and box recall."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

Box = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class FrameRecord:
    """What the pipeline emitted for one processed frame."""

    frame_idx: int
    done_sec: float
    """Seconds since the stream started when processing of this frame finished."""
    detection_frame_idx: int | None
    """Frame whose grounder detections were applied on this frame, or None."""
    boxes: tuple[Box, ...]


def gt_boxes_from_davis_mask(mask_bgr: np.ndarray) -> list[Box]:
    """One xyxy box per object in a DAVIS palette annotation decoded to BGR (black = background)."""
    packed = (
        mask_bgr[..., 0].astype(np.uint32)
        | (mask_bgr[..., 1].astype(np.uint32) << 8)
        | (mask_bgr[..., 2].astype(np.uint32) << 16)
    )
    boxes: list[Box] = []
    for value in np.unique(packed):
        if value == 0:
            continue
        ys, xs = np.nonzero(packed == value)
        boxes.append((float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)))
    return boxes


def _iou(a: Box, b: Box) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0.0 else 0.0


def _count_matches(gt: Sequence[Box], pred: Sequence[Box], iou_threshold: float) -> int:
    """Class-agnostic one-to-one matches, greedy in descending IoU."""
    pairs = sorted(
        ((_iou(g, p), gi, pi) for gi, g in enumerate(gt) for pi, p in enumerate(pred)),
        reverse=True,
    )
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    for iou, gi, pi in pairs:
        if iou < iou_threshold:
            break
        if gi in used_gt or pi in used_pred:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
    return len(used_gt)


def detection_ages_ms(records: Sequence[FrameRecord], fps: float) -> list[float]:
    """Age of the newest applied detections, per processed frame.

    Measured from the scheduled capture time of the frame the detections were computed on to
    the moment the processed frame's output was ready. Frames before the first update are skipped.
    """
    ages: list[float] = []
    source_idx: int | None = None
    for rec in records:
        if rec.detection_frame_idx is not None:
            source_idx = rec.detection_frame_idx
        if source_idx is not None:
            ages.append((rec.done_sec - source_idx / fps) * 1000.0)
    return ages


def _percentile(values: Sequence[float], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 2) if values else None


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def summarize_stream(
    records: Sequence[FrameRecord],
    *,
    gt_for_frame: Callable[[int], Sequence[Box]],
    fps: float,
    frames_offered: int,
    iou_threshold: float,
) -> dict[str, Any]:
    """Summarise one paced stream. `records` must be in processing order.

    `box_recall` scores each processed frame against its own ground truth. `box_recall_realtime`
    scores every offered frame, including dropped ones, against the newest output that was ready
    before the next frame was due.
    """
    fresh = sum(1 for r in records if r.detection_frame_idx is not None)
    duration = max([frames_offered / fps, *(r.done_sec for r in records)])
    before_first = 0
    for rec in records:
        if rec.detection_frame_idx is not None:
            break
        before_first += 1

    gt_total = matched = 0
    for rec in records:
        gt = gt_for_frame(rec.frame_idx)
        gt_total += len(gt)
        matched += _count_matches(gt, rec.boxes, iou_threshold)

    rt_total = rt_matched = 0
    for idx in range(frames_offered):
        deadline = (idx + 1) / fps
        visible: tuple[Box, ...] = ()
        for rec in records:
            if rec.frame_idx > idx or rec.done_sec > deadline:
                break
            visible = rec.boxes
        gt = gt_for_frame(idx)
        rt_total += len(gt)
        rt_matched += _count_matches(gt, visible, iou_threshold)

    ages = detection_ages_ms(records, fps)
    return {
        "frames_offered": int(frames_offered),
        "frames_processed": len(records),
        "frames_dropped": int(frames_offered) - len(records),
        "duration_sec": round(duration, 3),
        "fresh_detection_updates": fresh,
        "fresh_detection_hz": round(fresh / duration, 3),
        "frames_before_first_detection": before_first,
        "detection_age_ms_p50": _percentile(ages, 50),
        "detection_age_ms_p95": _percentile(ages, 95),
        "gt_objects": gt_total,
        "gt_objects_matched": matched,
        "box_recall": _ratio(matched, gt_total),
        "gt_objects_realtime": rt_total,
        "gt_objects_matched_realtime": rt_matched,
        "box_recall_realtime": _ratio(rt_matched, rt_total),
    }


def aggregate_summaries(
    summaries: Sequence[dict[str, Any]], ages_ms: Sequence[float]
) -> dict[str, Any]:
    """Pool per-stream summaries; percentiles are taken over `ages_ms` from all streams."""

    def _sum(key: str) -> int:
        return sum(int(s[key]) for s in summaries)

    return {
        "frames_offered": _sum("frames_offered"),
        "frames_processed": _sum("frames_processed"),
        "frames_dropped": _sum("frames_dropped"),
        "fresh_detection_updates": _sum("fresh_detection_updates"),
        "fresh_detection_hz_all_streams": round(
            sum(float(s["fresh_detection_hz"]) for s in summaries), 3
        ),
        "detection_age_ms_p50": _percentile(ages_ms, 50),
        "detection_age_ms_p95": _percentile(ages_ms, 95),
        "box_recall": _ratio(_sum("gt_objects_matched"), _sum("gt_objects")),
        "box_recall_realtime": _ratio(
            _sum("gt_objects_matched_realtime"), _sum("gt_objects_realtime")
        ),
    }
