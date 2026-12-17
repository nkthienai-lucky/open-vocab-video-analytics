"""Operating curves of a box detector from per-video score histograms, class-agnostic."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ov_analytics.eval_metrics.moment_retrieval import Box

SCORE_BINS = 1000


def score_bin(score: float) -> int:
    """Index of the 0.001-wide bin holding `score`; a threshold t keeps bins >= score_bin(t)."""
    return min(SCORE_BINS, max(0, int(score * SCORE_BINS + 1e-6)))


def _iou(a: Box, b: Box) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0.0 else 0.0


def match_frame(
    gt: Sequence[Box],
    detections: Sequence[tuple[float, Box]],
    *,
    iou_threshold: float = 0.5,
) -> list[tuple[float, bool]]:
    """Greedy one-to-one matching in descending score order. Returns `(score, is_true_positive)`.

    A detection's outcome depends only on detections scored above it, so the flags stay valid at
    every score threshold.
    """
    free = list(range(len(gt)))
    out: list[tuple[float, bool]] = []
    for score, box in sorted(detections, key=lambda item: -item[0]):
        best, best_iou = None, iou_threshold
        for idx in free:
            overlap = _iou(gt[idx], box)
            if overlap >= best_iou:
                best, best_iou = idx, overlap
        if best is not None:
            free.remove(best)
        out.append((score, best is not None))
    return out


@dataclass(frozen=True)
class VideoScores:
    frames: int
    gt: int
    tp: np.ndarray
    fp: np.ndarray
    absent: np.ndarray


def histogram(bins: Mapping[str, int]) -> np.ndarray:
    out = np.zeros(SCORE_BINS + 1, dtype=np.int64)
    for key, count in bins.items():
        out[int(key)] = int(count)
    return out


def to_sparse(counts: np.ndarray) -> dict[str, int]:
    return {str(int(i)): int(counts[i]) for i in np.flatnonzero(counts)}


def videos_from_json(per_video: Mapping[str, Mapping[str, Any]]) -> dict[str, VideoScores]:
    return {
        name: VideoScores(
            frames=int(row["frames"]),
            gt=int(row["gt"]),
            tp=histogram(row["tp"]),
            fp=histogram(row["fp"]),
            absent=histogram(row["absent"]),
        )
        for name, row in per_video.items()
    }


def _from_top(counts: np.ndarray) -> np.ndarray:
    """Number of boxes kept at each threshold bin, i.e. in that bin or above."""
    kept: np.ndarray = np.cumsum(counts[..., ::-1], axis=-1)[..., ::-1]
    return kept


def recall_at_precision(
    tp: np.ndarray, fp: np.ndarray, gt: float, min_precision: float
) -> tuple[float, int | None]:
    """Highest recall over thresholds with precision >= `min_precision`, and that threshold bin.

    Of several thresholds with that recall, the highest one is returned.
    """
    kept_tp, kept_fp = _from_top(tp), _from_top(fp)
    total = kept_tp + kept_fp
    ok = (total > 0) & (kept_tp >= min_precision * total)
    if gt <= 0 or not ok.any():
        return 0.0, None
    best = int(kept_tp[ok].max())
    threshold = int(np.flatnonzero(ok & (kept_tp == best))[-1])
    return float(best / gt), threshold


def pooled(videos: Mapping[str, VideoScores]) -> VideoScores:
    rows = list(videos.values())
    return VideoScores(
        frames=sum(v.frames for v in rows),
        gt=sum(v.gt for v in rows),
        tp=np.sum([v.tp for v in rows], axis=0),
        fp=np.sum([v.fp for v in rows], axis=0),
        absent=np.sum([v.absent for v in rows], axis=0),
    )


def operating_point(videos: Mapping[str, VideoScores], threshold_bin: int) -> dict[str, float]:
    all_videos = pooled(videos)
    tp = int(all_videos.tp[threshold_bin:].sum())
    fp = int(all_videos.fp[threshold_bin:].sum())
    return {
        "recall": tp / all_videos.gt if all_videos.gt else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "false_boxes_per_frame_absent_prompts": float(
            all_videos.absent[threshold_bin:].sum() / all_videos.frames
        ),
    }


def paired_recall_at_precision_delta(
    reference: Mapping[str, VideoScores],
    candidate: Mapping[str, VideoScores],
    min_precision: float,
    *,
    resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Candidate minus reference recall@precision, with a paired bootstrap over videos.

    Both thresholds are re-selected inside every resample.
    """
    names = sorted(reference)
    if names != sorted(candidate):
        raise ValueError("reference and candidate were scored on different videos")
    arms = []
    for videos in (reference, candidate):
        arms.append(
            (
                np.stack([videos[n].tp for n in names]),
                np.stack([videos[n].fp for n in names]),
                np.asarray([videos[n].gt for n in names], dtype=np.float64),
            )
        )

    def delta(weights: np.ndarray) -> float:
        ref, cand = (
            recall_at_precision(weights @ tp, weights @ fp, float(weights @ gt), min_precision)[0]
            for tp, fp, gt in arms
        )
        return cand - ref

    point = delta(np.ones(len(names), dtype=np.int64))
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples)
    for i in range(resamples):
        weights = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))
        draws[i] = delta(weights)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"delta": point, "ci95": [float(low), float(high)], "resamples": resamples, "seed": seed}


def paired_fixed_threshold_deltas(
    reference: Mapping[str, VideoScores],
    reference_bin: int,
    candidate: Mapping[str, VideoScores],
    candidate_bin: int,
    *,
    resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Candidate minus reference at thresholds fixed beforehand, paired bootstrap over videos."""
    names = sorted(reference)
    if names != sorted(candidate):
        raise ValueError("reference and candidate were scored on different videos")

    def counts(videos: Mapping[str, VideoScores], threshold_bin: int) -> np.ndarray:
        return np.asarray(
            [
                [
                    videos[n].tp[threshold_bin:].sum(),
                    videos[n].fp[threshold_bin:].sum(),
                    videos[n].absent[threshold_bin:].sum(),
                    videos[n].gt,
                    videos[n].frames,
                ]
                for n in names
            ],
            dtype=np.float64,
        )

    ref, cand = counts(reference, reference_bin), counts(candidate, candidate_bin)

    def metrics(totals: np.ndarray) -> np.ndarray:
        tp, fp, absent, gt, frames = np.moveaxis(totals, -1, 0)
        kept = tp + fp
        precision = np.divide(tp, kept, out=np.zeros_like(tp), where=kept > 0)
        return np.stack([tp / gt, precision, absent / frames], axis=-1)

    before, after = metrics(ref.sum(axis=0)), metrics(cand.sum(axis=0))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(names), size=(resamples, len(names)))
    deltas = metrics(cand[draws].sum(axis=1)) - metrics(ref[draws].sum(axis=1))
    low, high = np.percentile(deltas, [2.5, 97.5], axis=0)
    keys = ("recall", "precision", "false_boxes_per_frame_absent_prompts")
    return {
        key: {
            "reference": float(before[i]),
            "candidate": float(after[i]),
            "delta": float(after[i] - before[i]),
            "ci95": [float(low[i]), float(high[i])],
        }
        for i, key in enumerate(keys)
    }


def paired_rate_delta(
    reference: Mapping[str, tuple[int, int]],
    candidate: Mapping[str, tuple[int, int]],
    *,
    resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Candidate minus reference of a pooled per-frame rate, from `{video: (count, frames)}`."""
    names = sorted(reference)
    if names != sorted(candidate):
        raise ValueError("reference and candidate were scored on different videos")
    ref = np.asarray([reference[n] for n in names], dtype=np.float64)
    cand = np.asarray([candidate[n] for n in names], dtype=np.float64)

    def rate(totals: np.ndarray) -> np.ndarray:
        out: np.ndarray = totals[..., 0] / totals[..., 1]
        return out

    draws = np.random.default_rng(seed).integers(0, len(names), size=(resamples, len(names)))
    deltas = rate(cand[draws].sum(axis=1)) - rate(ref[draws].sum(axis=1))
    low, high = np.percentile(deltas, [2.5, 97.5])
    before, after = float(rate(ref.sum(axis=0))), float(rate(cand.sum(axis=0)))
    return {
        "reference": before,
        "candidate": after,
        "delta": after - before,
        "ci95": [float(low), float(high)],
    }
