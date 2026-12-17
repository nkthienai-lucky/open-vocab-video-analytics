"""Operating points of a detector under a precision floor and an absent-prompt false-box ceiling."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ov_analytics.eval_metrics.detector_curves import SCORE_BINS, VideoScores, pooled, score_bin

# Detections are collected from this score up, so lower thresholds cannot be evaluated.
MIN_THRESHOLD_BIN = score_bin(0.02)


def _kept(counts: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.cumsum(counts[..., ::-1], axis=-1)[..., ::-1]
    return out


def _best(
    tp: np.ndarray,
    fp: np.ndarray,
    absent: np.ndarray,
    gt: float,
    frames: float,
    min_precision: float,
    max_absent_per_frame: float,
) -> tuple[float, int | None]:
    kept_tp, kept_fp, kept_absent = _kept(tp), _kept(fp), _kept(absent)
    total = kept_tp + kept_fp
    ok = (
        (total > 0)
        & (kept_tp >= min_precision * total)
        & (kept_absent <= max_absent_per_frame * frames)
    )
    ok[:MIN_THRESHOLD_BIN] = False
    if gt <= 0 or not ok.any():
        return 0.0, None
    best = int(kept_tp[ok].max())
    if best == 0:
        return 0.0, None
    threshold = int(np.flatnonzero(ok & (kept_tp == best))[-1])
    return float(best / gt), threshold


def recall_star(
    videos: Mapping[str, VideoScores], min_precision: float, max_absent_per_frame: float
) -> tuple[float, int | None]:
    """Highest pooled recall over thresholds that satisfy both constraints, and that threshold bin.

    Of several thresholds with that recall, the highest one is returned. `(0.0, None)` if no
    threshold satisfies both constraints with at least one true positive.
    """
    total = pooled(videos)
    return _best(
        total.tp, total.fp, total.absent, total.gt, total.frames, min_precision,
        max_absent_per_frame,
    )  # fmt: skip


def paired_recall_star_delta(
    reference: Mapping[str, VideoScores],
    candidate: Mapping[str, VideoScores],
    min_precision: float,
    max_absent_per_frame: float,
    *,
    resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Candidate minus reference `recall_star`, paired bootstrap over videos.

    Both thresholds are re-selected inside every resample.
    """
    names = sorted(reference)
    if names != sorted(candidate):
        raise ValueError("reference and candidate were scored on different videos")
    arms = [
        (
            np.stack([videos[n].tp for n in names]),
            np.stack([videos[n].fp for n in names]),
            np.stack([videos[n].absent for n in names]),
            np.asarray([videos[n].gt for n in names], dtype=np.int64),
            np.asarray([videos[n].frames for n in names], dtype=np.int64),
        )
        for videos in (reference, candidate)
    ]

    def delta(weights: np.ndarray) -> float:
        ref, cand = (
            _best(
                weights @ tp, weights @ fp, weights @ absent, float(weights @ gt),
                float(weights @ frames), min_precision, max_absent_per_frame,
            )[0]
            for tp, fp, absent, gt, frames in arms
        )  # fmt: skip
        return cand - ref

    point = delta(np.ones(len(names), dtype=np.int64))
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples)
    for i in range(resamples):
        weights = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))
        draws[i] = delta(weights)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"delta": point, "ci95": [float(low), float(high)], "resamples": resamples, "seed": seed}


def score_map_anchors(
    videos: Mapping[str, VideoScores], t_star_bin: int | None, *, precision_at_030: float = 0.6246
) -> list[list[float]] | None:
    """Anchors `(raw score, pipeline score)` that put t* at 0.18 and t30 at 0.30.

    t30 is the lowest threshold above t* at which pooled precision reaches `precision_at_030`, or
    `t* + (1 - t*) / 3` if there is none. None if there is no t*.
    """
    if t_star_bin is None:
        return None
    total = pooled(videos)
    kept_tp, kept_fp = _kept(total.tp), _kept(total.fp)
    kept = kept_tp + kept_fp
    ok = (kept > 0) & (kept_tp >= precision_at_030 * kept)
    ok[:MIN_THRESHOLD_BIN] = False
    reached = np.flatnonzero(ok)
    t_star = t_star_bin / SCORE_BINS
    t30 = reached[0] / SCORE_BINS if reached.size and reached[0] > t_star_bin else None
    if t30 is None or t30 >= 1.0:
        t30 = t_star + (1.0 - t_star) / 3.0
    return [[0.0, 0.0], [t_star, 0.18], [float(t30), 0.30], [1.0, 1.0]]
