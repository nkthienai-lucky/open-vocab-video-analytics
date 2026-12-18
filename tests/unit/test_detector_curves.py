"""Operating curves and recall at matched precision for the detector bake-off."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from ov_analytics.eval_metrics import detector_curves as curves

BOX = (0.0, 0.0, 10.0, 10.0)
FAR = (100.0, 100.0, 110.0, 110.0)


def test_each_ground_truth_box_is_matched_once_and_by_the_higher_score() -> None:
    out = curves.match_frame([BOX], [(0.4, BOX), (0.9, BOX), (0.6, FAR)])
    assert out == [(0.9, True), (0.6, False), (0.4, False)]


def test_a_detection_takes_the_free_box_it_overlaps_most() -> None:
    near = (2.0, 0.0, 12.0, 10.0)
    out = curves.match_frame([near, BOX], [(0.9, BOX), (0.8, near)])
    assert out == [(0.9, True), (0.8, True)]


def test_overlap_under_the_iou_threshold_is_a_false_positive() -> None:
    assert curves.match_frame([BOX], [(0.9, (6.0, 0.0, 16.0, 10.0))]) == [(0.9, False)]


@pytest.mark.parametrize(("score", "expected"), [(0.0, 0), (0.18, 180), (0.1797, 179), (1.0, 1000)])
def test_score_bins(score: float, expected: int) -> None:
    assert curves.score_bin(score) == expected


def _hist(**bins: int) -> np.ndarray:
    return curves.histogram({k.removeprefix("b"): v for k, v in bins.items()})


def test_recall_at_precision_takes_the_most_inclusive_threshold_that_qualifies() -> None:
    tp = _hist(b900=4, b500=4, b100=2)
    fp = _hist(b500=4, b100=30)
    assert curves.recall_at_precision(tp, fp, 10, 0.99) == (0.4, 900)
    recall, threshold = curves.recall_at_precision(tp, fp, 10, 0.60)
    assert recall == 0.8
    assert threshold is not None and 100 < threshold <= 500


def test_recall_at_precision_recovers_after_a_dip() -> None:
    tp = _hist(b900=1, b500=20)
    fp = _hist(b900=2)
    assert curves.recall_at_precision(tp, fp, 25, 0.8)[0] == pytest.approx(21 / 25)


def test_recall_is_zero_when_no_threshold_reaches_the_precision() -> None:
    assert curves.recall_at_precision(_hist(b500=1), _hist(b500=9), 10, 0.5) == (0.0, None)


def _video(tp: dict[str, int], fp: dict[str, int], absent: dict[str, int] | None = None) -> Any:
    return {"frames": 10, "gt": 10, "tp": tp, "fp": fp, "absent": absent or {}}


def test_operating_point_counts_boxes_at_or_above_the_threshold() -> None:
    videos = curves.videos_from_json(
        {"a": _video({"180": 3, "179": 5}, {"500": 1, "100": 9}, {"200": 2, "50": 7})}
    )
    assert curves.operating_point(videos, 180) == {
        "recall": 0.3,
        "precision": 0.75,
        "false_boxes_per_frame_absent_prompts": 0.2,
    }


def test_sparse_histograms_round_trip() -> None:
    counts = _hist(b3=2, b999=1)
    assert curves.to_sparse(counts) == {"3": 2, "999": 1}


def test_paired_delta_of_a_detector_with_itself_is_zero() -> None:
    videos = curves.videos_from_json(
        {name: _video({"600": i + 3}, {"600": 2, "200": 5}) for i, name in enumerate("abcde")}
    )
    out = curves.paired_recall_at_precision_delta(videos, videos, 0.6, resamples=200)
    assert out["delta"] == 0.0
    assert out["ci95"] == [0.0, 0.0]


def test_paired_delta_is_positive_for_a_uniformly_better_detector() -> None:
    ref = curves.videos_from_json({n: _video({"600": 3}, {"600": 1}) for n in "abcde"})
    cand = curves.videos_from_json({n: _video({"600": 7}, {"600": 1}) for n in "abcde"})
    out = curves.paired_recall_at_precision_delta(ref, cand, 0.7, resamples=200)
    assert out["delta"] == pytest.approx(0.4)
    assert out["ci95"][0] > 0.39


def test_paired_delta_refuses_different_videos() -> None:
    a = curves.videos_from_json({"a": _video({}, {})})
    b = curves.videos_from_json({"b": _video({}, {})})
    with pytest.raises(ValueError, match="different videos"):
        curves.paired_recall_at_precision_delta(a, b, 0.5, resamples=10)


def test_fixed_threshold_deltas_use_each_detector_at_its_own_threshold() -> None:
    ref = curves.videos_from_json(
        {n: _video({"200": 4, "100": 6}, {"200": 4}, {"200": 1, "100": 9}) for n in "abcde"}
    )
    cand = curves.videos_from_json(
        {n: _video({"400": 7, "300": 3}, {"400": 3}, {"400": 2, "300": 9}) for n in "abcde"}
    )
    out = curves.paired_fixed_threshold_deltas(ref, 180, cand, 400, resamples=200)
    assert out["recall"]["delta"] == pytest.approx(0.3)
    assert out["precision"]["reference"] == pytest.approx(0.5)
    assert out["precision"]["candidate"] == pytest.approx(0.7)
    assert out["false_boxes_per_frame_absent_prompts"]["delta"] == pytest.approx(0.1)
    assert out["recall"]["ci95"] == pytest.approx([0.3, 0.3])


def test_fixed_threshold_deltas_refuse_different_videos() -> None:
    a = curves.videos_from_json({"a": _video({}, {})})
    b = curves.videos_from_json({"b": _video({}, {})})
    with pytest.raises(ValueError, match="different videos"):
        curves.paired_fixed_threshold_deltas(a, 180, b, 300, resamples=10)


def test_paired_rate_delta_pools_counts_over_frames() -> None:
    ref = {"a": (2, 10), "b": (0, 30)}
    cand = {"a": (6, 10), "b": (4, 30)}
    out = curves.paired_rate_delta(ref, cand, resamples=500)
    assert out["reference"] == pytest.approx(0.05)
    assert out["candidate"] == pytest.approx(0.25)
    assert out["ci95"][0] == pytest.approx(4 / 30)
    assert out["ci95"][1] == pytest.approx(0.4)
