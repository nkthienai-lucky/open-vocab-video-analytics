"""Query scoring options: per-track aggregation and where the lexical boost is applied."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.schemas import NaturalLanguageQuery, QueryMatch

DIM = 8
QUERY = np.eye(1, DIM, dtype=np.float32)[0]


def _with_cosine(cos: float) -> np.ndarray:
    vec = np.zeros(DIM, dtype=np.float32)
    vec[0], vec[1] = cos, math.sqrt(1.0 - cos * cos)
    return vec


@contextmanager
def _index(
    tmp_path: Path,
    tracks: Sequence[tuple[int, str, Sequence[float]]],
    backend: Literal["python", "rust"] = "python",
    **kwargs: Any,
) -> Iterator[SemanticVideoIndex]:
    index = SemanticVideoIndex(
        tmp_path / "idx.sqlite3", embedding_dim=DIM, gallery_backend=backend, **kwargs
    )
    try:
        for track_id, label, cosines in tracks:
            for frame_idx, cos in enumerate(cosines):
                index.upsert_observation(
                    track_id=track_id,
                    cam_id="cam",
                    class_label=label,
                    frame_idx=frame_idx,
                    ts_ms=frame_idx * 40,
                    bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
                    conf=0.9,
                    embedding=_with_cosine(cos),
                )
        yield index
    finally:
        index.close()


def _search(
    index: SemanticVideoIndex, text: str = "a dog", *, dedup: bool = True, top_k: int = 10
) -> list[QueryMatch]:
    return index.query(
        NaturalLanguageQuery(query_text=text, top_k=top_k, deduplicate_tracks=dedup), QUERY
    )


# Track 1 has one lucky frame; track 2 matches consistently.
SPIKE_AND_STEADY = [(1, "a dog", [0.9, 0.1, 0.1]), (2, "a cat", [0.7, 0.7, 0.7, 0.0])]


def test_max_aggregation_ranks_a_track_by_its_best_observation(tmp_path: Path) -> None:
    with _index(tmp_path, SPIKE_AND_STEADY) as index:
        matches = _search(index)
    assert [m.track_id for m in matches] == [1, 2]
    assert matches[0].raw_cosine == pytest.approx(0.9, abs=1e-3)


def test_top3_mean_ranks_a_track_by_its_three_best_observations(tmp_path: Path) -> None:
    with _index(tmp_path, SPIKE_AND_STEADY, track_aggregation="top3_mean") as index:
        matches = _search(index)
    assert [m.track_id for m in matches] == [2, 1]
    assert matches[0].raw_cosine == pytest.approx(0.7, abs=1e-3)
    assert matches[1].raw_cosine == pytest.approx((0.9 + 0.1 + 0.1) / 3, abs=1e-3)


def test_top3_mean_returns_the_best_observation_of_the_track(tmp_path: Path) -> None:
    with _index(tmp_path, [(5, "a dog", [0.2, 0.8, 0.5])], track_aggregation="top3_mean") as index:
        (match,) = _search(index)
    assert match.uid.endswith(":1")


def test_top3_mean_uses_every_observation_even_with_a_small_top_k(tmp_path: Path) -> None:
    crowded = [(1, "a dog", [0.95] * 30), (2, "a cat", [0.6, 0.6, 0.6])]
    with _index(tmp_path, crowded, track_aggregation="top3_mean") as index:
        assert [m.track_id for m in _search(index, top_k=2)] == [1, 2]


def test_top3_mean_applies_only_to_deduplicated_queries(tmp_path: Path) -> None:
    with _index(tmp_path, SPIKE_AND_STEADY, track_aggregation="top3_mean") as index:
        matches = _search(index, dedup=False, top_k=1)
    assert matches[0].raw_cosine == pytest.approx(0.9, abs=1e-3)


def test_logit_boost_is_added_before_the_sigmoid(tmp_path: Path) -> None:
    tracks = [(1, "a dog", [0.3]), (2, "a cat", [0.5])]
    scale, bias, boost = 10.0, -8.0, 1.5
    with _index(
        tmp_path,
        tracks,
        siglip_logit_scale=scale,
        siglip_logit_bias=bias,
        lexical_logit_boost=boost,
    ) as index:
        by_track = {m.track_id: m for m in _search(index, "a brown dog")}

    def sigmoid(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-z))

    assert by_track[1].calibrated_score == pytest.approx(
        sigmoid(scale * by_track[1].raw_cosine + bias + boost)
    )
    assert by_track[2].calibrated_score == pytest.approx(
        sigmoid(scale * by_track[2].raw_cosine + bias)
    )


def test_probability_boost_outranks_a_much_better_match_and_logit_boost_does_not(
    tmp_path: Path,
) -> None:
    tracks = [(1, "dog", [0.01]), (2, "cat", [0.11])]
    calibration = {"siglip_logit_scale": 112.67, "siglip_logit_bias": -16.77}
    (tmp_path / "p").mkdir()
    (tmp_path / "l").mkdir()
    with _index(tmp_path / "p", tracks, lexical_boost=0.10, **calibration) as index:
        assert [m.track_id for m in _search(index)] == [1, 2]
    with _index(tmp_path / "l", tracks, lexical_logit_boost=2.0, **calibration) as index:
        assert [m.track_id for m in _search(index)] == [2, 1]


def test_logit_boost_needs_a_whole_word_match(tmp_path: Path) -> None:
    with _index(tmp_path, [(1, "a car", [0.3])], lexical_logit_boost=3.0) as index:
        (boosted,) = _search(index, "red car on a road")
        (plain,) = _search(index, "a cardboard box")
    assert boosted.calibrated_score > plain.calibrated_score


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lexical_logit_boost": -1.0},
        {"lexical_logit_boost": math.inf},
        {"lexical_logit_boost": True},
        {"lexical_boost": 0.1, "lexical_logit_boost": 1.0},
        {"track_aggregation": "median"},
    ],
)
def test_invalid_scoring_options_are_rejected(tmp_path: Path, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        SemanticVideoIndex(tmp_path / "idx.sqlite3", embedding_dim=DIM, **kwargs)


def test_top3_mean_on_the_rust_gallery(tmp_path: Path) -> None:
    pytest.importorskip("cv_edge_sdk_rs")
    with _index(tmp_path, SPIKE_AND_STEADY, backend="rust", track_aggregation="top3_mean") as index:
        assert [m.track_id for m in _search(index)] == [2, 1]
