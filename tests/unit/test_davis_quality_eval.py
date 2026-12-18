"""Unit tests for the DAVIS retrieval and tracking quality harness (no model, no dataset)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from eval import davis_quality_common as common
from eval.compare_davis_quality import compare
from ov_analytics.eval_metrics.bootstrap import (
    cluster_bootstrap_ci,
    paired_cluster_bootstrap_ci,
)
from ov_analytics.eval_metrics.moment_retrieval import (
    RetrievedMoment,
    accept_rate,
    auroc,
    first_hit_ranks,
    gt_boxes_by_object_id,
    summarize_positive_queries,
    threshold_for_false_accept_rate,
)
from ov_analytics.eval_metrics.tracking_eval import (
    TrackingCounts,
    score_tracking_sequence,
    summarize_tracking,
)
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.schemas import OpenVocabDetection

BOX = (10.0, 10.0, 50.0, 50.0)
FAR_BOX = (200.0, 200.0, 240.0, 240.0)


def test_gt_boxes_keep_davis_palette_object_ids() -> None:
    mask = np.zeros((60, 80, 3), dtype=np.uint8)
    mask[5:15, 10:30] = (0, 0, 128)  # palette index 1 (BGR)
    mask[30:50, 40:70] = (0, 128, 128)  # palette index 3
    assert gt_boxes_by_object_id(mask) == {
        1: (10.0, 5.0, 30.0, 15.0),
        3: (40.0, 30.0, 70.0, 50.0),
    }


def test_gt_boxes_reject_colours_outside_the_palette() -> None:
    mask = np.full((4, 4, 3), 7, dtype=np.uint8)
    with pytest.raises(ValueError, match="palette"):
        gt_boxes_by_object_id(mask)


def test_first_hit_needs_right_video_right_object_and_overlap() -> None:
    gt = {0: {1: BOX, 2: FAR_BOX}}
    targets = {"dog": frozenset({1})}
    ranked = [
        RetrievedMoment("cow", 0, BOX),  # wrong video
        RetrievedMoment("dog", 0, FAR_BOX),  # right video, box of another object
        RetrievedMoment("dog", 0, BOX),  # hit
    ]
    moment, video = first_hit_ranks(ranked, targets, lambda _seq, idx: gt[idx], iou_threshold=0.3)
    assert moment == 3
    assert video == 2


def test_no_hit_when_the_target_object_is_not_visible_in_the_frame() -> None:
    moment, video = first_hit_ranks(
        [RetrievedMoment("dog", 0, BOX)],
        {"dog": frozenset({5})},
        lambda _seq, _idx: {1: BOX},
        iou_threshold=0.3,
    )
    assert (moment, video) == (None, 1)


def test_positive_summary_metrics() -> None:
    units = [("a", (1, 1)), ("b", (4, 2)), ("c", (None, 7)), ("d", (None, None))]
    summary = summarize_positive_queries(units, n_boot=200)
    assert summary["video_r_at_1"]["value"] == 0.25
    assert summary["video_r_at_5"]["value"] == 0.5
    assert summary["moment_r_at_1"]["value"] == 0.25
    assert summary["moment_r_at_5"]["value"] == 0.5
    assert summary["moment_mrr"]["value"] == pytest.approx((1.0 + 0.25) / 4, abs=1e-4)
    lo, hi = summary["moment_r_at_5"]["ci95"]
    assert 0.0 <= lo <= 0.5 <= hi <= 1.0


def test_cluster_bootstrap_is_seeded_and_needs_two_clusters() -> None:
    units = [("a", 1.0), ("a", 1.0), ("b", 0.0), ("c", 1.0)]

    def mean(xs: Sequence[float]) -> float:
        return float(np.mean(xs))

    first = cluster_bootstrap_ci(units, mean, n_boot=500, seed=3)
    assert first == cluster_bootstrap_ci(units, mean, n_boot=500, seed=3)
    assert cluster_bootstrap_ci(units[:2], mean) is None


def test_paired_bootstrap_of_a_constant_improvement_has_no_width() -> None:
    before = {f"q{i}": (f"c{i}", float(i)) for i in range(6)}
    after = {k: (c, v + 2.0) for k, (c, v) in before.items()}
    ci = paired_cluster_bootstrap_ci(before, after, lambda xs: float(np.mean(xs)), n_boot=300)
    assert ci == pytest.approx((2.0, 2.0))


def test_paired_bootstrap_rejects_different_units() -> None:
    with pytest.raises(ValueError, match="same units"):
        paired_cluster_bootstrap_ci({"a": ("a", 1.0)}, {"b": ("b", 1.0)}, len)


@pytest.mark.parametrize(
    ("max_far", "expected_accepted"), [(0.0, 0), (0.10, 1), (0.25, 2), (0.5, 5)]
)
def test_threshold_admits_no_more_absent_queries_than_allowed(
    max_far: float, expected_accepted: int
) -> None:
    scores = [0.01 * i for i in range(1, 11)]
    threshold = threshold_for_false_accept_rate(scores, max_far)
    assert accept_rate(scores, threshold) == expected_accepted / 10


def test_threshold_with_tied_scores_stays_within_the_budget() -> None:
    scores = [0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    assert accept_rate(scores, threshold_for_false_accept_rate(scores, 0.10)) == 0.0


def test_accept_rate_counts_empty_results_as_rejected() -> None:
    assert accept_rate([None, 0.9], 0.5) == 0.5


def test_auroc() -> None:
    assert auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert auroc([0.5], [0.5]) == 0.5
    assert auroc([], [0.5]) is None


def test_tracking_counts_recall_precision_and_false_positives() -> None:
    frames = [
        ({1: BOX}, [(7, BOX), (8, FAR_BOX)]),
        ({1: BOX}, []),
        ({1: BOX}, [(7, BOX)]),
    ]
    counts = score_tracking_sequence(frames, iou_threshold=0.5)
    assert counts == TrackingCounts(frames=3, gt=3, tp=2, fp=1, id_switches=0)


def test_id_switch_is_counted_across_a_gap() -> None:
    frames = [({1: BOX}, [(7, BOX)]), ({1: BOX}, []), ({1: BOX}, [(9, BOX)])]
    assert score_tracking_sequence(frames, iou_threshold=0.5).id_switches == 1


def test_previous_match_is_kept_while_it_still_overlaps() -> None:
    near = (14.0, 10.0, 54.0, 50.0)
    frames = [
        ({1: BOX}, [(7, near)]),
        # Track 9 overlaps better now, but CLEAR MOT keeps track 7 while it stays valid.
        ({1: BOX}, [(9, BOX), (7, near)]),
    ]
    counts = score_tracking_sequence(frames, iou_threshold=0.5)
    assert counts.id_switches == 0
    assert counts.fp == 1


def test_tracking_summary() -> None:
    summary = summarize_tracking(
        {
            "a": TrackingCounts(frames=10, gt=10, tp=8, fp=2, id_switches=1),
            "b": TrackingCounts(frames=10, gt=10, tp=4, fp=0, id_switches=0),
        },
        n_boot=200,
    )
    assert summary["recall"]["value"] == 0.6
    assert summary["precision"]["value"] == pytest.approx(12 / 14, abs=1e-4)
    assert summary["fp_per_frame"]["value"] == 0.1
    assert summary["id_switches_per_1k_gt"]["value"] == 50.0
    assert summary["mota"]["value"] == pytest.approx(1 - (8 + 2 + 1) / 20)


def test_split_is_a_partition_of_the_30_val_sequences() -> None:
    split = common.load_split()
    assert len(split["dev"]) == len(split["test"]) == 15
    assert len(set(split["dev"]) | set(split["test"])) == 30


RECALL_SPLIT_PATH = common.SPLIT_PATH.with_name("split_recall.json")


def test_recall_split_keeps_val_and_its_relatives_out_of_the_held_out_test() -> None:
    raw = json.loads(RECALL_SPLIT_PATH.read_text(encoding="utf-8"))
    split = common.load_split(RECALL_SPLIT_PATH)
    dev, test, excluded = set(split["dev"]), set(split["test"]), set(raw["excluded"])
    assert (len(dev), len(test), len(excluded)) == (50, 28, 12)
    assert len(dev | test | excluded) == 90
    old = common.load_split()
    assert set(old["dev"]) | set(old["test"]) <= dev
    assert {"dog-agility", "horsejump-low", "scooter-gray", "paragliding", "hockey"} <= dev
    assert not test & {"bus", "bear", "hockey"}


def test_provenance_hashes_the_split_file_it_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(common, "_git", lambda _cwd, *argv: "")
    default = common.provenance()["split_sha256"]
    recall = common.provenance(RECALL_SPLIT_PATH)["split_sha256"]
    assert default != recall


def test_query_targets_stay_inside_their_split() -> None:
    split = common.load_split()
    queries = common.load_queries()["queries"]
    assert len({q["id"] for q in queries}) == len(queries)
    positives = [q for q in queries if q["targets"]]
    assert len(positives) >= 60
    assert len(queries) - len(positives) == 20
    for q in positives:
        assert q["kind"] in {"category", "attribute"}
        assert set(q["targets"]) <= set(split[q["split"]]), q["id"]
    for q in queries:
        if not q["targets"]:
            assert q["kind"].startswith("absent_"), q["id"]


class _ScriptedGrounder:
    def __init__(self) -> None:
        self.calls = 0

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        self.calls += 1
        return [OpenVocabDetection(xyxy=BOX, conf=0.9, label=prompts[0], prompt_index=0)]


@pytest.mark.parametrize("lag", [1, 3, 6])
def test_fixed_lag_grounder_delivers_exactly_lag_frames_late(lag: int) -> None:
    now = 0
    grounder = common.FixedLagGrounder(_ScriptedGrounder(), lag=lag, clock=lambda: now)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    delivered: dict[int, int] = {}
    for now in range(40):
        result = grounder.poll_result()
        if result is not None:
            delivered[now] = result.frame_idx
        if now % 10 == 0:
            grounder.submit(now, frame, ["a dog"])
    assert delivered == {src + lag: src for src in (0, 10, 20, 30) if src + lag < 40}


def test_fixed_lag_grounder_drops_the_older_pending_job() -> None:
    now = 0
    grounder = common.FixedLagGrounder(_ScriptedGrounder(), lag=6, clock=lambda: now)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    delivered: dict[int, int] = {}
    for now in range(20):
        result = grounder.poll_result()
        if result is not None:
            delivered[now] = result.frame_idx
        if now in (0, 2, 4):
            grounder.submit(now, frame, ["a dog"])
    # Job 0 occupies the worker until frame 6; job 4 replaced job 2 in the queue.
    assert delivered == {6: 0, 12: 4}


def test_cached_grounder_only_builds_the_adapter_on_a_miss(tmp_path: Path) -> None:
    built: list[_ScriptedGrounder] = []

    class _Adapter(_ScriptedGrounder):
        def unload(self) -> None:
            return None

    def factory(**_kwargs: Any) -> _Adapter:
        built.append(_Adapter())
        return built[-1]  # type: ignore[return-value]

    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    cold = common.CachedGrounder(
        kwargs={}, device="cpu", cache_path=tmp_path / "d.sqlite3", factory=factory
    )
    first = cold.ground(frame, ["a dog"], score_threshold=0.18)
    cold.close()
    warm = common.CachedGrounder(
        kwargs={}, device="cpu", cache_path=tmp_path / "d.sqlite3", factory=factory
    )
    assert warm.ground(frame, ["a dog"], score_threshold=0.18) == first
    assert (warm.hits, warm.misses, len(built)) == (1, 0, 1)
    warm.close()
    other = common.CachedGrounder(
        kwargs={"iou_nms": 0.4}, device="cpu", cache_path=tmp_path / "d.sqlite3", factory=factory
    )
    other.ground(frame, ["a dog"], score_threshold=0.18)
    assert other.misses == 1
    other.close()


def test_memo_rows_omit_raw_conf_unless_the_detector_reports_one(tmp_path: Path) -> None:
    """Rows must stay readable by code that predates `OpenVocabDetection.raw_conf`."""
    plain = OpenVocabDetection(xyxy=(0, 0, 9, 9), conf=0.5, label="dog", prompt_index=0)
    scored = plain.model_copy(update={"raw_conf": 0.6})
    assert "raw_conf" not in common.memo_row(plain)
    assert common.memo_row(scored)["raw_conf"] == 0.6
    old_schema_keys = {k for k in plain.model_dump() if k not in ("raw_conf", "margin")}
    assert set(common.memo_row(plain)) == old_schema_keys

    class _Adapter(_ScriptedGrounder):
        def unload(self) -> None:
            return None

    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    grounder = common.CachedGrounder(
        kwargs={},
        device="cpu",
        cache_path=tmp_path / "d.sqlite3",
        factory=lambda **_k: _Adapter(),  # type: ignore[arg-type,return-value]
    )
    grounder.ground(frame, ["a dog"], score_threshold=0.18)
    key_rows = [
        json.loads(bytes(v))
        for (v,) in grounder._store._con.execute("SELECT value FROM kv").fetchall()
    ]
    grounder.close()
    assert key_rows
    assert all("raw_conf" not in row for rows in key_rows for row in rows)


class _FakeSiglip:
    model_id = "fake/siglip"
    revision = "r1"
    dim = 4
    logit_scale = 10.0
    logit_bias = -2.0

    def __init__(self, **_kwargs: Any) -> None:
        pass

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        return np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(crops), 1))

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        return np.tile(np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32), (len(texts), 1))


def test_cached_encoder_reads_metadata_and_embeddings_without_a_model(tmp_path: Path) -> None:
    path = tmp_path / "e.sqlite3"
    crop = np.zeros((8, 8, 3), dtype=np.uint8)
    cold = common.CachedEncoder(device="cpu", cache_path=path, factory=_FakeSiglip)
    crops = cold.encode_crops([crop])
    text = cold.encode_text(["a dog"])
    cold.close()

    def no_model(**_kwargs: Any) -> Any:
        raise AssertionError("cache hit must not build the encoder")

    warm = common.CachedEncoder(device="cpu", cache_path=path, factory=no_model)
    assert (warm.model_id, warm.revision, warm.dim) == ("fake/siglip", "r1", 4)
    np.testing.assert_array_equal(warm.encode_crops([crop]), crops)
    np.testing.assert_array_equal(warm.encode_text(["a dog"]), text)
    warm.close()


@pytest.mark.parametrize("lag", [0, 3])
def test_run_sequence_is_deterministic(tmp_path: Path, lag: int) -> None:
    frames_dir = tmp_path / "JPEGImages" / "480p" / "toy"
    frames_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(24):
        cv2.imwrite(
            str(frames_dir / f"{i:05d}.jpg"), rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
        )
    sequence = common.load_sequence("toy", root=tmp_path)

    def run(tag: str) -> Any:
        config = common.build_pipeline_config(
            "toy",
            lag=lag,
            pipeline_overrides={"embedding_dim": 4, "min_crop_blur_var": 0.0},
            tracker_overrides={},
        )
        index = SemanticVideoIndex(tmp_path / f"{tag}.sqlite3", embedding_dim=4, max_entries=None)
        try:
            return common.run_sequence(
                sequence,
                config,
                lag=lag,
                grounder=_ScriptedGrounder(),
                encoder=_FakeSiglip(),
                index=index,
                vocabulary=("a dog",),
            )
        finally:
            index.close()

    first = run("a")
    assert len(first) == 24
    assert any(frame for frame in first), "the scripted detection should produce a track"
    assert first == run("b")


def _tracking_report(tp: int) -> dict[str, Any]:
    counts = {"frames": 10, "gt": 10, "tp": tp, "fp": 1, "id_switches": 0}
    return {
        "benchmark": "t",
        "split": "dev",
        "provenance": {"split_sha256": "s", "queries_sha256": "q"},
        "lags": {"0": {"per_sequence": {"a": counts, "b": counts}}},
    }


def test_compare_reports_paired_deltas() -> None:
    result = compare(
        _tracking_report(5), _tracking_report(7), before_variant="default", after_variant="default"
    )
    assert result["L=0"]["recall"]["delta"] == pytest.approx(0.2)


def test_compare_refuses_different_splits() -> None:
    other = json.loads(json.dumps(_tracking_report(5)))
    other["split"] = "test"
    with pytest.raises(ValueError, match="split"):
        compare(_tracking_report(5), other, before_variant="default", after_variant="default")
