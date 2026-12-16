"""Regression tests for SemanticVideoIndex behaviour across reconnects and process restarts."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.masks.rle import encode_mask_rle
from ov_analytics.schemas import NaturalLanguageQuery, QueryMatch, TrackMaskRecord


def _emb(axis: int, dim: int = 8) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[axis] = 1.0
    return vec


def _add(
    idx: SemanticVideoIndex,
    *,
    track_id: int,
    frame_idx: int,
    ts_ms: int,
    cam_id: str = "cam0",
    label: str = "car",
    axis: int = 0,
) -> str:
    return idx.upsert_observation(
        track_id=track_id,
        cam_id=cam_id,
        class_label=label,
        frame_idx=frame_idx,
        ts_ms=ts_ms,
        bbox_xyxy=(10.0, 10.0, 40.0, 40.0),
        conf=0.9,
        embedding=_emb(axis),
    )


def _db_uids(path: Path) -> set[str]:
    with sqlite3.connect(path) as conn:
        return {str(r[0]) for r in conn.execute("SELECT uid FROM observations")}


# --- Retention and pruning after a source reconnect (ts_ms restarts at 0) ----------------------


def test_retention_evicts_oldest_inserted_rows_after_ts_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "reconnect.sqlite3"
    idx = SemanticVideoIndex(
        db_path, embedding_dim=8, gallery_backend="python", retention_max_observations=10
    )
    try:
        before = [_add(idx, track_id=1, frame_idx=i, ts_ms=100_000 + i * 33) for i in range(10)]
        # Source reopens: frame timestamps restart at 0, tracker IDs are offset.
        after = [_add(idx, track_id=2, frame_idx=i, ts_ms=i * 33) for i in range(5)]

        remaining = _db_uids(db_path)
        assert set(after) <= remaining, "observations made after the reconnect were evicted"
        assert remaining == set(before[-len(remaining) + len(after) :]) | set(after)
        assert len(idx) == len(remaining) == idx.observation_count() <= 10
    finally:
        idx.close()


def test_prune_older_than_keeps_rows_ingested_after_ts_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "prune.sqlite3"
    idx = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
    rle = encode_mask_rle(np.ones((4, 4), dtype=np.uint8))

    def _mask(event_id: str, track_id: int, ts_ms: int) -> None:
        idx.record_mask_event(
            event_id=event_id,
            cam_id="cam0",
            record=TrackMaskRecord(
                track_id=track_id, frame_idx=0, ts_ms=ts_ms, class_label="car", mask_rle=rle
            ),
        )

    try:
        old = [
            _add(idx, track_id=1, frame_idx=i, ts_ms=ts)
            for i, ts in enumerate((0, 1_000, 60_000, 61_000))
        ]
        _mask("mask-old", 1, 500)
        _mask("mask-recent", 1, 60_500)
        new = [_add(idx, track_id=2, frame_idx=i, ts_ms=ts) for i, ts in enumerate((0, 33))]
        _mask("mask-after-reconnect", 2, 33)

        stats = idx.prune_older_than(50_000)

        assert _db_uids(db_path) == set(old[2:]) | set(new)
        assert stats["observations"] == 2
        assert stats["gallery"] == 2
        assert len(idx) == 4
        assert stats["mask_events"] == 1
        assert idx.mask_event_count() == 2
        with sqlite3.connect(db_path) as conn:
            events = {r[0] for r in conn.execute("SELECT event_id FROM mask_events")}
        assert events == {"mask-recent", "mask-after-reconnect"}
    finally:
        idx.close()


def test_prune_older_than_treats_each_camera_clock_independently(tmp_path: Path) -> None:
    db_path = tmp_path / "prune_cams.sqlite3"
    idx = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
    try:
        a_new = _add(idx, cam_id="cam-a", track_id=1, frame_idx=0, ts_ms=90_000)
        _add(idx, cam_id="cam-b", track_id=1, frame_idx=0, ts_ms=1_000)
        b_new = _add(idx, cam_id="cam-b", track_id=1, frame_idx=1, ts_ms=80_000)

        stats = idx.prune_older_than(50_000)

        assert stats["observations"] == 1
        assert _db_uids(db_path) == {a_new, b_new}
    finally:
        idx.close()


# --- Persisted embeddings, rehydration and run-scoped track identity ---------------------------


def _query(idx: SemanticVideoIndex, vec: np.ndarray, *, dedup: bool = False) -> list[QueryMatch]:
    return idx.query(
        NaturalLanguageQuery(query_text="anything", top_k=20, deduplicate_tracks=dedup), vec
    )


@pytest.mark.parametrize("backend", ["python", "auto"])
def test_search_returns_the_same_hits_after_close_and_reopen(
    tmp_path: Path, backend: Literal["python", "auto"]
) -> None:
    db_path = tmp_path / "persist.sqlite3"
    rng = np.random.default_rng(11)
    vectors = rng.standard_normal((12, 768)).astype(np.float32)
    probe = rng.standard_normal(768).astype(np.float32)

    idx = SemanticVideoIndex(db_path, gallery_backend=backend)
    for i, vec in enumerate(vectors):
        idx.upsert_observation(
            track_id=i + 1,
            cam_id="cam0",
            class_label=f"label-{i}",
            frame_idx=i,
            ts_ms=i * 33,
            bbox_xyxy=(10.0, 10.0, 40.0, 40.0),
            conf=0.9,
            embedding=vec,
        )
    before = _query(idx, probe)
    idx.close()
    assert len(before) == 12

    reopened = SemanticVideoIndex(db_path, gallery_backend=backend)
    try:
        assert len(reopened) == 12
        after = {m.uid: m for m in _query(reopened, probe)}
        assert set(after) == {m.uid for m in before}
        for old in before:
            new = after[old.uid]
            assert (new.track_id, new.cam_id, new.class_label, new.t_start_ms, new.t_end_ms) == (
                old.track_id,
                old.cam_id,
                old.class_label,
                old.t_start_ms,
                old.t_end_ms,
            )
            # Embeddings are stored as float16.
            assert new.raw_cosine == pytest.approx(old.raw_cosine, abs=5e-4)
    finally:
        reopened.close()

    with sqlite3.connect(db_path) as conn:
        sizes = {r[0] for r in conn.execute("SELECT length(embedding) FROM observations")}
    assert sizes == {768 * 2}


def test_new_runs_track_1_does_not_merge_into_old_runs_track_1(tmp_path: Path) -> None:
    db_path = tmp_path / "runs.sqlite3"
    idx = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
    first = _add(idx, track_id=1, frame_idx=0, ts_ms=0, label="car", axis=0)
    idx.close()

    idx = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
    try:
        second = _add(idx, track_id=1, frame_idx=0, ts_ms=0, label="dog", axis=1)
        sibling = _add(idx, track_id=1, frame_idx=1, ts_ms=33, label="dog", axis=1)

        assert len({first, second, sibling}) == 3
        assert idx.track_count() == 2
        assert idx.observation_count() == 3
        deduped = _query(idx, _emb(0) + _emb(1), dedup=True)
        assert sorted((m.run_id, m.track_id, m.class_label) for m in deduped) == [
            (0, 1, "car"),
            (1, 1, "dog"),
        ]

        rle = encode_mask_rle(np.ones((4, 4), dtype=np.uint8))
        record = TrackMaskRecord(track_id=1, frame_idx=0, ts_ms=0, class_label="x", mask_rle=rle)
        idx.record_mask_event(event_id="current", cam_id="cam0", record=record)
        idx.record_mask_event(event_id="historic", cam_id="cam0", record=record, run_id=0)
    finally:
        idx.close()

    with sqlite3.connect(db_path) as conn:
        track_of = dict(conn.execute("SELECT uid, track_uid FROM observations"))
        mask_of = dict(conn.execute("SELECT event_id, track_uid FROM mask_events"))
    assert track_of[first] != track_of[second] == track_of[sibling]
    assert mask_of == {"current": track_of[second], "historic": track_of[first]}


def test_read_only_session_does_not_allocate_a_run(tmp_path: Path) -> None:
    db_path = tmp_path / "readonly.sqlite3"
    idx = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
    _add(idx, track_id=1, frame_idx=0, ts_ms=0)
    idx.close()
    for _ in range(3):
        reader = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
        assert len(_query(reader, _emb(0))) == 1
        reader.close()

    idx = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
    try:
        _add(idx, track_id=1, frame_idx=0, ts_ms=0, axis=1)
        assert sorted(m.run_id for m in _query(idx, _emb(0))) == [0, 1]
    finally:
        idx.close()


_OLD_SCHEMA = """
CREATE TABLE tracks (
    track_uid TEXT PRIMARY KEY,
    track_id INTEGER NOT NULL,
    cam_id TEXT NOT NULL,
    class_label TEXT NOT NULL,
    first_ts_ms INTEGER NOT NULL,
    last_ts_ms INTEGER NOT NULL,
    observation_count INTEGER NOT NULL
);
CREATE TABLE observations (
    uid TEXT PRIMARY KEY,
    track_uid TEXT NOT NULL,
    frame_idx INTEGER NOT NULL,
    ts_ms INTEGER NOT NULL,
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    x2 REAL NOT NULL,
    y2 REAL NOT NULL,
    conf REAL NOT NULL
);
CREATE TABLE mask_events (
    event_id TEXT PRIMARY KEY,
    track_uid TEXT NOT NULL,
    frame_idx INTEGER NOT NULL,
    ts_ms INTEGER NOT NULL,
    size_h INTEGER NOT NULL,
    size_w INTEGER NOT NULL,
    rle_json TEXT NOT NULL,
    j_score REAL,
    f_score REAL
);
CREATE TABLE vlm_verifications (
    event_id TEXT PRIMARY KEY,
    verified INTEGER NOT NULL,
    confidence REAL NOT NULL,
    reasoning TEXT NOT NULL,
    attrs_json TEXT NOT NULL,
    created_ts_ms INTEGER NOT NULL
);
INSERT INTO tracks VALUES ('cam0:1', 1, 'cam0', 'car', 0, 33, 2);
INSERT INTO observations VALUES ('cam0:1:0', 'cam0:1', 0, 0, 1, 1, 20, 20, 0.9);
INSERT INTO observations VALUES ('cam0:1:1', 'cam0:1', 1, 33, 1, 1, 20, 20, 0.9);
INSERT INTO mask_events VALUES ('old-mask', 'cam0:1', 0, 0, 4, 4, '{}', NULL, NULL);
INSERT INTO vlm_verifications VALUES ('old-vlm', 1, 0.9, 'ok', '[]', 5);
"""


def test_database_created_by_the_old_schema_opens_and_keeps_its_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(_OLD_SCHEMA)
    conn.close()

    idx = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
    assert (idx.track_count(), idx.observation_count(), idx.mask_event_count()) == (1, 2, 1)
    assert idx.vlm_verification_count() == 1
    assert idx.get_vlm_verification("old-vlm") is not None
    # Old rows never stored an embedding, so they cannot be searched.
    assert len(idx) == 0
    assert _query(idx, _emb(0)) == []

    fresh = _add(idx, track_id=1, frame_idx=0, ts_ms=0)
    assert fresh != "cam0:1:0", "new run overwrote a legacy observation"
    assert (idx.track_count(), idx.observation_count()) == (2, 3)
    idx.close()

    # Migration is idempotent and the new row is searchable after another restart.
    idx = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
    try:
        assert [(m.uid, m.run_id, m.track_id) for m in _query(idx, _emb(0))] == [(fresh, 1, 1)]
        assert {"cam0:1:0", "cam0:1:1", fresh} == _db_uids(db_path)
    finally:
        idx.close()


def test_retention_and_prune_stay_consistent_with_rehydrated_gallery(tmp_path: Path) -> None:
    db_path = tmp_path / "consistent.sqlite3"

    def _open() -> SemanticVideoIndex:
        return SemanticVideoIndex(
            db_path, embedding_dim=8, gallery_backend="python", retention_max_observations=6
        )

    idx = _open()
    for i in range(6):
        _add(idx, track_id=1, frame_idx=i, ts_ms=i * 100)
    idx.close()

    idx = _open()
    assert len(idx) == 6
    newest = [_add(idx, track_id=1, frame_idx=i, ts_ms=i * 100) for i in range(3)]
    live = {m.uid for m in _query(idx, _emb(0))}
    assert live == _db_uids(db_path)
    assert set(newest) <= live
    assert len(idx) == idx.observation_count() == 6
    idx.close()

    idx = _open()
    try:
        assert {m.uid for m in _query(idx, _emb(0))} == _db_uids(db_path) == live
        stats = idx.prune_older_than(10_000_000)
        assert stats["gallery"] == stats["observations"] == 6
        assert len(idx) == 0
    finally:
        idx.close()

    idx = _open()
    try:
        assert len(idx) == 0
    finally:
        idx.close()


def test_rehydration_loads_only_the_newest_max_entries(tmp_path: Path) -> None:
    db_path = tmp_path / "bounded.sqlite3"
    idx = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
    uids = [_add(idx, track_id=1, frame_idx=i, ts_ms=1000 - i) for i in range(10)]
    idx.close()

    idx = SemanticVideoIndex(db_path, embedding_dim=8, max_entries=4, gallery_backend="python")
    try:
        assert {m.uid for m in _query(idx, _emb(0))} == set(uids[-4:])
    finally:
        idx.close()


def test_reopening_with_a_different_embedding_dim_is_rejected(tmp_path: Path) -> None:
    db_path = tmp_path / "dim.sqlite3"
    idx = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
    _add(idx, track_id=1, frame_idx=0, ts_ms=0)
    idx.close()

    with pytest.raises(AppError, match="CV_QUERY_002"):
        SemanticVideoIndex(db_path, embedding_dim=16, gallery_backend="python")


# --- Time-based pruning across process restarts (each run has its own stream clock) ------------

_MIN = 60_000
_HOUR = 60 * _MIN


def _write_run(db_path: Path, timestamps_ms: list[int], *, masks: bool = False) -> list[str]:
    """One index session (= one run) writing an observation, optionally a mask, per timestamp."""
    idx = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
    rle = encode_mask_rle(np.ones((4, 4), dtype=np.uint8))
    try:
        uids = [_add(idx, track_id=1, frame_idx=i, ts_ms=ts) for i, ts in enumerate(timestamps_ms)]
        if masks:
            for uid, ts in zip(uids, timestamps_ms, strict=True):
                idx.record_mask_event(
                    event_id=f"mask:{uid}",
                    cam_id="cam0",
                    record=TrackMaskRecord(
                        track_id=1, frame_idx=0, ts_ms=ts, class_label="car", mask_rle=rle
                    ),
                )
        return uids
    finally:
        idx.close()


def _mask_ids(path: Path) -> set[str]:
    with sqlite3.connect(path) as conn:
        return {str(r[0]) for r in conn.execute("SELECT event_id FROM mask_events")}


def test_prune_older_than_still_expires_rows_of_a_run_after_a_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "prune_runs.sqlite3"
    run0 = _write_run(db_path, [h * _HOUR for h in range(10)], masks=True)
    run1 = _write_run(db_path, [m * _MIN for m in range(120)], masks=True)
    expected = set(run0[1:]) | set(run1[60:])

    idx = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
    try:
        stats = idx.prune_older_than(_HOUR)
        assert stats["observations"] == 61
        assert _db_uids(db_path) == expected
        assert stats["mask_events"] == 61
        assert _mask_ids(db_path) == {f"mask:{uid}" for uid in expected}
        assert stats["gallery"] == 61
        assert len(idx) == idx.observation_count() == len(expected)
        again = idx.prune_older_than(_HOUR)
        assert again["observations"] == again["mask_events"] == 0
    finally:
        idx.close()


def test_prune_older_than_keeps_a_newest_run_that_is_shorter_than_the_cutoff(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "prune_young.sqlite3"
    run0 = _write_run(db_path, [h * _HOUR for h in range(10)], masks=True)
    run1 = _write_run(db_path, [m * _MIN for m in range(30)], masks=True)
    expected = set(run0[1:]) | set(run1)

    idx = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
    try:
        assert idx.prune_older_than(_HOUR)["observations"] == 1
        assert _db_uids(db_path) == expected
        assert _mask_ids(db_path) == {f"mask:{uid}" for uid in expected}
        assert idx.prune_older_than(_HOUR)["observations"] == 0
    finally:
        idx.close()


def test_prune_older_than_drops_a_short_run_that_has_been_superseded(tmp_path: Path) -> None:
    db_path = tmp_path / "prune_superseded.sqlite3"
    _write_run(db_path, [m * _MIN for m in range(30)])
    run1 = _write_run(db_path, [m * _MIN for m in range(120)])

    idx = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
    try:
        assert idx.prune_older_than(_HOUR)["observations"] == 90
        assert _db_uids(db_path) == set(run1[60:])
    finally:
        idx.close()


def test_prune_older_than_known_limit_reconnect_within_one_run(tmp_path: Path) -> None:
    """Pins the documented limit: a reconnect inside a run does not start a new clock scope."""
    db_path = tmp_path / "prune_reconnect.sqlite3"
    idx = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
    try:
        before = [_add(idx, track_id=1, frame_idx=h, ts_ms=h * _HOUR) for h in range(10)]
        after = [_add(idx, track_id=2, frame_idx=m, ts_ms=m * _MIN) for m in range(120)]

        assert idx.prune_older_than(_HOUR)["observations"] == 1
        # The 60 post-reconnect rows below the cutoff are retained: they sit behind kept rows
        # of the same (camera, run). Fixing this needs a persisted per-reconnect segment id.
        assert _db_uids(db_path) == set(before[1:]) | set(after)
    finally:
        idx.close()
