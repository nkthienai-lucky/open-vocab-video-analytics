"""Regression tests for SemanticVideoIndex behaviour across reconnects and process restarts."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.masks.rle import encode_mask_rle
from ov_analytics.schemas import TrackMaskRecord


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
