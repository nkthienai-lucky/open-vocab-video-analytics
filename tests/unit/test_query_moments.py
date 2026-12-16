"""A query hit names the observation that was scored: frame, box, track span and thumbnail."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
from cv_edge_sdk.ingest.protocol import VideoFrame
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from fastapi.testclient import TestClient

from ov_analytics.api import ServiceState, create_app
from ov_analytics.index.semantic_store import ObservationBatchItem, SemanticVideoIndex
from ov_analytics.pipeline import HotPathPipeline
from ov_analytics.schemas import (
    MotionGateConfig,
    NaturalLanguageQuery,
    OpenVocabDetection,
    PipelineConfig,
    QueryMatch,
)


def _emb(axis: int, dim: int = 8) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[axis] = 1.0
    return vec


def _item(
    frame_idx: int,
    *,
    axis: int = 0,
    track_id: int = 1,
    thumbnail: bytes | None = None,
) -> ObservationBatchItem:
    return ObservationBatchItem(
        track_id=track_id,
        cam_id="clip.mp4",
        class_label="dog",
        frame_idx=frame_idx,
        ts_ms=frame_idx * 40,
        bbox_xyxy=(float(frame_idx), 2.0, float(frame_idx) + 30.0, 52.0),
        conf=0.9,
        embedding=_emb(axis),
        thumbnail_jpeg=thumbnail,
    )


def _open(path: Path, **kwargs: int) -> SemanticVideoIndex:
    return SemanticVideoIndex(path, embedding_dim=8, gallery_backend="python", **kwargs)


def _query(index: SemanticVideoIndex, *, dedup: bool) -> list[QueryMatch]:
    return index.query(
        NaturalLanguageQuery(query_text="dog", top_k=10, deduplicate_tracks=dedup), _emb(0)
    )


@pytest.mark.parametrize("reopen", [False, True], ids=["live", "after-restart"])
def test_best_hit_carries_its_own_frame_and_box_and_the_track_span(
    tmp_path: Path, reopen: bool
) -> None:
    path = tmp_path / "moments.sqlite3"
    index = _open(path)
    # Frame 20 matches the query exactly; the track was first seen at 10 and last at 50.
    index.upsert_observations_batch(
        [_item(10, axis=1), _item(20, axis=0), _item(50, axis=2), _item(90, axis=1, track_id=2)]
    )
    if reopen:
        index.close()
        index = _open(path)
    try:
        best = _query(index, dedup=True)[0]
    finally:
        index.close()

    assert best.frame_idx == 20
    assert best.bbox_xyxy == (20.0, 2.0, 50.0, 52.0)
    assert (best.track_t_start_ms, best.track_t_end_ms) == (400, 2000)
    # The original fields keep their meaning: the timestamp of the scored observation.
    assert (best.t_start_ms, best.t_end_ms) == (800, 800)


def test_every_hit_without_dedup_carries_its_own_frame(tmp_path: Path) -> None:
    index = _open(tmp_path / "all.sqlite3")
    index.upsert_observations_batch([_item(10), _item(20), _item(50)])
    try:
        hits = _query(index, dedup=False)
    finally:
        index.close()
    assert sorted((h.frame_idx, h.t_start_ms) for h in hits) == [(10, 400), (20, 800), (50, 2000)]
    assert {(h.track_t_start_ms, h.track_t_end_ms) for h in hits} == {(400, 2000)}


def test_query_match_without_the_new_fields_still_validates() -> None:
    match = QueryMatch(
        uid="cam:1:0",
        track_id=1,
        cam_id="cam",
        class_label="dog",
        t_start_ms=0,
        t_end_ms=0,
        raw_cosine=0.5,
        calibrated_score=0.5,
    )
    assert match.frame_idx is None
    assert match.bbox_xyxy is None
    assert match.track_t_start_ms is None
    assert match.track_t_end_ms is None


def test_thumbnail_is_the_one_stored_with_that_observation(tmp_path: Path) -> None:
    path = tmp_path / "thumb.sqlite3"
    index = _open(path)
    uids = index.upsert_observations_batch(
        [_item(10, thumbnail=b"ten"), _item(20, thumbnail=b"twenty"), _item(30)]
    )
    index.close()
    index = _open(path)
    try:
        assert index.get_thumbnail(uids[0]) == b"ten"
        assert index.get_thumbnail(uids[1]) == b"twenty"
        # No thumbnail stored: no substitute from the same track.
        assert index.get_thumbnail(uids[2]) is None
        assert index.get_thumbnail("clip.mp4:1:999") is None
    finally:
        index.close()


def test_thumbnails_leave_with_their_observations(tmp_path: Path) -> None:
    index = _open(tmp_path / "evict.sqlite3", retention_max_observations=2)
    try:
        first = index.upsert_observations_batch([_item(10, thumbnail=b"ten")])[0]
        index.upsert_observations_batch([_item(20, thumbnail=b"twenty"), _item(30)])
        assert index.get_thumbnail(first) is None
    finally:
        index.close()


def test_database_from_before_thumbnails_is_migrated_in_place(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite3"
    index = _open(path)
    old_uid = index.upsert_observations_batch([_item(20)])[0]
    index.close()
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE observations DROP COLUMN thumbnail")
    conn.close()

    for _ in range(2):  # idempotent
        index = _open(path)
        try:
            hit = next(h for h in _query(index, dedup=False) if h.uid == old_uid)
            assert hit.frame_idx == 20
            assert hit.bbox_xyxy == (20.0, 2.0, 50.0, 52.0)
            assert index.get_thumbnail(old_uid) is None
        finally:
            index.close()

    index = _open(path)
    try:
        new_uid = index.upsert_observations_batch([_item(30, thumbnail=b"new")])[0]
        assert index.get_thumbnail(new_uid) == b"new"
        assert index.observation_count() == 2
    finally:
        index.close()


# --- Pipeline: the stored thumbnail is the crop that was embedded ------------------------------

_COLORS = ((0, 0, 255), (0, 255, 0), (255, 0, 0))


def _frame(frame_idx: int) -> VideoFrame:
    img = np.full((240, 320, 3), 30, dtype=np.uint8)
    img[60:160, 100:200] = _COLORS[frame_idx]
    return VideoFrame(frame_idx, frame_idx * 40, img, "cam0")


class _BoxGrounder:
    estimated_vram_mb = 0

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        _ = (frame_bgr, prompts, score_threshold)
        return [
            OpenVocabDetection(
                xyxy=(100.0, 60.0, 200.0, 160.0), conf=0.9, label="box", prompt_index=0
            )
        ]


class _Encoder:
    dim = 8
    estimated_vram_mb = 0

    def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(crops), 8), dtype=np.float32)
        out[:, 0] = 1.0
        return out

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        return np.tile(_emb(0), (len(texts), 1))


def _run_pipeline(path: Path, *, store: bool, async_embedding: bool) -> None:
    index = _open(path)
    hp = HotPathPipeline(
        PipelineConfig(
            cam_id="cam0",
            embedding_dim=8,
            keyframe_interval=1,
            enable_cmc=False,
            enable_reid_recovery=False,
            adaptive_keyframe_stride=False,
            motion_gate=MotionGateConfig(enabled=False),
            async_embedding=async_embedding,
            store_thumbnails=store,
        ),
        grounder=_BoxGrounder(),
        encoder=_Encoder(),
        index=index,
        tracker_backend="python",
        publish_jpeg=False,
    )
    try:
        for i in range(3):
            hp.process_frame(_frame(i), ["box"])
            assert hp.drain_async()
            time.sleep(0.01)
    finally:
        hp.close()
        index.close()


@pytest.mark.parametrize("async_embedding", [False, True], ids=["sync-embed", "async-embed"])
def test_pipeline_stores_the_embedded_crop_as_the_observation_thumbnail(
    tmp_path: Path, async_embedding: bool
) -> None:
    path = tmp_path / "pipe.sqlite3"
    _run_pipeline(path, store=True, async_embedding=async_embedding)
    with sqlite3.connect(path) as conn:
        rows = conn.execute("SELECT frame_idx, thumbnail FROM observations").fetchall()
    conn.close()
    assert len(rows) >= 2
    for frame_idx, blob in rows:
        img = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img is not None
        center = img[img.shape[0] // 2, img.shape[1] // 2].astype(int)
        assert np.abs(center - np.array(_COLORS[frame_idx])).max() < 40


def test_pipeline_stores_no_pixels_unless_asked(tmp_path: Path) -> None:
    path = tmp_path / "nopixels.sqlite3"
    _run_pipeline(path, store=False, async_embedding=False)
    with sqlite3.connect(path) as conn:
        rows = conn.execute("SELECT thumbnail FROM observations").fetchall()
    conn.close()
    assert rows and all(blob is None for (blob,) in rows)


# --- API -------------------------------------------------------------------------------------


def test_api_serves_the_fields_and_the_exact_thumbnail(tmp_path: Path) -> None:
    index = _open(tmp_path / "api.sqlite3")
    uids = index.upsert_observations_batch(
        [_item(20, thumbnail=b"scored"), _item(50, axis=2, thumbnail=b"newer"), _item(70, axis=3)]
    )
    state = ServiceState(
        cam_id="clip.mp4",
        index=index,
        text_encoder=_Encoder(),
        live_hub=LiveFrameHub(),
        manage_lifecycle=True,
    )
    with TestClient(create_app(state)) as client:
        res = client.post("/api/v1/query", json={"query_text": "dog", "deduplicate_tracks": True})
        assert res.status_code == 200
        match = res.json()["matches"][0]
        assert match["uid"] == uids[0]
        assert match["frame_idx"] == 20
        assert match["bbox_xyxy"] == [20.0, 2.0, 50.0, 52.0]
        assert (match["track_t_start_ms"], match["track_t_end_ms"]) == (800, 2800)

        thumb = client.get("/api/v1/observations/thumbnail", params={"uid": match["uid"]})
        assert thumb.status_code == 200
        assert thumb.headers["content-type"] == "image/jpeg"
        assert thumb.content == b"scored"

        missing = client.get("/api/v1/observations/thumbnail", params={"uid": uids[2]})
        assert missing.status_code == 404


def test_demo_dashboard_requests_thumbnails_by_observation_uid() -> None:
    from ops import demo_server as demo

    html = demo._DASHBOARD_HTML
    assert "/api/v1/observations/thumbnail?uid=" in html
    assert "/api/demo/crop/" not in html
    assert not hasattr(demo.AnnotatedDemoHotPathPipeline, "get_crop_jpeg")
