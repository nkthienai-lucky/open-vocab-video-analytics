"""Persisted embeddings are only served to the encoder that produced them."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cv_edge_sdk.ingest.protocol import VideoFrame
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.runtime.live_hub import LiveFrameHub

from ov_analytics.api.app import ServiceState, _execute_query
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline import HotPathPipeline
from ov_analytics.schemas import (
    MotionGateConfig,
    NaturalLanguageQuery,
    OpenVocabDetection,
    PipelineConfig,
)


class _Log:
    def __init__(self) -> None:
        self.warnings: list[str] = []

    def warning(self, message: str, **_kw: Any) -> None:
        self.warnings.append(message)


def _vec() -> np.ndarray:
    out = np.zeros(8, dtype=np.float32)
    out[0] = 1.0
    return out


class _Encoder:
    dim = 8
    estimated_vram_mb = 0

    def __init__(self, model_id: str, revision: str | None = None) -> None:
        self.model_id = model_id
        self.revision = revision

    def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        return np.tile(_vec(), (len(crops), 1))

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        return np.tile(_vec(), (len(texts), 1))


def _open(path: Path, log: _Log | None = None) -> SemanticVideoIndex:
    return SemanticVideoIndex(
        path,
        embedding_dim=8,
        gallery_backend="python",
        logger=log,  # type: ignore[arg-type]
    )


def _write(path: Path, model: str | None, revision: str | None = None) -> str:
    idx = _open(path)
    try:
        if model is not None:
            idx.bind_encoder(model, revision)
        return idx.upsert_observation(
            track_id=1,
            cam_id="cam0",
            class_label="car",
            frame_idx=0,
            ts_ms=0,
            bbox_xyxy=(10.0, 10.0, 40.0, 40.0),
            conf=0.9,
            embedding=_vec(),
        )
    finally:
        idx.close()


def _served(idx: SemanticVideoIndex) -> set[str]:
    return {m.uid for m in idx.query(NaturalLanguageQuery(query_text="car", top_k=20), _vec())}


def test_rows_from_another_encoder_of_the_same_dim_are_not_served(tmp_path: Path) -> None:
    db = tmp_path / "model.sqlite3"
    uid = _write(db, "org/encoder-a")

    log = _Log()
    idx = _open(db, log)
    try:
        idx.bind_encoder("org/encoder-b")
        assert _served(idx) == set()
        assert len(log.warnings) == 1
        assert "org/encoder-a" in log.warnings[0] and "org/encoder-b" in log.warnings[0]
    finally:
        idx.close()

    idx = _open(db)
    try:
        idx.bind_encoder("org/encoder-a")
        assert _served(idx) == {uid}
    finally:
        idx.close()


def test_rows_from_another_revision_are_not_served(tmp_path: Path) -> None:
    db = tmp_path / "revision.sqlite3"
    uid = _write(db, "org/encoder-a", "rev1")

    idx = _open(db)
    try:
        idx.bind_encoder("org/encoder-a", "rev2")
        assert _served(idx) == set()
    finally:
        idx.close()

    idx = _open(db)
    try:
        # A revision that is not known yet does not contradict a stored one; learning it does.
        idx.bind_encoder("org/encoder-a")
        assert _served(idx) == {uid}
        idx.bind_encoder("org/encoder-a", "rev2")
        assert _served(idx) == set()
    finally:
        idx.close()


def test_rows_without_a_recorded_encoder_are_not_served_to_a_bound_index(tmp_path: Path) -> None:
    db = tmp_path / "unknown.sqlite3"
    _write(db, None)
    log = _Log()
    idx = _open(db, log)
    try:
        idx.bind_encoder("org/encoder-a")
        assert _served(idx) == set()
        assert len(log.warnings) == 1 and "unknown" in log.warnings[0]
    finally:
        idx.close()


def test_unbound_index_never_mixes_two_encoders(tmp_path: Path) -> None:
    db = tmp_path / "mixed.sqlite3"
    _write(db, "org/encoder-a")
    newest = _write(db, "org/encoder-b")
    log = _Log()
    idx = _open(db, log)
    try:
        assert _served(idx) == {newest}
        assert len(log.warnings) == 1
    finally:
        idx.close()


def test_binding_a_second_encoder_to_a_bound_index_is_rejected(tmp_path: Path) -> None:
    idx = _open(tmp_path / "rebind.sqlite3")
    try:
        idx.bind_encoder("org/encoder-a", "rev1")
        idx.bind_encoder("org/encoder-a", "rev1")
        with pytest.raises(AppError, match="CV_QUERY_002"):
            idx.bind_encoder("org/encoder-b")
        with pytest.raises(AppError, match="CV_QUERY_002"):
            idx.bind_encoder("org/encoder-a", "rev2")
    finally:
        idx.close()


class _OneBox:
    estimated_vram_mb = 0

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        _ = (frame_bgr, score_threshold)
        return [
            OpenVocabDetection(
                xyxy=(10.0, 10.0, 60.0, 60.0), conf=0.9, label=prompts[0], prompt_index=0
            )
        ]


@pytest.mark.parametrize("async_embedding", [False, True], ids=["sync-embed", "async-embed"])
def test_hot_path_stamps_rows_with_its_encoder(tmp_path: Path, async_embedding: bool) -> None:
    db = tmp_path / "pipeline.sqlite3"
    idx = _open(db)
    hp = HotPathPipeline(
        PipelineConfig(
            cam_id="cam0",
            embedding_dim=8,
            enable_cmc=False,
            motion_gate=MotionGateConfig(enabled=False),
            async_embedding=async_embedding,
        ),
        grounder=_OneBox(),
        encoder=_Encoder("org/encoder-a", "rev1"),
        index=idx,
        tracker_backend="python",
        publish_jpeg=False,
    )
    try:
        hp.process_frame(VideoFrame(0, 0, np.zeros((120, 160, 3), np.uint8), "cam0"), ["car"])
        assert hp.drain_async()
    finally:
        hp.close()
        idx.close()

    with sqlite3.connect(db) as conn:
        rows = conn.execute("SELECT encoder_model, encoder_revision FROM observations").fetchall()
    assert rows == [("org/encoder-a", "rev1")]


@pytest.mark.parametrize(("query_model", "expected"), [("org/encoder-b", 0), ("org/encoder-a", 1)])
def test_query_api_binds_the_text_encoder(tmp_path: Path, query_model: str, expected: int) -> None:
    db = tmp_path / "api.sqlite3"
    _write(db, "org/encoder-a")
    idx = _open(db)
    try:
        state = ServiceState(
            cam_id="cam0",
            index=idx,
            text_encoder=_Encoder(query_model),
            live_hub=LiveFrameHub(),
            manage_lifecycle=False,
        )
        resp = _execute_query(state, NaturalLanguageQuery(query_text="car"))
        assert len(resp.matches) == expected
    finally:
        idx.close()
