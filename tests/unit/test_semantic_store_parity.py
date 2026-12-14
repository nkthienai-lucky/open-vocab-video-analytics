"""Parity and concurrency tests for SemanticVideoIndex (VectorGallery dim=768 + SQLite WAL)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.index.semantic_store import SemanticVideoIndex, calibrated_sigmoid_score
from ov_analytics.schemas import NaturalLanguageQuery


def test_rust_vs_python_vector_gallery_dim768_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    idx_py = SemanticVideoIndex(
        tmp_path / "py.db",
        embedding_dim=768,
        gallery_backend="python",
    )
    idx_rs = SemanticVideoIndex(
        tmp_path / "rs.db",
        embedding_dim=768,
        gallery_backend="rust",
    )
    assert idx_py.gallery_backend_name == "python"
    assert idx_rs.gallery_backend_name == "rust"

    try:
        for i in range(60):
            vec = rng.normal(size=(768,)).astype(np.float32)
            for idx in (idx_py, idx_rs):
                idx.upsert_observation(
                    track_id=(i % 7) + 1,
                    cam_id=f"cam-{i % 2}",
                    class_label="red suitcase" if i % 2 == 0 else "blue forklift",
                    frame_idx=i,
                    ts_ms=i * 40,
                    bbox_xyxy=(10.0, 20.0, 60.0, 80.0),
                    conf=0.9,
                    embedding=vec,
                )

        q_vec = rng.normal(size=(768,)).astype(np.float32)
        q = NaturalLanguageQuery(query_text="red suitcase", top_k=15, min_calibrated_score=0.0)
        hits_py = idx_py.query(q, q_vec)
        hits_rs = idx_rs.query(q, q_vec)

        assert len(hits_py) == len(hits_rs) == 15
        for hp, hr in zip(hits_py, hits_rs, strict=True):
            assert hp.uid == hr.uid
            assert hp.track_id == hr.track_id
            assert abs(hp.raw_cosine - hr.raw_cosine) <= 1e-6
            assert abs(hp.calibrated_score - hr.calibrated_score) <= 1e-6
    finally:
        idx_py.close()
        idx_rs.close()


def test_semantic_index_sqlite_wal_and_rust_thread_safety(tmp_path: Path) -> None:
    db_file = tmp_path / "concurrent.db"
    idx = SemanticVideoIndex(db_file, embedding_dim=768, gallery_backend="auto")
    assert idx.query_journal_mode() == "wal"

    rng = np.random.default_rng(7)
    vectors = [rng.normal(size=(768,)).astype(np.float32) for _ in range(300)]

    def worker(tid: int) -> None:
        base = tid * 50
        for step in range(50):
            obs_idx = base + step
            idx.upsert_observation(
                track_id=tid + 1,
                cam_id="cam-0",
                class_label="forklift",
                frame_idx=obs_idx,
                ts_ms=obs_idx * 40,
                bbox_xyxy=(0.0, 0.0, 40.0, 40.0),
                conf=0.88,
                embedding=vectors[obs_idx],
            )
            if step % 10 == 0:
                q = NaturalLanguageQuery(query_text="forklift", top_k=5)
                _ = idx.query(q, vectors[obs_idx])

    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(worker, range(6)))

        assert len(idx) == 300
        assert idx.track_count() == 6
        assert idx.observation_count() == 300
    finally:
        idx.close()


def test_semantic_index_dim_mismatch_and_calibration(tmp_path: Path) -> None:
    idx = SemanticVideoIndex(tmp_path / "dim.db", embedding_dim=768, gallery_backend="python")
    try:
        bad = np.ones((512,), dtype=np.float32)
        with pytest.raises(AppError) as exc_info:
            idx.upsert_observation(
                track_id=1,
                cam_id="cam-0",
                class_label="bag",
                frame_idx=0,
                ts_ms=0,
                bbox_xyxy=(1.0, 1.0, 10.0, 10.0),
                conf=0.9,
                embedding=bad,
            )
        assert exc_info.value.code_str == "CV_QUERY_002"
        assert 0.0 <= calibrated_sigmoid_score(100.0) <= 1.0
        assert 0.0 <= calibrated_sigmoid_score(-100.0) <= 1.0
    finally:
        idx.close()
