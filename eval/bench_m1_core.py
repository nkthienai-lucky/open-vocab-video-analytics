"""Real-hardware M1 benchmark script for VectorGallery(dim=768), HotPath, and SQLite WAL."""

from __future__ import annotations

import json
import platform
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from cv_edge_sdk.ingest.motion_gate import MotionGateConfig
from cv_edge_sdk.ingest.opencv_source import OpenCvVideoSource
from cv_edge_sdk.reid.gallery import VectorGallery

from ov_analytics.adapters.protocols import SyntheticEmbeddingEncoder, SyntheticGrounder
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline.hot_path import HotPathPipeline
from ov_analytics.schemas import PipelineConfig


def _bench_gallery(n_entries: int, *, dim: int = 768, n_queries: int = 50) -> dict[str, object]:
    rng = np.random.default_rng(1234 + n_entries)
    py_gal = VectorGallery(dim=dim, max_entries=n_entries + 100, backend="python")
    rs_gal = VectorGallery(dim=dim, max_entries=n_entries + 100, backend="rust")

    vecs = rng.normal(size=(n_entries, dim)).astype(np.float32)
    for i in range(n_entries):
        uid = f"cam0:{i % 10}:{i}"
        gid = str(i % 10)
        py_gal.upsert(uid, gid, "cam0", "object", i * 40, i * 40, vecs[i], part_vis=(1.0, 1.0))
        rs_gal.upsert(uid, gid, "cam0", "object", i * 40, i * 40, vecs[i], part_vis=(1.0, 1.0))

    queries = rng.normal(size=(n_queries, dim)).astype(np.float32)

    t0 = time.perf_counter()
    py_hits = [py_gal.search(q, top_k=10, min_sim=-1.0, part_vis_q=(1.0, 1.0)) for q in queries]
    py_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    rs_hits = [rs_gal.search(q, top_k=10, min_sim=-1.0, part_vis_q=(1.0, 1.0)) for q in queries]
    rs_ms = (time.perf_counter() - t1) * 1000.0

    max_diff = 0.0
    for ph_list, rh_list in zip(py_hits, rs_hits, strict=True):
        assert len(ph_list) == len(rh_list) == 10
        for ph, rh in zip(ph_list, rh_list, strict=True):
            assert ph.uid == rh.uid
            max_diff = max(max_diff, abs(ph.sim - rh.sim))

    return {
        "entries": n_entries,
        "dim": dim,
        "queries": n_queries,
        "python_total_ms": round(py_ms, 3),
        "rust_total_ms": round(rs_ms, 3),
        "rust_per_query_ms": round(rs_ms / n_queries, 4),
        "speedup_x": round(py_ms / max(rs_ms, 1e-6), 2),
        "max_abs_diff": max_diff,
    }


def _bench_hot_path_and_sqlite(tmp_dir: Path) -> dict[str, object]:
    mp4_path = tmp_dir / "bench.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(mp4_path), fourcc, 24.0, (640, 360))
    assert writer.isOpened()
    try:
        for idx in range(60):
            frame = np.full((360, 640, 3), 25, dtype=np.uint8)
            step = min(idx, 30)
            frame[60:140, 40 + step * 8 : 110 + step * 8] = (10, 10, 240)
            frame[200:280, 450 - step * 8 : 520 - step * 8] = (240, 10, 10)
            writer.write(frame)
    finally:
        writer.release()

    cfg = PipelineConfig(
        cam_id="cam-bench",
        keyframe_interval=3,
        embedding_dim=768,
        motion_gate=MotionGateConfig(
            enabled=True,
            pixel_diff_threshold=12,
            min_changed_ratio=0.005,
            hold_frames=1,
            max_skip_frames=20,
        ),
    )
    index = SemanticVideoIndex(tmp_dir / "bench.db", embedding_dim=768, gallery_backend="auto")
    pipeline = HotPathPipeline(
        cfg,
        grounder=SyntheticGrounder(),
        encoder=SyntheticEmbeddingEncoder(dim=768),
        index=index,
        tracker_backend="auto",
        publish_jpeg=False,
    )
    t0 = time.perf_counter()
    with OpenCvVideoSource(mp4_path, cam_id="cam-bench") as src:
        summary = pipeline.run_source(src, ["red suitcase", "blue cart"])
    elapsed_sec = time.perf_counter() - t0
    index.close()

    # SQLite WAL 6x50 concurrent write stress
    wal_idx = SemanticVideoIndex(
        tmp_dir / "wal_stress.db", embedding_dim=768, gallery_backend="auto"
    )
    rng = np.random.default_rng(99)
    vecs = [rng.normal(size=(768,)).astype(np.float32) for _ in range(300)]

    def worker(tid: int) -> None:
        base = tid * 50
        for step in range(50):
            obs = base + step
            wal_idx.upsert_observation(
                track_id=tid + 1,
                cam_id="cam-wal",
                class_label="obj",
                frame_idx=obs,
                ts_ms=obs * 33,
                bbox_xyxy=(0.0, 0.0, 20.0, 20.0),
                conf=0.9,
                embedding=vecs[obs],
            )

    t_wal = time.perf_counter()
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker, range(6)))
    wal_ms = (time.perf_counter() - t_wal) * 1000.0
    journal_mode = wal_idx.query_journal_mode()
    rows = wal_idx.observation_count()
    wal_idx.close()

    return {
        "hot_path": {
            "frames_read": summary.frames_read,
            "keyframe_ground_calls": summary.keyframe_ground_calls,
            "motion_skips": summary.motion_skips,
            "embeddings_indexed": summary.embeddings_indexed,
            "fps": round(summary.frames_read / max(elapsed_sec, 1e-6), 2),
            "tracker_backend": pipeline.tracker_backend_name,
        },
        "sqlite_wal_stress": {
            "threads": 6,
            "tx_per_thread": 50,
            "journal_mode": journal_mode,
            "rows_written": rows,
            "elapsed_ms": round(wal_ms, 2),
        },
    }


def main() -> None:
    out_path = Path("docs/benchmarks/m1_core_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        payload = {
            "python_version": platform.python_version(),
            "machine": platform.machine(),
            "gallery_1k": _bench_gallery(1000),
            "gallery_10k": _bench_gallery(10000),
            "pipeline_and_wal": _bench_hot_path_and_sqlite(Path(tmp)),
        }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
