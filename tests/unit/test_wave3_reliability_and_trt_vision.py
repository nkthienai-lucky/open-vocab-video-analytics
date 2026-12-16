"""CPU-verifiable unit tests for Wave 3: 24/7 Edge Reliability & OWLv2 TRT Vision."""

from __future__ import annotations

import builtins
import json
import sys
import threading
import time
import types
from collections.abc import Iterator, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Self

import numpy as np
import pytest
from cv_edge_sdk.ingest.motion_gate import MotionGateConfig
from cv_edge_sdk.ingest.protocol import VideoFrame
from cv_edge_sdk.observability.errors import AppError
from fastapi.testclient import TestClient

from ov_analytics.adapters import (
    Owlv2Adapter,
    SyntheticEmbeddingEncoder,
    SyntheticGrounder,
    export_owlv2_vision_onnx,
)
from ov_analytics.api import ReadinessResponse, RtspStreamManager, ServiceState, create_app
from ov_analytics.errors import ov_error
from ov_analytics.index.semantic_store import ObservationBatchItem, SemanticVideoIndex
from ov_analytics.masks.rle import encode_mask_rle
from ov_analytics.pipeline import AsyncVlmWorker, HotPathPipeline
from ov_analytics.runtime import VramBudgetGovernor
from ov_analytics.schemas import (
    NaturalLanguageQuery,
    PipelineConfig,
    TrackMaskRecord,
    VlmVerificationOutput,
    VramBudgetConfig,
)


def _unit_vec(idx: int, dim: int = 8) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    return v


def test_rtsp_stream_manager_auto_reconnect_and_cancel(tmp_path: Path) -> None:
    class _FlakySource:
        cam_id = "cam-rec"
        width = 32
        height = 32
        fps = 25.0
        active_kind = "synthetic"

        def __init__(self) -> None:
            self.open_calls = 0
            self._reads_this_open = 0
            self.closed_calls = 0

        def open(self) -> None:
            self.open_calls += 1
            self._reads_this_open = 0
            if self.open_calls == 1:
                raise ov_error("CV_INGEST_001", "Temporary RTSP handshake failure")

        def read(self) -> VideoFrame | None:
            self._reads_this_open += 1
            idx = self.open_calls * 10 + self._reads_this_open
            frame_bgr = np.zeros((32, 32, 3), dtype=np.uint8)
            frame_bgr[4:16, 4:16] = 200
            if self.open_calls == 2 and self._reads_this_open == 2:
                raise RuntimeError("Transient socket read timeout")
            if self.open_calls == 3 and self._reads_this_open == 2:
                return None  # EOF triggers reconnect
            return VideoFrame(frame_idx=idx, ts_ms=idx * 40, frame_bgr=frame_bgr, cam_id="cam-rec")

        def __iter__(self) -> Iterator[VideoFrame]:
            return iter(())

        def close(self) -> None:
            self.closed_calls += 1

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

    cfg = PipelineConfig(
        cam_id="cam-rec",
        embedding_dim=768,
        motion_gate=MotionGateConfig(enabled=False),
    )
    index = SemanticVideoIndex(tmp_path / "rec.db", embedding_dim=768, gallery_backend="python")
    pipe = HotPathPipeline(
        cfg,
        grounder=SyntheticGrounder(),
        encoder=SyntheticEmbeddingEncoder(dim=768),
        index=index,
        tracker_backend="python",
        publish_jpeg=False,
    )
    reset_calls = {"n": 0}
    orig_reset = pipe.reset_tracking

    def _spy_reset() -> None:
        reset_calls["n"] += 1
        orig_reset()

    pipe.reset_tracking = _spy_reset  # type: ignore[method-assign]

    src = _FlakySource()
    mgr = RtspStreamManager(
        src,
        pipe,
        prompts=["box"],
        max_frames=3,
        auto_reconnect=True,
        max_reconnect_attempts=5,
        reconnect_initial_backoff_sec=0.01,
        reconnect_max_backoff_sec=0.04,
    )
    try:
        mgr.start()
        deadline = time.monotonic() + 5.0
        while mgr.is_running and time.monotonic() < deadline:
            time.sleep(0.01)
        st = mgr.status()
        assert st["running"] is False
        assert st["frames_processed"] == 3
        assert st["reconnect_count"] == 3
        assert st["reconnecting"] is False
        assert reset_calls["n"] == 2
    finally:
        mgr.stop()
        index.close()

    # Instant stop cancellation during long exponential backoff wait.
    class _AlwaysFailSource(_FlakySource):
        def open(self) -> None:
            self.open_calls += 1
            raise ov_error("CV_INGEST_001", "Camera offline")

    index2 = SemanticVideoIndex(tmp_path / "rec2.db", embedding_dim=768, gallery_backend="python")
    pipe2 = HotPathPipeline(
        cfg,
        grounder=SyntheticGrounder(),
        encoder=SyntheticEmbeddingEncoder(dim=768),
        index=index2,
        tracker_backend="python",
        publish_jpeg=False,
    )
    mgr2 = RtspStreamManager(
        _AlwaysFailSource(),
        pipe2,
        auto_reconnect=True,
        reconnect_initial_backoff_sec=5.0,
        reconnect_max_backoff_sec=10.0,
    )
    try:
        mgr2.start()
        deadline = time.monotonic() + 2.0
        while mgr2.status()["reconnect_count"] < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        t0 = time.monotonic()
        mgr2.stop(timeout_sec=2.0)
        assert time.monotonic() - t0 < 1.0
        assert not mgr2.is_running
    finally:
        index2.close()

    # Extended outage (>1024 attempts) backoff never overflows; max_reconnect_attempts caps retries.
    mgr_cap = RtspStreamManager(
        _AlwaysFailSource(),
        pipe,
        auto_reconnect=True,
        max_reconnect_attempts=2,
        reconnect_initial_backoff_sec=0.01,
        reconnect_max_backoff_sec=0.05,
    )
    assert mgr_cap._compute_reconnect_delay_sec(1500) == pytest.approx(0.05)
    mgr_cap.start()
    deadline = time.monotonic() + 2.0
    while mgr_cap.is_running and time.monotonic() < deadline:
        time.sleep(0.01)
    cap_st = mgr_cap.status()
    assert cap_st["reconnect_count"] == 2
    assert cap_st["reconnecting"] is False
    assert cap_st["consecutive_errors"] >= 3

    # Validation guards for reconnect arguments & ReadinessResponse export.
    assert ReadinessResponse.__name__ == "ReadinessResponse"
    with pytest.raises(ValueError):
        RtspStreamManager(_FlakySource(), pipe, max_reconnect_attempts=0)
    with pytest.raises(ValueError):
        RtspStreamManager(_FlakySource(), pipe, reconnect_initial_backoff_sec=0.0)
    with pytest.raises(ValueError):
        RtspStreamManager(
            _FlakySource(),
            pipe,
            reconnect_initial_backoff_sec=2.0,
            reconnect_max_backoff_sec=1.0,
        )


def test_semantic_store_retention_pruning_and_wal_checkpoint(tmp_path: Path) -> None:
    db_path = tmp_path / "retention.sqlite3"
    idx = SemanticVideoIndex(
        db_path,
        embedding_dim=8,
        gallery_backend="python",
        retention_max_observations=4,
    )
    try:
        # Auto-retention caps observation rows and syncs VectorGallery when > 4.
        for fidx in range(6):
            idx.upsert_observation(
                track_id=1 if fidx < 3 else 2,
                cam_id="cam0",
                class_label="car",
                frame_idx=fidx,
                ts_ms=(fidx + 1) * 100,
                bbox_xyxy=(10.0, 10.0, 40.0, 40.0),
                conf=0.9,
                embedding=_unit_vec(0),
            )
        assert idx.observation_count() == 4
        assert len(idx) == 4
        # Track 1 had ts_ms 100..300 (oldest 2 deleted: 100, 200; 300 survives).
        assert idx.track_count() == 2

        mask_rle = encode_mask_rle(np.ones((4, 4), dtype=np.uint8))
        idx.record_mask_event(
            event_id="m-old",
            cam_id="cam0",
            record=TrackMaskRecord(
                track_id=1, frame_idx=0, ts_ms=150, class_label="car", mask_rle=mask_rle
            ),
        )
        idx.record_mask_event(
            event_id="m-new",
            cam_id="cam0",
            record=TrackMaskRecord(
                track_id=2, frame_idx=5, ts_ms=600, class_label="car", mask_rle=mask_rle
            ),
        )
        idx.record_vlm_verification(
            output=VlmVerificationOutput(
                event_id="v-old", verified=True, confidence=0.9, reasoning="old"
            ),
            created_ts_ms=200,
        )
        idx.record_vlm_verification(
            output=VlmVerificationOutput(
                event_id="v-new", verified=True, confidence=0.9, reasoning="new"
            ),
            created_ts_ms=600,
        )

        # Prune strictly older than ts_ms=400 with WAL truncate checkpoint.
        pruned = idx.prune_older_than(400, checkpoint_wal=True)
        assert pruned["observations"] == 1  # ts=300 removed; 400, 500, 600 remain
        assert pruned["gallery"] == 1
        assert pruned["tracks"] == 1  # Track 1 became orphaned and pruned; Track 2 survives
        assert pruned["mask_events"] == 1
        assert pruned["vlm_verifications"] == 1
        assert idx.observation_count() == 3
        assert idx.track_count() == 1
        assert idx.mask_event_count() == 1
        assert idx.vlm_verification_count() == 1

        hits = idx.query(NaturalLanguageQuery(query_text="car", top_k=10), _unit_vec(0))
        assert [h.t_start_ms for h in hits] == [400, 500, 600]

        # Batch insert exceeding retention_max_observations + mixed tiny norm fails atomically.
        bad_batch = [
            ObservationBatchItem(
                track_id=10,
                cam_id="cam0",
                class_label="van",
                frame_idx=20,
                ts_ms=2000,
                bbox_xyxy=(1.0, 1.0, 20.0, 20.0),
                conf=0.9,
                embedding=_unit_vec(1),
            ),
            ObservationBatchItem(
                track_id=11,
                cam_id="cam0",
                class_label="van",
                frame_idx=21,
                ts_ms=2100,
                bbox_xyxy=(1.0, 1.0, 20.0, 20.0),
                conf=0.9,
                embedding=_unit_vec(1) * 1e-9,  # rejected before SQLite or gallery mutation
            ),
        ]
        with pytest.raises(AppError) as exc_norm:
            idx.upsert_observations_batch(bad_batch)
        assert exc_norm.value.code_str == "CV_QUERY_002"
        assert idx.observation_count() == 3
        assert len(idx) == 3

        big_batch = [
            ObservationBatchItem(
                track_id=20 + i,
                cam_id="cam0",
                class_label="van",
                frame_idx=30 + i,
                ts_ms=3000 + i * 100,
                bbox_xyxy=(1.0, 1.0, 20.0, 20.0),
                conf=0.9,
                embedding=_unit_vec(2),
            )
            for i in range(6)
        ]
        idx.upsert_observations_batch(big_batch)
        assert idx.observation_count() == 4
        assert len(idx) == 4
    finally:
        idx.close()


def test_async_vlm_worker_drop_oldest_interruptible_stop_and_stats() -> None:
    gate = threading.Event()
    started_first = threading.Event()

    class _BlockingVlm:
        def verify_event(
            self,
            event_id: str,
            frames_bgr: Sequence[np.ndarray],
            question: str,
        ) -> VlmVerificationOutput:
            if event_id == "ev-1":
                started_first.set()
                gate.wait(timeout=3.0)
            return VlmVerificationOutput(
                event_id=event_id,
                verified=True,
                confidence=0.91,
                reasoning=f"checked {event_id}",
            )

    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    with AsyncVlmWorker(_BlockingVlm(), max_queue_size=1, overflow_policy="drop_oldest") as worker:
        f1 = worker.submit("ev-1", [frame], "q1")
        assert started_first.wait(timeout=2.0)

        # Queue size is 1: ev-2 enters queue, then ev-3 drops stale ev-2 and keeps ev-3.
        f2 = worker.submit("ev-2", [frame], "q2")
        f3 = worker.submit("ev-3", [frame], "q3")
        with pytest.raises(AppError) as exc_stale:
            f2.result(timeout=1.0)
        assert exc_stale.value.code_str == "CV_VLM_002"

        gate.set()
        assert f1.result(timeout=2.0).event_id == "ev-1"
        assert f3.result(timeout=2.0).event_id == "ev-3"

        st = worker.stats()
        assert st["running"] is True
        assert st["overflow_policy"] == "drop_oldest"
        assert st["dropped"] == 1
        assert st["completed"] == 2
        worker._queue.join()
        assert worker._queue.unfinished_tasks == 0

    # reject policy fails newest enqueue without evicting queued task; retry recovers cleanly.
    flaky_attempts = {"n": 0}
    hold_started = threading.Event()
    flaky_gate = threading.Event()

    class _RejectAndRecoverVlm:
        def verify_event(
            self,
            event_id: str,
            frames_bgr: Sequence[np.ndarray],
            question: str,
        ) -> VlmVerificationOutput:
            if event_id == "ev-hold":
                hold_started.set()
                flaky_gate.wait(timeout=2.0)
                return VlmVerificationOutput(
                    event_id=event_id, verified=True, confidence=0.9, reasoning="held"
                )
            flaky_attempts["n"] += 1
            if flaky_attempts["n"] == 1:
                raise ov_error("CV_VRAM_001", "Transient VRAM hold")
            return VlmVerificationOutput(
                event_id=event_id, verified=True, confidence=0.9, reasoning="recovered"
            )

    with AsyncVlmWorker(
        _RejectAndRecoverVlm(),
        max_queue_size=1,
        overflow_policy="reject",
        vram_retry_attempts=1,
        vram_retry_delay_sec=0.01,
    ) as w_rej:
        fh = w_rej.submit("ev-hold", [frame], "q")
        assert hold_started.wait(timeout=2.0)
        fq = w_rej.submit("ev-queued", [frame], "q")
        with pytest.raises(AppError) as exc_rej:
            w_rej.submit("ev-overflow", [frame], "q")
        assert exc_rej.value.code_str == "CV_VLM_002"
        flaky_gate.set()
        assert fh.result(timeout=2.0).verified is True
        assert fq.result(timeout=2.0).verified is True

    # Stop wakes _verify_with_vram_retry immediately without waiting full retry delay.
    class _AlwaysVramBusyVlm:
        def verify_event(
            self,
            event_id: str,
            frames_bgr: Sequence[np.ndarray],
            question: str,
        ) -> VlmVerificationOutput:
            raise ov_error("CV_VRAM_001", "VRAM busy")

    worker_retry = AsyncVlmWorker(
        _AlwaysVramBusyVlm(),
        vram_retry_attempts=3,
        vram_retry_delay_sec=5.0,
    )
    worker_retry.start()
    fut = worker_retry.submit("ev-wait", [frame], "q")
    time.sleep(0.05)
    t0 = time.monotonic()
    worker_retry.stop(timeout_sec=2.0)
    assert time.monotonic() - t0 < 1.0
    with pytest.raises(AppError) as exc_stopped:
        fut.result(timeout=1.0)
    assert exc_stopped.value.code_str == "CV_VLM_002"


def test_readyz_endpoint_reflects_stream_vlm_and_vram_health(tmp_path: Path) -> None:
    class _ManualProbe:
        def __init__(self, mb: int) -> None:
            self.mb = mb

        def used_vram_mb(self) -> int:
            return self.mb

        def total_vram_mb(self) -> int:
            return 8151

    pause = threading.Event()
    parked = threading.Event()

    class _LoopSource:
        cam_id = "cam-rz"
        width = 16
        height = 16
        fps = 25.0
        active_kind = "synthetic"

        def open(self) -> None:
            return None

        def read(self) -> VideoFrame | None:
            while pause.is_set():
                parked.set()
                time.sleep(0.005)
            time.sleep(0.02)
            return VideoFrame(
                frame_idx=0,
                ts_ms=0,
                frame_bgr=np.zeros((16, 16, 3), dtype=np.uint8),
                cam_id="cam-rz",
            )

        def __iter__(self) -> Iterator[VideoFrame]:
            return iter(())

        def close(self) -> None:
            return None

        def __enter__(self) -> _LoopSource:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    class _OkVlm:
        def verify_event(
            self,
            event_id: str,
            frames_bgr: Sequence[np.ndarray],
            question: str,
        ) -> VlmVerificationOutput:
            return VlmVerificationOutput(
                event_id=event_id, verified=True, confidence=0.9, reasoning="ok"
            )

    cfg = PipelineConfig(
        cam_id="cam-rz",
        embedding_dim=768,
        motion_gate=MotionGateConfig(enabled=False),
    )
    index = SemanticVideoIndex(tmp_path / "rz.db", embedding_dim=768, gallery_backend="python")
    probe = _ManualProbe(2000)
    gov = VramBudgetGovernor(
        VramBudgetConfig(physical_vram_mb=8151, driver_safety_margin_mb=512, hard_ceiling_mb=6656),
        probe=probe,
    )
    pipe = HotPathPipeline(
        cfg,
        grounder=SyntheticGrounder(),
        encoder=SyntheticEmbeddingEncoder(dim=768),
        index=index,
        governor=gov,
        tracker_backend="python",
        publish_jpeg=False,
    )
    mgr = RtspStreamManager(_LoopSource(), pipe, prompts=["box"])
    vlm_worker = AsyncVlmWorker(_OkVlm(), index=index, overflow_policy="drop_oldest")
    state = ServiceState(
        cam_id="cam-rz",
        index=index,
        text_encoder=SyntheticEmbeddingEncoder(dim=768),
        live_hub=pipe.live_hub,
        stream_manager=mgr,
        vlm_worker=vlm_worker,
        governor=gov,
        probe=probe,
        manage_lifecycle=True,
    )
    app = create_app(state)
    with TestClient(app) as client:
        # Before stream & vlm start -> 503 not_ready
        r_down = client.get("/readyz")
        assert r_down.status_code == 503
        assert "stream_not_running" in r_down.json()["reasons"]
        assert "vlm_worker_not_running" in r_down.json()["reasons"]

        mgr.start()
        vlm_worker.start()
        deadline = time.monotonic() + 2.0
        while not mgr.is_running and time.monotonic() < deadline:
            time.sleep(0.01)

        r_ok = client.get("/readyz")
        assert r_ok.status_code == 200
        assert r_ok.json()["status"] == "ready"
        assert r_ok.json()["reasons"] == []

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        assert "text/plain" in r_metrics.headers["content-type"]
        body = r_metrics.text
        assert 'ov_stream_running{cam_id="cam-rz"} 1' in body
        assert 'ov_vlm_running{cam_id="cam-rz"} 1' in body
        assert 'ov_vram_used_mb{cam_id="cam-rz"} 2000' in body
        assert "# TYPE ov_index_observations gauge" in body

        # VRAM exceeding safe physical ceiling (8151 - 512 = 7639) -> 503
        probe.mb = 7900
        r_vram = client.get("/readyz")
        assert r_vram.status_code == 503
        assert any(r.startswith("vram_exceeded:") for r in r_vram.json()["reasons"])

        # Park the worker: every processed frame resets the health flags injected below.
        pause.set()
        assert parked.wait(timeout=5.0)

        # Reconnecting flag -> 503
        probe.mb = 2000
        with mgr._lock:
            mgr._reconnecting = True
        r_reconn = client.get("/readyz")
        assert r_reconn.status_code == 503
        assert "stream_reconnecting" in r_reconn.json()["reasons"]

        # stream_consecutive_errors -> 503
        with mgr._lock:
            mgr._reconnecting = False
            mgr._consecutive_errors = 2
        r_err = client.get("/readyz")
        assert r_err.status_code == 503
        assert "stream_consecutive_errors" in r_err.json()["reasons"]

        # service_shutting_down -> 503
        with mgr._lock:
            mgr._consecutive_errors = 0
        pause.clear()
        state._shutdown_event.set()
        r_shut = client.get("/readyz")
        assert r_shut.status_code == 503
        assert "service_shutting_down" in r_shut.json()["reasons"]

    # Optional stream_manager/vlm_worker None -> 200 ready cleanly + escaped Prometheus label.
    index_min = SemanticVideoIndex(
        tmp_path / "rz_min.db", embedding_dim=768, gallery_backend="python"
    )
    state_min = ServiceState(
        cam_id='cam-\\x-"min"\n0',
        index=index_min,
        text_encoder=SyntheticEmbeddingEncoder(dim=768),
        live_hub=pipe.live_hub,
    )
    with TestClient(create_app(state_min)) as min_client:
        r_min = min_client.get("/readyz")
        assert r_min.status_code == 200
        assert r_min.json()["status"] == "ready"
        r_min_m = min_client.get("/metrics")
        assert r_min_m.status_code == 200
        assert r'ov_index_tracks{cam_id="cam-\\x-\"min\"\n0"} 0' in r_min_m.text
        assert "ov_stream_running" not in r_min_m.text
        assert "ov_vlm_running" not in r_min_m.text
        assert "ov_vram_used_mb" not in r_min_m.text


def test_owlv2_onnx_export_and_vision_runner_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Mock torch, onnx, PIL, transformers without violating TID251.
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr)

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(self._arr.shape)

        @property
        def dtype(self) -> Any:
            return self._arr.dtype

        def detach(self) -> _FakeTensor:
            return self

        def float(self) -> _FakeTensor:
            return _FakeTensor(self._arr.astype(np.float32))

        def to(self, device: str = "cpu", *, dtype: Any = None) -> _FakeTensor:
            _ = device
            if dtype is not None and isinstance(dtype, np.dtype):
                return _FakeTensor(self._arr.astype(dtype))
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def reshape(self, *shape: int) -> _FakeTensor:
            return _FakeTensor(self._arr.reshape(*shape))

        def is_floating_point(self) -> bool:
            return bool(np.issubdtype(self._arr.dtype, np.floating))

        def __getitem__(self, item: Any) -> _FakeTensor:
            return _FakeTensor(self._arr[item])

        def __gt__(self, other: builtins.float) -> _FakeTensor:
            return _FakeTensor(self._arr > other)

    class _FakeBaseModule:
        def eval(self) -> _FakeBaseModule:
            return self

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self.forward(*args, **kwargs)  # type: ignore[attr-defined]

    class _FakeParam:
        def numel(self) -> int:
            return 42

    class _FakeOwlv2Model:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(vision_config=types.SimpleNamespace(image_size=960))
            self.owlv2 = types.SimpleNamespace(
                vision_model=types.SimpleNamespace(parameters=lambda: [_FakeParam()]),
                get_text_features=lambda **_kw: _FakeTensor(np.ones((1, 8), dtype=np.float32)),
            )

        def image_embedder(
            self, *, pixel_values: Any, interpolate_pos_encoding: bool = False
        ) -> _FakeTensor:
            _ = pixel_values, interpolate_pos_encoding
            return _FakeTensor(np.ones((1, 2, 2, 8), dtype=np.float32))

        def box_predictor(self, image_feats: Any, feature_map: Any, interp: bool) -> _FakeTensor:
            _ = image_feats, feature_map, interp
            return _FakeTensor(np.zeros((1, 4, 4), dtype=np.float32))

        def class_predictor(
            self, image_feats: Any, query_embeds: Any, query_mask: Any
        ) -> tuple[_FakeTensor, _FakeTensor]:
            _ = image_feats, query_embeds, query_mask
            logits = np.array([[[2.0]]], dtype=np.float32)
            return _FakeTensor(logits), _FakeTensor(logits)

        def to(self, _d: str = "cpu", **_kw: Any) -> _FakeOwlv2Model:
            return self

        def float(self) -> _FakeOwlv2Model:
            return self

        def eval(self) -> _FakeOwlv2Model:
            return self

    fake_torch = types.ModuleType("torch")
    fake_torch.nn = types.SimpleNamespace(Module=_FakeBaseModule)  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        reset_peak_memory_stats=lambda _d: None,
        max_memory_allocated=lambda _d: 0,
    )
    fake_torch.float32 = np.dtype(np.float32)  # type: ignore[attr-defined]
    fake_torch.tensor = lambda data, **_kw: _FakeTensor(np.asarray(data))  # type: ignore[attr-defined]
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)  # type: ignore[attr-defined]
    fake_torch.randn = lambda *s, **_kw: _FakeTensor(np.zeros(s, dtype=np.float32))  # type: ignore[attr-defined]
    fake_torch.reshape = lambda t, s: t.reshape(*s)  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: nullcontext()  # type: ignore[attr-defined]
    fake_torch.onnx = types.SimpleNamespace(  # type: ignore[attr-defined]
        export=lambda _m, _a, path, **_kw: Path(path).write_bytes(b"owlv2-onnx")
    )

    fake_onnx = types.ModuleType("onnx")
    fake_onnx.load_model = lambda p, **_kw: Path(p).read_bytes()  # type: ignore[attr-defined]
    fake_onnx.save_model = lambda data, p, **_kw: Path(p).write_bytes(data)  # type: ignore[attr-defined]

    class _FakeProc:
        def __call__(self, *, text: Any = None, images: Any = None, **_kw: Any) -> dict[str, Any]:
            if text is not None:
                return {"input_ids": _FakeTensor(np.array([[10, 11]], dtype=np.int64))}
            return {"pixel_values": _FakeTensor(np.ones((1, 3, 960, 960), dtype=np.float32))}

        def post_process_grounded_object_detection(
            self, *, outputs: Any, threshold: builtins.float, target_sizes: Any, text_labels: Any
        ) -> list[dict[str, Any]]:
            _ = outputs, threshold, target_sizes, text_labels
            return [
                {
                    "boxes": _FakeTensor(np.array([[10.0, 12.0, 60.0, 72.0]], dtype=np.float32)),
                    "scores": _FakeTensor(np.array([0.88], dtype=np.float32)),
                    "text_labels": ["person"],
                }
            ]

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForZeroShotObjectDetection = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *_a, **_kw: _FakeOwlv2Model()
    )
    fake_tf.AutoProcessor = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *_a, **_kw: _FakeProc()
    )
    fake_tf_owl = types.ModuleType("transformers.models.owlv2.modeling_owlv2")
    fake_tf_owl.Owlv2ObjectDetectionOutput = types.SimpleNamespace  # type: ignore[attr-defined]

    fake_img = types.ModuleType("PIL.Image")
    fake_img.fromarray = lambda arr: arr  # type: ignore[attr-defined]
    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = fake_img  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_torch.nn)
    monkeypatch.setitem(sys.modules, "onnx", fake_onnx)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "transformers.models.owlv2.modeling_owlv2", fake_tf_owl)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_img)

    # 1) Verify export_owlv2_vision_onnx validates bool imgsz_hw and interpolate_pos_encoding.
    with pytest.raises(ValueError):
        export_owlv2_vision_onnx(tmp_path / "bad.onnx", imgsz_hw=(True, 960))

    seen_interp: list[bool] = []
    orig_ie = _FakeOwlv2Model.image_embedder

    def _spy_ie(
        self: _FakeOwlv2Model, *, pixel_values: Any, interpolate_pos_encoding: bool = False
    ) -> _FakeTensor:
        seen_interp.append(interpolate_pos_encoding)
        return orig_ie(
            self, pixel_values=pixel_values, interpolate_pos_encoding=interpolate_pos_encoding
        )

    def _export_and_run(m: Any, args: Any, path: Any, **_kw: Any) -> None:
        m(args[0])
        Path(path).write_bytes(b"owlv2-onnx")

    monkeypatch.setattr(_FakeOwlv2Model, "image_embedder", _spy_ie)
    monkeypatch.setattr(fake_torch.onnx, "export", _export_and_run)

    onnx_out = export_owlv2_vision_onnx(tmp_path / "owlv2_vis.onnx", imgsz_hw=(768, 768))
    assert seen_interp == [True]
    meta = json.loads((onnx_out.parent / f"{onnx_out.name}.meta.json").read_text(encoding="utf-8"))
    assert meta["input_name"] == "pixel_values"
    assert meta["output_names"] == ["image_feats", "pred_boxes"]
    assert meta["imgsz_hw"] == [768, 768]

    # 2) Verify Owlv2Adapter delegates backbone + box prediction once per frame (even multi-chunk).
    class _SpyVisionRunner:
        backend_name = "trt_fp16"
        input_names = ("pixel_values",)
        output_names = ("image_feats", "pred_boxes")

        def __init__(self, *, missing_key: bool = False, dtype: Any = np.float16) -> None:
            self.calls: list[Mapping[str, np.ndarray]] = []
            self._missing_key = missing_key
            self._dtype = dtype

        def infer(
            self, inputs: Mapping[str, np.ndarray], *, check_finite: bool = True
        ) -> dict[str, np.ndarray]:
            _ = check_finite
            self.calls.append(inputs)
            if self._missing_key:
                return {"image_feats": np.ones((1, 4, 8), dtype=self._dtype)}
            return {
                "image_feats": np.ones((1, 4, 8), dtype=self._dtype),
                "pred_boxes": np.zeros((1, 4, 4), dtype=self._dtype),
            }

        def close(self) -> None:
            return None

    runner = _SpyVisionRunner(dtype=np.float16)
    adapter = Owlv2Adapter(device="cpu", max_prompts_per_call=1, vision_runner=runner)
    dets = adapter.ground(
        np.zeros((100, 120, 3), dtype=np.uint8),
        ["person", "car"],
        score_threshold=0.2,
    )
    assert len(runner.calls) == 1
    assert runner.calls[0]["pixel_values"].shape == (1, 3, 960, 960)
    assert len(dets) >= 1

    bad_runner = _SpyVisionRunner(missing_key=True)
    bad_adapter = Owlv2Adapter(device="cpu", vision_runner=bad_runner)
    with pytest.raises(AppError) as exc_missing:
        bad_adapter.ground(np.zeros((100, 120, 3), dtype=np.uint8), ["person"])
    assert exc_missing.value.code_str == "CV_MODEL_002"
