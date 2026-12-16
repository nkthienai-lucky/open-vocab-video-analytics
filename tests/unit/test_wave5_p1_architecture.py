"""CPU unit tests for Wave 5 P1 upgrades."""

from __future__ import annotations

import sys
import time
import types
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cv_edge_sdk.ingest import FFmpegNvdecSource, OpenCvVideoSource
from cv_edge_sdk.ingest.protocol import VideoFrame
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from cv_edge_sdk.tracking.types import TrackOutput
from fastapi.testclient import TestClient

from ov_analytics.adapters.owlv2 import Owlv2Adapter, _preprocess_owlv2_bgr_to_nchw
from ov_analytics.adapters.smolvlm2 import SmolVLM2Adapter
from ov_analytics.api import RtspStreamManager, ServiceState, create_app
from ov_analytics.index.semantic_store import ObservationBatchItem, SemanticVideoIndex
from ov_analytics.pipeline.async_vlm_worker import AsyncVlmWorker
from ov_analytics.pipeline.hot_path import HotPathPipeline
from ov_analytics.pipeline.reid_recovery import AppearanceReIdLinker
from ov_analytics.runtime import NullGpuProbe, VramBudgetGovernor, create_video_source
from ov_analytics.schemas import NaturalLanguageQuery, PipelineConfig, UnifiedTrackerConfig


def test_owlv2_fast_opencv_preprocess_and_ground_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify geometry + CLIP normalization directly.
    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    bgr[:, :, 2] = 255  # Pure red in BGR -> R=255 in top half after square pad
    nchw = _preprocess_owlv2_bgr_to_nchw(bgr, size_hw=(320, 320))
    assert nchw.shape == (1, 3, 320, 320)
    assert nchw.dtype == np.float32
    assert nchw.flags["C_CONTIGUOUS"]
    # Bottom half was padded with 128 -> distinct from top-half red region.
    assert nchw[0, 0, 10, 10] > nchw[0, 0, 260, 10]

    calls: dict[str, int] = {"text": 0, "pil": 0, "gpu": 0}

    class _T:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr)

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(int(d) for d in self.arr.shape)

        def to(self, *_a: Any, **_kw: Any) -> _T:
            return self

        def reshape(self, *s: int) -> _T:
            return _T(self.arr.reshape(s))

        def norm(self, dim: int = -1, keepdim: bool = False) -> _T:
            return _T(np.linalg.norm(self.arr, axis=dim, keepdims=keepdim))

        def clamp(self, min: float = 1e-6) -> _T:  # noqa: A002
            return _T(np.maximum(self.arr, min))

        def mean(self, dim: int = -1) -> _T:
            return _T(np.mean(self.arr, axis=dim))

        def __truediv__(self, other: _T) -> _T:
            return _T(self.arr / other.arr)

        def __mul__(self, other: _T) -> _T:
            return _T(self.arr * other.arr)

        def __gt__(self, other: int) -> _T:
            return _T(self.arr > other)

        def __getitem__(self, idx: object) -> _T:
            return _T(self.arr[idx])

        def is_floating_point(self) -> bool:
            return True

        def detach(self) -> _T:
            return self

        def float(self) -> _T:
            return self

        def cpu(self) -> _T:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

    class _FakeTorch:
        float32 = np.float32
        bfloat16 = np.float32
        float16 = np.float16
        inference_mode = nullcontext

        class cuda:  # noqa: N801
            @staticmethod
            def is_available() -> bool:
                return False

            @staticmethod
            def empty_cache() -> None:
                return None

        @staticmethod
        def tensor(v: Any, device: str = "cpu") -> _T:
            _ = device
            return _T(np.asarray(v))

        @staticmethod
        def from_numpy(a: np.ndarray) -> _T:
            return _T(a)

        @staticmethod
        def reshape(t: _T, s: tuple[int, ...]) -> _T:
            return t.reshape(*s)

    class _FakeModel:
        class _Inner:
            def get_text_features(self, *, input_ids: _T, **_kw: Any) -> _T:
                calls["text"] += 1
                n = input_ids.shape[0]
                return _T(np.ones((n, 8), dtype=np.float32))

        def __init__(self) -> None:
            self.owlv2 = self._Inner()

        def to(self, *_a: Any, **_kw: Any) -> _FakeModel:
            return self

        def eval(self) -> None:
            return None

        def class_predictor(self, image_feats: _T, q_embeds: _T, _mask: _T) -> tuple[_T, None]:
            return _T(np.ones((image_feats.shape[0], 4, q_embeds.shape[1]), dtype=np.float32)), None

    class _FastProc:
        image_processor = types.SimpleNamespace(size={"height": 320, "width": 320})

        def __call__(self, *, text: Any = None, images: Any = None, **_kw: Any) -> dict[str, Any]:
            if images is not None:
                calls["pil"] += 1
            prompts = text[0]
            return {"input_ids": _T(np.ones((len(prompts), 4), dtype=np.int64))}

        @staticmethod
        def post_process_grounded_object_detection(
            *, outputs: Any, **_kw: Any
        ) -> list[dict[str, Any]]:
            q = outputs.logits.shape[-1]
            boxes = [[10.0 + i * 50.0, 10.0, 40.0 + i * 50.0, 40.0] for i in range(q)]
            return [
                {
                    "boxes": _T(np.array(boxes, dtype=np.float32)),
                    "scores": _T(np.array([0.85] * q, dtype=np.float32)),
                    "text_labels": list(range(q)),
                }
            ]

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForZeroShotObjectDetection = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *_a, **_kw: _FakeModel()
    )
    fake_tf.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FastProc())  # type: ignore[attr-defined]
    fake_owl = types.ModuleType("transformers.models.owlv2.modeling_owlv2")
    fake_owl.Owlv2ObjectDetectionOutput = types.SimpleNamespace  # type: ignore[attr-defined]

    def _boom_fromarray(_arr: Any) -> Any:
        calls["pil"] += 1
        raise AssertionError("PIL.Image.fromarray must not run when use_fast_preprocess=True")

    fake_img = types.ModuleType("PIL.Image")
    fake_img.fromarray = _boom_fromarray  # type: ignore[attr-defined]
    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = fake_img  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "transformers.models.owlv2.modeling_owlv2", fake_owl)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_img)

    class _Runner:
        backend_name = "trt_fp16"
        input_names = ("pixel_values",)
        output_names = ("image_feats", "pred_boxes")

        def infer_gpu_tensors(self, inputs: dict[str, Any]) -> dict[str, Any]:
            calls["gpu"] += 1
            assert inputs["pixel_values"].shape == (1, 3, 320, 320)
            return {
                "image_feats": _T(np.ones((1, 4, 8), dtype=np.float32)),
                "pred_boxes": _T(np.zeros((1, 4, 4), dtype=np.float32)),
            }

        def infer(self, _inputs: Any, *, check_finite: bool = True) -> dict[str, np.ndarray]:
            _ = check_finite
            raise AssertionError("unexpected infer() call")

        def close(self) -> None:
            return None

    adapter = Owlv2Adapter(device="cpu", vision_runner=_Runner(), use_fast_preprocess=True)
    assert adapter.ground_batch([], ["car"]) == []
    with pytest.raises(AppError) as bad_f:
        adapter.ground_batch([np.zeros((0, 10, 3), dtype=np.uint8)], ["car"])
    assert bad_f.value.code_str == "CV_GROUND_003"

    batch_out = adapter.ground_batch(
        [np.zeros((100, 120, 3), dtype=np.uint8), np.zeros((100, 120, 3), dtype=np.uint8)],
        ["car", "bus"],
    )
    assert len(batch_out) == 2
    assert all(len(dets) == 2 for dets in batch_out)
    assert calls["pil"] == 0
    assert calls["gpu"] == 2
    assert calls["text"] == 1  # Cached text features reused across the batch!


def test_ingest_factory_and_async_capture_drops_stale_frames(tmp_path: Path) -> None:
    s_nv = create_video_source(tmp_path / "a.mp4", cam_id="c1", prefer_nvdec=True)
    s_cv = create_video_source(tmp_path / "a.mp4", cam_id="c1", prefer_nvdec=False)
    assert isinstance(s_nv, FFmpegNvdecSource)
    assert isinstance(s_cv, OpenCvVideoSource)

    class _FastSource:
        def __init__(self, total: int = 8) -> None:
            self._total = total
            self._idx = 0
            self.opened = 0
            self.closed = 0

        def open(self) -> None:
            self.opened += 1

        def read(self) -> VideoFrame | None:
            if self._idx >= self._total:
                return None
            i = self._idx
            self._idx += 1
            time.sleep(0.002)
            return VideoFrame(
                frame_idx=i,
                ts_ms=i * 10,
                frame_bgr=np.full((48, 64, 3), (i * 25) % 255, dtype=np.uint8),
                cam_id="c-async",
            )

        def close(self) -> None:
            self.closed += 1

    class _SlowPipeline:
        def __init__(self, inner: HotPathPipeline) -> None:
            self.config = inner.config
            self.live_hub = inner.live_hub
            self.index = inner.index
            self._inner = inner

        def reset_tracking(self) -> None:
            self._inner.reset_tracking()

        def process_frame(
            self, frame: VideoFrame, prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> Any:
            time.sleep(0.025)
            return self._inner.process_frame(frame, prompts, score_threshold=score_threshold)

    class _ZeroGrounder:
        def ground(self, *_a: Any, **_kw: Any) -> list[Any]:
            return []

    class _ZeroEnc:
        dim = 8

        def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
            return np.zeros((len(crops), 8), dtype=np.float32)

        def encode_text(self, texts: Sequence[str]) -> np.ndarray:
            return np.ones((len(texts), 8), dtype=np.float32)

    idx = SemanticVideoIndex(tmp_path / "async.sqlite3", embedding_dim=8, gallery_backend="python")
    hub = LiveFrameHub()
    inner_hp = HotPathPipeline(
        PipelineConfig(cam_id="c-async", embedding_dim=8, tracker=UnifiedTrackerConfig()),
        grounder=_ZeroGrounder(),
        encoder=_ZeroEnc(),
        index=idx,
        live_hub=hub,
        tracker_backend="python",
        publish_jpeg=False,
    )
    src = _FastSource(total=12)
    mgr = RtspStreamManager(
        src,  # type: ignore[arg-type]
        _SlowPipeline(inner_hp),  # type: ignore[arg-type]
        prompts=["car"],
        async_capture=True,
    )
    state = ServiceState(
        cam_id="c-async",
        index=idx,
        text_encoder=_ZeroEnc(),
        live_hub=hub,
        stream_manager=mgr,
        governor=VramBudgetGovernor(probe=NullGpuProbe()),
        probe=NullGpuProbe(),
        manage_lifecycle=False,
    )
    app = create_app(state)
    try:
        with TestClient(app) as client:
            mgr.start()
            deadline = time.monotonic() + 3.0
            while mgr.is_running and time.monotonic() < deadline:
                time.sleep(0.02)
            assert src.opened == 1
            assert src.closed == 1
            st = client.get("/api/v1/stream/status").json()
            assert st["capture_dropped_frames"] >= 1
            assert st["frames_processed"] < 12
            assert "ov_stream_capture_dropped_total" in client.get("/metrics").text
    finally:
        idx.close()


def test_reid_velocity_projection_hybrid_boost_wal_checkpoint_and_vlm_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. Re-ID velocity projection matches moving track beyond static radius
    linker = AppearanceReIdLinker(
        cos_threshold=0.78,
        max_gap_frames=10,
        max_center_dist_ratio=0.18,
    )
    emb = np.zeros(8, dtype=np.float32)
    emb[0] = 1.0
    # Track moves +60 px/frame across frames 0..2 on 1000x500 canvas (max_dist ~201px).
    for fidx in range(3):
        x = 50.0 + fidx * 60.0
        linker.resolve_and_update(
            [
                TrackOutput(
                    track_id=1,
                    xyxy=(x, 100.0, x + 80.0, 200.0),
                    conf=0.9,
                    class_id=0,
                    age_frames=fidx + 1,
                    time_since_update=0,
                    hits=fidx + 1,
                    foot_xy=(x + 40.0, 200.0),
                    is_occluded=False,
                )
            ],
            np.stack([emb]),
            frame_idx=fidx,
            frame_wh=(1000, 500),
        )
    # Gap for frames 3..6, reappears at x=50 + 7*60 = 470 (static delta = 300px > 201px,
    # projected = 170 + 5*60 = 470 -> proj_dist ~ 0px < 201px!).
    linker.resolve_and_update(
        [], np.empty((0, 8), dtype=np.float32), frame_idx=3, frame_wh=(1000, 500)
    )
    rec = linker.resolve_and_update(
        [
            TrackOutput(
                track_id=77,
                xyxy=(470.0, 100.0, 550.0, 200.0),
                conf=0.9,
                class_id=0,
                age_frames=1,
                time_since_update=0,
                hits=1,
                foot_xy=(510.0, 200.0),
                is_occluded=False,
            )
        ],
        np.stack([emb]),
        frame_idx=7,
        frame_wh=(1000, 500),
    )
    assert [t.track_id for t in rec] == [1]

    # 2. Hybrid lexical boost & WAL checkpoint interval
    idx = SemanticVideoIndex(
        tmp_path / "hyb.sqlite3",
        embedding_dim=8,
        gallery_backend="python",
        lexical_boost=0.10,
        wal_checkpoint_interval=2,
    )
    try:
        wal_calls = {"n": 0}
        orig_exec = idx._db.execute

        def _spy_exec(sql: str, params: Any = ()) -> Any:
            if "wal_checkpoint(PASSIVE)" in sql:
                wal_calls["n"] += 1
            return orig_exec(sql, params)

        monkeypatch.setattr(idx._db, "execute", _spy_exec)

        e_car = np.zeros(8, dtype=np.float32)
        e_car[0] = 0.6
        e_car[1] = 0.8
        e_bus = np.zeros(8, dtype=np.float32)
        e_bus[0] = 0.61
        e_bus[1] = 0.79
        idx.upsert_observations_batch(
            [
                ObservationBatchItem(
                    track_id=1,
                    cam_id="c0",
                    class_label="car",
                    frame_idx=0,
                    ts_ms=10,
                    bbox_xyxy=(1.0, 1.0, 10.0, 10.0),
                    conf=0.9,
                    embedding=e_car,
                )
            ]
        )
        idx.upsert_observations_batch(
            [
                ObservationBatchItem(
                    track_id=2,
                    cam_id="c0",
                    class_label="cartoon",
                    frame_idx=1,
                    ts_ms=20,
                    bbox_xyxy=(1.0, 1.0, 10.0, 10.0),
                    conf=0.9,
                    embedding=e_bus,
                )
            ]
        )
        assert wal_calls["n"] == 1
        q_emb = np.zeros(8, dtype=np.float32)
        q_emb[0] = 0.6
        q_emb[1] = 0.8
        hits = idx.query(NaturalLanguageQuery(query_text="red car", top_k=5), q_emb)
        # "car" matches word boundary and leaps above "cartoon" despite lower cosine.
        assert hits[0].class_label == "car"
    finally:
        idx.close()

    # 3. SmolVLM2 & AsyncVlmWorker separate load vs infer telemetry
    class _SplitVlm:
        def __init__(self) -> None:
            self.last_load_ms = 1234.5
            self.last_infer_ms = 42.5

        def load(self) -> None:
            return None

        def unload(self) -> None:
            return None

        def verify_event(
            self, event_id: str, frames_bgr: Sequence[np.ndarray], question: str
        ) -> Any:
            _ = (frames_bgr, question)
            from ov_analytics.schemas import VlmVerificationOutput

            return VlmVerificationOutput(
                event_id=event_id, verified=True, confidence=0.9, reasoning="ok"
            )

    w = AsyncVlmWorker(_SplitVlm())
    w.start()
    try:
        w.submit("e-split", [np.zeros((16, 16, 3), dtype=np.uint8)], "car?").result(timeout=2.0)
        st = w.stats()
        assert st["mean_infer_latency_ms"] == pytest.approx(42.5)
        assert st["last_load_ms"] == pytest.approx(1234.5)
    finally:
        w.stop()

    vlm_real = SmolVLM2Adapter(device="cpu", quantization="fp32")
    assert vlm_real.last_load_ms == 0.0
    assert vlm_real.last_infer_ms == 0.0


def test_wave5_pr16_review_regressions(tmp_path: Path) -> None:
    """Cover PR #16 review fixes: async reconnect/reset, input guards, VLM reset, lexical top_k."""
    # 1. Async capture reconnect preserves did_open & reset_attempt across read() errors.
    from ov_analytics.errors import ov_error
    from ov_analytics.schemas import MotionGateConfig, VlmVerificationOutput

    class _FlakyAsyncSource:
        def __init__(self) -> None:
            self.open_calls = 0
            self.closed_calls = 0
            self._reads = 0

        def open(self) -> None:
            self.open_calls += 1
            self._reads = 0
            if self.open_calls == 1:
                raise ov_error("CV_INGEST_001", "Handshake fail before open")

        def read(self) -> VideoFrame | None:
            self._reads += 1
            if self.open_calls == 2 and self._reads == 2:
                raise RuntimeError("Transient read error after healthy frame")
            if self.open_calls == 3 and self._reads >= 10:
                return None
            if self.open_calls >= 3:
                time.sleep(0.01)
            idx = self.open_calls * 10 + self._reads
            return VideoFrame(
                frame_idx=idx,
                ts_ms=idx * 20,
                frame_bgr=np.full((32, 32, 3), 120, dtype=np.uint8),
                cam_id="cam-async-rec",
            )

        def close(self) -> None:
            self.closed_calls += 1

    class _ZeroGrounder:
        def ground(self, *_a: Any, **_kw: Any) -> list[Any]:
            return []

    class _ZeroEnc:
        dim = 8

        def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
            return np.zeros((len(crops), 8), dtype=np.float32)

        def encode_text(self, texts: Sequence[str]) -> np.ndarray:
            return np.ones((len(texts), 8), dtype=np.float32)

    idx_rec = SemanticVideoIndex(tmp_path / "rec_async.sqlite3", embedding_dim=8)
    reset_calls = {"n": 0}
    try:
        hp = HotPathPipeline(
            PipelineConfig(
                cam_id="cam-async-rec",
                embedding_dim=8,
                motion_gate=MotionGateConfig(enabled=False),
            ),
            grounder=_ZeroGrounder(),
            encoder=_ZeroEnc(),
            index=idx_rec,
            tracker_backend="python",
            publish_jpeg=False,
        )
        orig_reset = hp.reset_tracking

        def _spy_reset() -> None:
            reset_calls["n"] += 1
            orig_reset()

        hp.reset_tracking = _spy_reset  # type: ignore[method-assign]
        src = _FlakyAsyncSource()
        mgr = RtspStreamManager(
            src,  # type: ignore[arg-type]
            hp,
            prompts=["car"],
            max_frames=3,
            async_capture=True,
            auto_reconnect=True,
            max_reconnect_attempts=1,
            # One good frame makes a session healthy, so the read error after it resets backoff.
            max_consecutive_retryable_errors=0,
            reconnect_initial_backoff_sec=0.01,
            reconnect_max_backoff_sec=0.02,
        )
        mgr.start()
        deadline = time.monotonic() + 3.0
        while mgr.is_running and time.monotonic() < deadline:
            time.sleep(0.01)
        st = mgr.status()
        assert st["frames_processed"] == 3
        # Session 1 failed in open() -> no reset on session 2; session 3 after open 2 resets once.
        assert reset_calls["n"] == 1
        assert src.closed_calls == 3
    finally:
        idx_rec.close()

    # 2. OWLv2 fast preprocess rejects non-uint8 / 4-ch / invalid size_hw with CV_GROUND_003.
    with pytest.raises(AppError, match="CV_GROUND_003"):
        _preprocess_owlv2_bgr_to_nchw(np.zeros((16, 16, 3), dtype=np.float32))
    with pytest.raises(AppError, match="CV_GROUND_003"):
        _preprocess_owlv2_bgr_to_nchw(np.zeros((16, 16, 4), dtype=np.uint8))
    with pytest.raises(AppError, match="CV_GROUND_003"):
        _preprocess_owlv2_bgr_to_nchw(np.zeros((16, 16, 3), dtype=np.uint8), (True, 16))  # type: ignore[arg-type]

    # 3. SmolVLM2 & AsyncVlmWorker do not leak stale last_infer_ms across failed calls.
    class _FlakyVlm:
        def __init__(self) -> None:
            self.last_load_ms = 500.0
            self.last_infer_ms = 0.0
            self.calls = 0

        def load(self) -> None:
            return None

        def unload(self) -> None:
            self.last_infer_ms = 0.0

        def verify_event(
            self, event_id: str, frames_bgr: Sequence[np.ndarray], question: str
        ) -> VlmVerificationOutput:
            _ = (frames_bgr, question)
            self.last_infer_ms = 0.0
            self.calls += 1
            if self.calls == 1:
                self.last_infer_ms = 5000.0
                return VlmVerificationOutput(
                    event_id=event_id, verified=True, confidence=0.9, reasoning="ok"
                )
            raise ov_error("CV_VRAM_001", "Simulated VLM failure")

    worker = AsyncVlmWorker(_FlakyVlm())
    worker.start()
    try:
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        worker.submit("e-ok", [frame], "ok?").result(timeout=2.0)
        with pytest.raises(AppError, match="CV_VRAM_001"):
            worker.submit("e-fail", [frame], "fail?").result(timeout=2.0)
        stats = worker.stats()
        assert stats["completed"] == 1
        assert stats["failed"] == 1
        # If stale 5000ms leaked to failure call, mean would be 5000ms instead of ~2575ms.
        assert stats["mean_infer_latency_ms"] < 3500.0
    finally:
        worker.stop()

    # 4. SemanticVideoIndex lexical_boost over-fetches even when deduplicate_tracks=False & top_k=1.
    idx_lex = SemanticVideoIndex(tmp_path / "lex.sqlite3", embedding_dim=8, lexical_boost=0.25)
    try:
        e1 = np.zeros(8, dtype=np.float32)
        e1[0] = 1.0
        e2 = np.zeros(8, dtype=np.float32)
        e2[0] = 0.85
        e2[1] = 0.5267827
        idx_lex.upsert_observations_batch(
            [
                ObservationBatchItem(
                    track_id=1,
                    cam_id="c0",
                    class_label="truck",
                    frame_idx=0,
                    ts_ms=10,
                    bbox_xyxy=(1.0, 1.0, 10.0, 10.0),
                    conf=0.9,
                    embedding=e1,
                ),
                ObservationBatchItem(
                    track_id=2,
                    cam_id="c0",
                    class_label="c++",
                    frame_idx=1,
                    ts_ms=20,
                    bbox_xyxy=(1.0, 1.0, 10.0, 10.0),
                    conf=0.9,
                    embedding=e2,
                ),
            ]
        )
        hits = idx_lex.query(
            NaturalLanguageQuery(query_text="find c++", top_k=1, deduplicate_tracks=False),
            e1,
        )
        assert len(hits) == 1
        assert hits[0].class_label == "c++"
    finally:
        idx_lex.close()

    # 5. Re-ID warp_lost_boxes transforms velocity_xy with linear 2x2 matrix (no translation).
    linker = AppearanceReIdLinker(max_gap_frames=10)
    emb = np.zeros(8, dtype=np.float32)
    emb[0] = 1.0
    linker.resolve_and_update(
        [
            TrackOutput(
                track_id=1,
                xyxy=(10.0, 10.0, 50.0, 50.0),
                conf=0.9,
                class_id=0,
                age_frames=1,
                time_since_update=0,
                hits=1,
                foot_xy=(30.0, 50.0),
                is_occluded=False,
            )
        ],
        np.stack([emb]),
        frame_idx=0,
        frame_wh=(500, 500),
    )
    linker.resolve_and_update(
        [
            TrackOutput(
                track_id=1,
                xyxy=(20.0, 10.0, 60.0, 50.0),
                conf=0.9,
                class_id=0,
                age_frames=2,
                time_since_update=0,
                hits=2,
                foot_xy=(40.0, 50.0),
                is_occluded=False,
            )
        ],
        np.stack([emb]),
        frame_idx=1,
        frame_wh=(500, 500),
    )
    linker.resolve_and_update(
        [],
        np.zeros((0, 8), dtype=np.float32),
        frame_idx=2,
        frame_wh=(500, 500),
    )
    vx_before, vy_before = linker._lost[1].velocity_xy
    assert vx_before > 0.0
    assert vy_before == pytest.approx(0.0, abs=1e-5)
    # 90-deg CCW rotation + translation: (vx, 0) -> (0, vx) independent of translation.
    rot_warp = np.array([[0.0, -1.0, 100.0], [1.0, 0.0, 50.0]], dtype=np.float32)
    linker.warp_lost_boxes(rot_warp)
    entry = linker._lost[1]
    assert entry.velocity_xy[0] == pytest.approx(0.0, abs=1e-4)
    assert entry.velocity_xy[1] == pytest.approx(vx_before, abs=1e-4)
