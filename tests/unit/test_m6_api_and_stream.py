"""CPU E2E API & RtspStreamManager tests with real synthetic MP4 and FastAPI TestClient."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
from cv_edge_sdk.ingest.opencv_source import OpenCvVideoSource
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from fastapi.testclient import TestClient

from ov_analytics.api import RtspStreamManager, ServiceState, create_app
from ov_analytics.errors import ov_error
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline.async_vlm_worker import AsyncVlmWorker
from ov_analytics.pipeline.hot_path import HotPathPipeline
from ov_analytics.runtime import NullGpuProbe, VramBudgetGovernor
from ov_analytics.schemas import (
    OpenVocabDetection,
    PipelineConfig,
    VlmVerificationOutput,
)


def _make_synthetic_mp4(path: Path, *, num_frames: int = 18, w: int = 320, h: int = 240) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 25.0, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open mp4 writer at {path}")
    try:
        for idx in range(num_frames):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            x1 = 20 + idx * 10
            cv2.rectangle(frame, (x1, 50), (x1 + 55, 165), (0, 60, 235), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


class _DeterministicGrounder:
    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = (hsv[:, :, 2] > 100).astype(np.uint8)
        ys, xs = np.where(mask > 0)
        if ys.size == 0:
            return []
        label = prompts[0] if prompts else "red box"
        return [
            OpenVocabDetection(
                xyxy=(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)),
                conf=max(score_threshold, 0.91),
                label=label,
                prompt_index=0,
            )
        ]


class _DeterministicEncoder:
    dim = 768
    logit_scale = 12.0
    logit_bias = -1.5

    def _unit_vec(self, seed_val: float) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        vec[0] = 0.8
        vec[1] = float(seed_val)
        vec /= float(np.linalg.norm(vec))
        return vec

    def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        if not crops_bgr:
            return np.zeros((0, self.dim), dtype=np.float32)
        rows = [self._unit_vec(0.6) for _ in crops_bgr]
        return np.stack(rows, axis=0)

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._unit_vec(0.6) for _ in texts], axis=0)


class _FakeVlm:
    def __init__(self, *, delay_sec: float = 0.03) -> None:
        self._delay_sec = delay_sec

    def verify_event(
        self,
        event_id: str,
        frames_bgr: Sequence[np.ndarray],
        question: str,
    ) -> VlmVerificationOutput:
        time.sleep(self._delay_sec)
        return VlmVerificationOutput(
            event_id=event_id,
            verified=True,
            confidence=0.94,
            reasoning=f"Confirmed '{question}' across {len(frames_bgr)} frames",
            detected_attributes=("moving_target",),
        )


def _wait_until(pred: object, *, timeout_sec: float = 5.0) -> None:
    assert callable(pred)
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError("Condition did not become true within timeout")


def test_fastapi_e2e_stream_query_mjpeg_vlm_and_scrubbing(tmp_path: Path) -> None:
    mp4_path = _make_synthetic_mp4(tmp_path / "m6_test.mp4", num_frames=16)
    cfg = PipelineConfig(cam_id="cam_m6_test", keyframe_interval=2)
    index = SemanticVideoIndex(tmp_path / "m6.sqlite3", gallery_backend="python")
    gov = VramBudgetGovernor(cfg.vram_budget, probe=NullGpuProbe())
    hub = LiveFrameHub()
    encoder = _DeterministicEncoder()
    pipeline = HotPathPipeline(
        cfg,
        grounder=_DeterministicGrounder(),
        encoder=encoder,
        index=index,
        governor=gov,
        live_hub=hub,
        tracker_backend="python",
        publish_jpeg=True,
        always_publish_jpeg=True,
    )
    source = OpenCvVideoSource(mp4_path, cam_id=cfg.cam_id)
    stream_mgr = RtspStreamManager(
        source,
        pipeline,
        source_uri="rtsp://admin:supersecret@127.0.0.1:8554/cam0?token=hf_abcSecretXYZ",
        prompts=["red box"],
        max_frames=16,
        max_buffered_frames=8,
    )
    vlm_worker = AsyncVlmWorker(_FakeVlm(delay_sec=0.04), index=index)
    vlm_worker.start()

    state = ServiceState(
        cam_id=cfg.cam_id,
        index=index,
        text_encoder=encoder,
        live_hub=hub,
        stream_manager=stream_mgr,
        vlm_worker=vlm_worker,
        governor=gov,
        probe=NullGpuProbe(),
        manage_lifecycle=True,
    )
    app = create_app(state)

    with TestClient(app) as client:
        stream_mgr.start()
        _wait_until(lambda: int(stream_mgr.status()["frames_processed"]) >= 16)
        _wait_until(lambda: not stream_mgr.is_running)

        st_resp = client.get("/api/v1/stream/status")
        assert st_resp.status_code == 200
        st_json = st_resp.json()
        assert st_json["attached"] is True
        assert st_json["frames_processed"] == 16
        assert st_json["embeddings_indexed"] > 0
        assert "supersecret" not in st_json["source_uri"]
        assert "hf_abcSecretXYZ" not in st_json["source_uri"]
        assert st_json["buffered_frames"] == 8

        # Healthz reflects indexed tracks & observations + null-safe telemetry.
        hz = client.get("/healthz")
        assert hz.status_code == 200
        hz_json = hz.json()
        assert hz_json["status"] == "ok"
        assert hz_json["observations"] > 0
        assert hz_json["tracks"] >= 1
        assert hz_json["hard_ceiling_mb"] == 6656

        # Prompt update succeeds & blank prompt returns 400 CV_GROUND_003.
        pr_ok = client.post(
            "/api/v1/stream/prompts",
            json={"prompts": ["forklift", "person"], "score_threshold": 0.3},
        )
        assert pr_ok.status_code == 200
        assert pr_ok.json()["prompts"] == ["forklift", "person"]
        assert pr_ok.json()["score_threshold"] == 0.3

        pr_bad = client.post("/api/v1/stream/prompts", json={"prompts": ["   "]})
        assert pr_bad.status_code == 400
        assert pr_bad.json()["error_code"] == "CV_GROUND_003"

        pr_mixed = client.post("/api/v1/stream/prompts", json={"prompts": ["cow", "  "]})
        assert pr_mixed.status_code == 400
        assert pr_mixed.json()["error_code"] == "CV_GROUND_003"

        # Query index with calibrated scoring.
        q_ok = client.post(
            "/api/v1/query",
            json={"query_text": "red box", "cam_id": "cam_m6_test", "top_k": 5},
        )
        assert q_ok.status_code == 200
        matches = q_ok.json()["matches"]
        assert len(matches) >= 1
        assert matches[0]["calibrated_score"] > 0.5

        q_bad = client.post("/api/v1/query", json={"query_text": "   "})
        assert q_bad.status_code == 400
        assert q_bad.json()["error_code"] == "CV_QUERY_001"

        # Live snapshot (with and without base64 JPEG).
        snap_no = client.get("/api/v1/live/snapshot", params={"include_frame": False})
        assert snap_no.status_code == 200
        assert snap_no.json()["seq"] > 0
        assert "jpeg_b64" not in snap_no.json()["payload"]

        snap_yes = client.get("/api/v1/live/snapshot", params={"include_frame": True})
        assert snap_yes.status_code == 200
        assert len(snap_yes.json()["payload"]["jpeg_b64"]) > 100

        # Trigger live MJPEG frames while publishing 2 fresh frames concurrently.
        def _pub_two() -> None:
            time.sleep(0.05)
            ok1, buf1 = cv2.imencode(".jpg", np.zeros((32, 32, 3), dtype=np.uint8))
            assert ok1
            # Also publish one frame with jpeg_bytes=None to verify no busy-spin crash!
            hub.publish({"cam_id": cfg.cam_id, "frame_idx": 99}, jpeg_bytes=None)
            hub.publish({"cam_id": cfg.cam_id, "frame_idx": 100}, jpeg_bytes=bytes(buf1))

        pub_thread = threading.Thread(target=_pub_two, daemon=True)
        pub_thread.start()
        with client.stream(
            "GET",
            "/api/v1/live/mjpeg",
            params={"max_frames": 2, "timeout_sec": 1.0},
        ) as mjpeg_resp:
            assert mjpeg_resp.status_code == 200
            raw_mjpeg = b"".join(mjpeg_resp.iter_bytes())
        pub_thread.join(timeout=2.0)
        assert raw_mjpeg.count(b"--frame\r\n") == 2
        assert b"\xff\xd8" in raw_mjpeg

        # Async VLM verify (202) -> duplicate conflict (409) -> poll completion (200) -> 404.
        ev_req = client.post(
            "/api/v1/events/verify",
            json={"event_id": "ev-m6-001", "question": "Is a red box visible?", "max_frames": 4},
        )
        assert ev_req.status_code == 202
        assert ev_req.json() == {"event_id": "ev-m6-001", "status": "queued"}

        ev_dup = client.post(
            "/api/v1/events/verify",
            json={"event_id": "ev-m6-001", "question": "duplicate", "max_frames": 2},
        )
        assert ev_dup.status_code == 409

        _wait_until(lambda: index.get_vlm_verification("ev-m6-001") is not None)
        ev_done = client.get("/api/v1/events/ev-m6-001")
        assert ev_done.status_code == 200
        assert ev_done.json()["status"] == "completed"
        assert ev_done.json()["result"]["verified"] is True

        ev_missing = client.get("/api/v1/events/nonexistent")
        assert ev_missing.status_code == 404

    # Lifespan closed stream_manager, vlm_worker, and index cleanly on exit.
    assert not vlm_worker.is_running


def test_app_error_http_mapping_and_secret_scrubbing(tmp_path: Path) -> None:
    index = SemanticVideoIndex(tmp_path / "err.sqlite3", gallery_backend="python")
    hub = LiveFrameHub()

    class _ErrEncoder(_DeterministicEncoder):
        def encode_text(self, texts: Sequence[str]) -> np.ndarray:
            if texts[0] == "oom":
                raise ov_error("CV_VRAM_001", "Ceiling exceeded for hf_Secret999")
            if texts[0] == "privacy":
                raise ov_error("CV_VLM_004", "Cloud VLM forbidden in strict mode")
            if texts[0] == "unknown":
                raise ov_error("CV_MODEL_001", "Unmapped http_status=None failure")
            return super().encode_text(texts)

    state = ServiceState(
        cam_id="cam_err",
        index=index,
        text_encoder=_ErrEncoder(),
        live_hub=hub,
        manage_lifecycle=True,
    )
    app = create_app(state)
    with TestClient(app) as client:
        r503 = client.post("/api/v1/query", json={"query_text": "oom"})
        assert r503.status_code == 503
        assert r503.json()["error_code"] == "CV_VRAM_001"
        assert "hf_Secret999" not in r503.text

        r403 = client.post("/api/v1/query", json={"query_text": "privacy"})
        assert r403.status_code == 403
        assert r403.json()["error_code"] == "CV_VLM_004"

        r500 = client.post("/api/v1/query", json={"query_text": "unknown"})
        assert r500.status_code == 500
        assert r500.json()["error_code"] == "CV_MODEL_001"

        # No stream attached -> /events/verify returns 503 CV_VLM_002 (missing vlm_worker)
        # and /stream/prompts returns 503.
        r_vlm = client.post(
            "/api/v1/events/verify",
            json={"event_id": "e1", "question": "anything?"},
        )
        assert r_vlm.status_code == 503
        assert r_vlm.json()["error_code"] == "CV_VLM_002"

        r_pr = client.post("/api/v1/stream/prompts", json={"prompts": ["bag"]})
        assert r_pr.status_code == 503


def test_rtsp_stream_manager_survives_retryable_vram_error(tmp_path: Path) -> None:
    mp4_path = _make_synthetic_mp4(tmp_path / "retry.mp4", num_frames=5)
    cfg = PipelineConfig(cam_id="cam_retry", keyframe_interval=1)
    index = SemanticVideoIndex(tmp_path / "retry.sqlite3", gallery_backend="python")
    hub = LiveFrameHub()
    encoder = _DeterministicEncoder()

    class _FlakyGrounder(_DeterministicGrounder):
        def __init__(self) -> None:
            self.calls = 0

        def ground(
            self,
            frame_bgr: np.ndarray,
            prompts: Sequence[str],
            *,
            score_threshold: float = 0.25,
        ) -> list[OpenVocabDetection]:
            self.calls += 1
            if self.calls == 1:
                raise ov_error("CV_VRAM_001", "transient VRAM spike with hf_Token1")
            return super().ground(frame_bgr, prompts, score_threshold=score_threshold)

    pipeline = HotPathPipeline(
        cfg,
        grounder=_FlakyGrounder(),
        encoder=encoder,
        index=index,
        live_hub=hub,
        tracker_backend="python",
        publish_jpeg=False,
    )
    mgr = RtspStreamManager(
        OpenCvVideoSource(mp4_path, cam_id=cfg.cam_id),
        pipeline,
        source_uri="rtsp://user:secret@localhost:8554/live",
        prompts=["box"],
        max_consecutive_retryable_errors=3,
        retry_backoff_sec=0.01,
    )
    mgr.start()
    _wait_until(lambda: not mgr.is_running)
    mgr.stop()
    st = mgr.status()
    assert st["frames_processed"] == 4
    assert st["consecutive_errors"] == 0
    assert st["error_counts"] == {"CV_VRAM_001": 1}
    assert st["last_error"] is not None
    assert "hf_Token1" not in str(st["last_error"])
    with pytest.raises(ValueError):
        mgr.stop(timeout_sec=float("inf"))
    index.close()


def test_service_state_rejects_mismatched_shared_instances(tmp_path: Path) -> None:
    index_a = SemanticVideoIndex(tmp_path / "a.sqlite3", gallery_backend="python")
    index_b = SemanticVideoIndex(tmp_path / "b.sqlite3", gallery_backend="python")
    enc = _DeterministicEncoder()
    vlm_worker = AsyncVlmWorker(_FakeVlm(), index=index_b)
    with pytest.raises(Exception) as exc_info:
        ServiceState(
            cam_id="cam_bad",
            index=index_a,
            text_encoder=enc,
            live_hub=LiveFrameHub(),
            vlm_worker=vlm_worker,
        )
    assert "CV_QUERY_002" in str(exc_info.value)
    index_a.close()
    index_b.close()


def test_hot_path_pipeline_reset_tracking_clears_stale_tracks(tmp_path: Path) -> None:
    from cv_edge_sdk.ingest.protocol import VideoFrame

    cfg = PipelineConfig(cam_id="cam_reset", keyframe_interval=5)
    index = SemanticVideoIndex(tmp_path / "reset.sqlite3", gallery_backend="python")
    pipeline = HotPathPipeline(
        cfg,
        grounder=_DeterministicGrounder(),
        encoder=_DeterministicEncoder(),
        index=index,
        live_hub=LiveFrameHub(),
        tracker_backend="python",
        publish_jpeg=False,
    )
    frame_box = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(frame_box, (40, 40), (140, 160), (0, 60, 235), -1)
    res1 = pipeline.process_frame(
        VideoFrame(frame_idx=0, ts_ms=0, frame_bgr=frame_box, cam_id="cam_reset"),
        ["red box"],
        score_threshold=0.2,
    )
    assert len(res1.tracks) == 1
    assert res1.tracks[0].track_id == 1
    assert pipeline.active_track_count == 1

    # Reset tracking clears active tracker & motion gate, and shifts epoch IDs so SQLite
    # tracks/observations cannot collide with pre-reset track #1.
    pipeline.reset_tracking()
    assert pipeline.active_track_count == 0

    # Non-keyframe after reset runs warmup & starts a fresh track_id=2 (not stale track 1).
    res2 = pipeline.process_frame(
        VideoFrame(frame_idx=0, ts_ms=0, frame_bgr=frame_box, cam_id="cam_reset"),
        ["blue square"],
        score_threshold=0.2,
    )
    assert res2.gate_reason == "warmup"
    assert len(res2.tracks) == 1
    assert res2.tracks[0].track_id == 2
    assert res2.tracks[0].hits == 1
    assert res2.tracks[0].age_frames == 1
    assert index.track_count() == 2
    index.close()
