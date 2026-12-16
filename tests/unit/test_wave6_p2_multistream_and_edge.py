"""CPU unit tests for Wave 6 P2 upgrades (MultiStreamEdgePool, BatchedGrounderProxy, OpenVINO)."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cv_edge_sdk.ingest.protocol import VideoFrame
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from fastapi.testclient import TestClient

from ov_analytics.api import RtspStreamManager, ServiceState, create_app
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline import BatchedGrounderProxy, HotPathPipeline, MultiStreamEdgePool
from ov_analytics.runtime import NullGpuProbe, Siglip2EdgeVisionEncoder, VramBudgetGovernor
from ov_analytics.schemas import (
    MotionGateConfig,
    NaturalLanguageQuery,
    OpenVocabDetection,
    PipelineConfig,
)


def test_batched_grounder_proxy_coalescing_isolation_and_errors() -> None:
    gate = threading.Barrier(4)

    class _BatchSpyGrounder:
        def __init__(self) -> None:
            self.batch_calls: list[tuple[int, tuple[str, ...], float]] = []
            self.single_calls: list[tuple[tuple[str, ...], float]] = []

        def ground(
            self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[OpenVocabDetection]:
            tag = tuple(prompts)
            self.single_calls.append((tag, float(score_threshold)))
            if "explode" in tag:
                raise RuntimeError("boom-single")
            val = float(frame_bgr[0, 0, 0])
            return [
                OpenVocabDetection(
                    xyxy=(1.0, 1.0, 20.0 + val, 20.0),
                    conf=0.8,
                    label=tag[0],
                    prompt_index=0,
                )
            ]

        def ground_batch(
            self,
            frames_bgr: Sequence[np.ndarray],
            prompts: Sequence[str],
            *,
            score_threshold: float = 0.25,
        ) -> list[list[OpenVocabDetection]]:
            tag = tuple(prompts)
            self.batch_calls.append((len(frames_bgr), tag, float(score_threshold)))
            if "explode" in tag:
                raise RuntimeError("boom-batch")
            out: list[list[OpenVocabDetection]] = []
            for f in frames_bgr:
                val = float(f[0, 0, 0])
                out.append(
                    [
                        OpenVocabDetection(
                            xyxy=(2.0, 2.0, 30.0 + val, 30.0),
                            conf=0.9,
                            label=tag[0],
                            prompt_index=0,
                        )
                    ]
                )
            return out

    spy = _BatchSpyGrounder()
    proxy = BatchedGrounderProxy(spy, max_batch_size=4, max_batch_wait_ms=25.0)
    proxy.start()
    try:
        # 1. Coalesce 4 concurrent callers with identical prompts & threshold into ground_batch(4).
        frames = [np.full((16, 16, 3), i + 1, dtype=np.uint8) for i in range(4)]

        def _worker(i: int) -> list[OpenVocabDetection]:
            gate.wait(timeout=2.0)
            return proxy.ground(frames[i], ["car"], score_threshold=0.35)

        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_worker, range(4)))
        assert len(results) == 4
        assert [r[0].xyxy[2] for r in results] == [31.0, 32.0, 33.0, 34.0]
        assert any(sz >= 2 for sz, _, _ in spy.batch_calls)
        st = proxy.stats()
        assert st["running"] is True
        assert st["total_requests"] == 4
        assert st["mean_batch_size"] > 1.0

        # 2. Mixed prompts/thresholds & error isolation in the same window never cross-contaminate.
        b3 = threading.Barrier(3)

        def _req(prompt: str, thresh: float) -> list[OpenVocabDetection] | str:
            b3.wait(timeout=2.0)
            try:
                return proxy.ground(frames[0], [prompt], score_threshold=thresh)
            except RuntimeError as exc:
                return str(exc)

        with ThreadPoolExecutor(max_workers=3) as ex:
            r_a = ex.submit(_req, "person", 0.25)
            r_b = ex.submit(_req, "person", 0.50)
            r_err = ex.submit(_req, "explode", 0.25)
            out_a, out_b, out_err = r_a.result(2.0), r_b.result(2.0), r_err.result(2.0)
        assert isinstance(out_a, list) and out_a[0].label == "person"
        assert isinstance(out_b, list) and out_b[0].label == "person"
        assert out_err == "boom-single"
    finally:
        proxy.stop()

    assert proxy.stats()["running"] is False
    with pytest.raises(AppError, match="CV_GROUND_002"):
        proxy.ground(np.zeros((8, 8, 3), dtype=np.uint8), ["car"])

    # 3. Single-frame / no-ground_batch fallback works cleanly.
    class _SingleOnly:
        def ground(
            self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[OpenVocabDetection]:
            _ = (frame_bgr, score_threshold)
            return [
                OpenVocabDetection(
                    xyxy=(0.0, 0.0, 5.0, 5.0),
                    conf=0.8,
                    label=prompts[0],
                    prompt_index=0,
                )
            ]

    p_single = BatchedGrounderProxy(_SingleOnly(), max_batch_size=2, max_batch_wait_ms=0.0)
    try:
        dets = p_single.ground(np.zeros((8, 8, 3), dtype=np.uint8), ["bus"])
        assert len(dets) == 1 and dets[0].label == "bus"
    finally:
        p_single.stop()


def test_multi_stream_edge_pool_concurrent_streams_and_api(tmp_path: Path) -> None:
    class _SynthSource:
        def __init__(self, cam_id: str, total: int = 8) -> None:
            self._cam_id = cam_id
            self._total = total
            self._idx = 0

        def open(self) -> None:
            self._idx = 0

        def read(self) -> VideoFrame | None:
            if self._idx >= self._total:
                return None
            i = self._idx
            self._idx += 1
            frame = np.full((64, 64, 3), 20, dtype=np.uint8)
            x0 = 4 + (i * 3) % 24
            frame[10:34, x0 : x0 + 20] = 220
            time.sleep(0.005)
            return VideoFrame(frame_idx=i, ts_ms=i * 30, frame_bgr=frame, cam_id=self._cam_id)

        def close(self) -> None:
            return None

    class _BatchCamGrounder:
        def ground(
            self, _frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[OpenVocabDetection]:
            _ = score_threshold
            return [
                OpenVocabDetection(
                    xyxy=(8.0, 8.0, 32.0, 32.0),
                    conf=0.9,
                    label=prompts[0],
                    prompt_index=0,
                )
            ]

        def ground_batch(
            self,
            frames_bgr: Sequence[np.ndarray],
            prompts: Sequence[str],
            *,
            score_threshold: float = 0.25,
        ) -> list[list[OpenVocabDetection]]:
            _ = score_threshold
            return [
                [
                    OpenVocabDetection(
                        xyxy=(8.0, 8.0, 32.0, 32.0),
                        conf=0.9,
                        label=prompts[0],
                        prompt_index=0,
                    )
                ]
                for _ in frames_bgr
            ]

    class _CamEnc:
        dim = 8

        def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
            arr = np.zeros((len(crops), 8), dtype=np.float32)
            arr[:, 0] = 1.0
            return arr

        def encode_text(self, texts: Sequence[str]) -> np.ndarray:
            arr = np.zeros((len(texts), 8), dtype=np.float32)
            arr[:, 0] = 1.0
            return arr

    idx = SemanticVideoIndex(tmp_path / "pool.sqlite3", embedding_dim=8, gallery_backend="python")
    hub = LiveFrameHub()
    gov = VramBudgetGovernor(probe=NullGpuProbe())
    batcher = BatchedGrounderProxy(_BatchCamGrounder(), max_batch_size=3, max_batch_wait_ms=8.0)
    pool = MultiStreamEdgePool(index=idx, batcher=batcher, governor=gov)
    enc = _CamEnc()

    with pytest.raises(AppError, match="CV_INGEST_002"):
        bad_pipe = HotPathPipeline(
            PipelineConfig(cam_id="x", embedding_dim=8),
            grounder=batcher,
            encoder=enc,
            index=idx,
        )
        pool.add_stream(" ", RtspStreamManager(_SynthSource("x"), bad_pipe))  # type: ignore[arg-type]

    cams = ["cam-a", "cam-b", "cam-c"]
    for cid in cams:
        pipe = HotPathPipeline(
            PipelineConfig(
                cam_id=cid,
                embedding_dim=8,
                motion_gate=MotionGateConfig(enabled=False),
                keyframe_interval=2,
            ),
            grounder=batcher,
            encoder=enc,
            index=idx,
            live_hub=hub,
            tracker_backend="python",
            publish_jpeg=False,
        )
        mgr = RtspStreamManager(
            _SynthSource(cid, total=6),  # type: ignore[arg-type]
            pipe,
            prompts=[cid],
            async_capture=True,
        )
        pool.add_stream(cid, mgr)

    with pytest.raises(AppError, match="CV_INGEST_002"):
        pool.add_stream("cam-a", pool.get_stream("cam-a"))  # type: ignore[arg-type]

    state = ServiceState(
        cam_id="pool-host",
        index=idx,
        text_encoder=enc,
        live_hub=hub,
        stream_pool=pool,
        governor=gov,
        probe=NullGpuProbe(),
        manage_lifecycle=True,
    )
    app = create_app(state)
    with TestClient(app) as client:
        pool.start_all()

        def _frames_accounted_for(status: dict[str, Any]) -> int:
            # async_capture is drop-oldest, so a loaded machine may skip frames by design.
            dropped = sum(s["capture_dropped_frames"] for s in status["streams"].values())
            return int(status["total_frames_processed"]) + int(dropped)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            st_resp = client.get("/api/v1/streams/status")
            assert st_resp.status_code == 200
            st_json = st_resp.json()
            if _frames_accounted_for(st_json) >= 18 and st_json["running_streams"] == 0:
                break
            time.sleep(0.02)

        final_st = client.get("/api/v1/streams/status").json()
        assert final_st["total_streams"] == 3
        assert _frames_accounted_for(final_st) == 18
        assert all(s["frames_processed"] >= 1 for s in final_st["streams"].values())
        assert set(final_st["streams"].keys()) == set(cams)
        assert final_st["batcher"]["total_requests"] >= 3

        metrics_text = client.get("/metrics").text
        assert "ov_pool_streams_running" in metrics_text
        assert "ov_pool_aggregate_compute_fps" in metrics_text
        assert "ov_pool_batcher_mean_batch_size" in metrics_text

        q_b = idx.query(
            NaturalLanguageQuery(query_text="cam-b", cam_id="cam-b", top_k=5),
            enc.encode_text(["cam-b"])[0],
        )
        assert q_b and all(m.cam_id == "cam-b" for m in q_b)


def test_siglip2_edge_openvino_cpu_backend_wiring(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen_sha_keys: list[str] = []
    seen_backends: list[str] = []

    class _FakeOvRunner:
        def __init__(self) -> None:
            self.closed = False

        def infer(self, batch: np.ndarray) -> np.ndarray:
            n = int(batch.shape[0])
            out = np.zeros((n, 768), dtype=np.float32)
            out[:, 0] = 3.0
            out[:, 1] = 4.0
            return out

        def close(self) -> None:
            self.closed = True

    def _fake_verify(model_path: Path | str, *, sha_key: str, **_kw: Any) -> None:
        _ = model_path
        seen_sha_keys.append(sha_key)

    def _fake_create_runner(_model_path: Path | str, backend: str, **_kw: Any) -> _FakeOvRunner:
        seen_backends.append(backend)
        return _FakeOvRunner()

    monkeypatch.setattr("ov_analytics.runtime.siglip2_edge.verify_sidecar_sha256", _fake_verify)
    monkeypatch.setattr(
        "ov_analytics.runtime.siglip2_edge.create_tensor_runner", _fake_create_runner
    )
    monkeypatch.setattr("ov_analytics.runtime.siglip2_edge.read_sidecar_meta", lambda _p: {})

    onnx_path = tmp_path / "siglip2.onnx"
    xml_path = tmp_path / "siglip2.xml"
    onnx_path.write_bytes(b"onnx")
    xml_path.write_bytes(b"xml")

    enc_onnx = Siglip2EdgeVisionEncoder(onnx_path, backend="openvino_cpu")
    crop = np.full((32, 32, 3), 127, dtype=np.uint8)
    embs = enc_onnx.encode_crops([crop, crop])
    assert embs.shape == (2, 768)
    assert np.allclose(np.linalg.norm(embs, axis=1), 1.0, atol=1e-5)
    enc_onnx.unload()

    enc_xml = Siglip2EdgeVisionEncoder(xml_path, backend="openvino_cpu")
    embs_xml = enc_xml.encode_crops([crop])
    assert embs_xml.shape == (1, 768)
    enc_xml.unload()

    assert seen_sha_keys == ["onnx_sha256", "xml_sha256"]
    assert seen_backends == ["openvino_cpu", "openvino_cpu"]


def test_wave6_pr17_review_regressions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify PR #17 review fixes across batcher, edge encoder, pool, and FastAPI."""
    frame = np.zeros((16, 16, 3), dtype=np.uint8)

    # 1. BatchedGrounderProxy restart, fallback isolation, and prompt/threshold checks.
    class _SlowAndFallbackGrounder:
        def ground(
            self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[OpenVocabDetection]:
            _ = score_threshold
            if int(frame_bgr[0, 0, 0]) == 7:
                time.sleep(0.15)
            if int(frame_bgr[0, 0, 0]) == 99:
                raise RuntimeError("bad-single-frame")
            return [
                OpenVocabDetection(
                    xyxy=(1.0, 1.0, 10.0, 10.0),
                    conf=0.9,
                    label=prompts[0],
                    prompt_index=0,
                )
            ]

    proxy = BatchedGrounderProxy(
        _SlowAndFallbackGrounder(), max_batch_size=4, max_batch_wait_ms=10.0
    )
    with pytest.raises(AppError, match="CV_GROUND_003"):
        proxy.ground(frame, [])
    with pytest.raises(AppError, match="CV_GROUND_003"):
        proxy.ground(frame, ["  "])
    with pytest.raises(AppError, match="CV_GROUND_003"):
        proxy.ground(frame, "car")  # type: ignore[arg-type]
    with pytest.raises(AppError, match="CV_GROUND_003"):
        proxy.ground(frame, ["car"], score_threshold=True)  # type: ignore[arg-type]
    with pytest.raises(AppError, match="CV_GROUND_003"):
        proxy.ground(frame, ["car"], score_threshold=float("nan"))

    # Restart after stop(timeout_sec=0.03) while in-flight 0.15s call is still executing.
    slow_frame = np.full((16, 16, 3), 7, dtype=np.uint8)
    proxy.start()
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_slow = ex.submit(proxy.ground, slow_frame, ["car"])
        time.sleep(0.03)
        proxy.stop(timeout_sec=0.03)
        proxy.start()
        res_fast = proxy.ground(frame, ["car"])
        assert len(res_fast) == 1 and res_fast[0].label == "car"
        assert len(f_slow.result(timeout=2.0)) == 1
        time.sleep(0.20)
        res_after = proxy.ground(frame, ["truck"])
        assert len(res_after) == 1 and res_after[0].label == "truck"
    proxy.stop()

    # Single-call fallback isolates per-item errors within the same group.
    proxy_iso = BatchedGrounderProxy(
        _SlowAndFallbackGrounder(), max_batch_size=4, max_batch_wait_ms=25.0
    )
    proxy_iso.start()
    try:
        bad_f = np.full((16, 16, 3), 99, dtype=np.uint8)
        b2 = threading.Barrier(2)

        def _call(img: np.ndarray) -> str:
            b2.wait(timeout=2.0)
            try:
                dets = proxy_iso.ground(img, ["car"])
                return dets[0].label
            except RuntimeError as exc:
                return str(exc)

        with ThreadPoolExecutor(max_workers=2) as ex:
            r_bad, r_ok = list(ex.map(_call, [bad_f, frame]))
        assert r_bad == "bad-single-frame"
        assert r_ok == "car"
    finally:
        proxy_iso.stop()

    # ground_batch length mismatch & stop() reject queued items with CV_GROUND_002.
    class _MismatchBatchGrounder:
        def ground(
            self, _frame_bgr: np.ndarray, _prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[OpenVocabDetection]:
            _ = score_threshold
            return []

        def ground_batch(
            self,
            _frames_bgr: Sequence[np.ndarray],
            _prompts: Sequence[str],
            *,
            score_threshold: float = 0.25,
        ) -> list[list[OpenVocabDetection]]:
            _ = score_threshold
            return []

    p_bad = BatchedGrounderProxy(_MismatchBatchGrounder(), max_batch_size=4, max_batch_wait_ms=20.0)
    p_bad.start()
    try:
        b_mm = threading.Barrier(2)
        with ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(lambda: (b_mm.wait(2.0), p_bad.ground(frame, ["a"]))[1])
            f2 = ex.submit(lambda: (b_mm.wait(2.0), p_bad.ground(frame, ["a"]))[1])
            with pytest.raises(AppError, match="CV_GROUND_002"):
                f1.result(2.0)
            with pytest.raises(AppError, match="CV_GROUND_002"):
                f2.result(2.0)
    finally:
        p_bad.stop()

    # 2. Siglip2EdgeVisionEncoder RLock thread-safety racing encode_crops() vs unload()/shed.
    class _FakeRunner:
        def infer(self, batch: np.ndarray) -> np.ndarray:
            out = np.zeros((int(batch.shape[0]), 768), dtype=np.float32)
            out[:, 0] = 1.0
            return out

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        "ov_analytics.runtime.siglip2_edge.verify_sidecar_sha256",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr("ov_analytics.runtime.siglip2_edge.read_sidecar_meta", lambda _p: {})
    monkeypatch.setattr(
        "ov_analytics.runtime.siglip2_edge.create_tensor_runner",
        lambda *_a, **_k: _FakeRunner(),
    )
    gov_enc = VramBudgetGovernor(probe=NullGpuProbe())
    enc_shared = Siglip2EdgeVisionEncoder(
        tmp_path / "shared.onnx",
        backend="openvino_cpu",
        governor=gov_enc,
        estimated_vram_mb=100,
    )
    crop = np.full((32, 32, 3), 120, dtype=np.uint8)

    def _run_enc_and_shed(i: int) -> int:
        if i == 0:
            gov_enc.evict_tier("hot")
            enc_shared.unload()
            return 1
        res = enc_shared.encode_crops([crop, crop])
        assert res.shape == (2, 768)
        return int(res.shape[0])

    with ThreadPoolExecutor(max_workers=5) as ex:
        counts = list(ex.map(_run_enc_and_shed, range(10)))
    assert len(counts) == 10
    enc_shared.unload()

    # 3. Pool cam_id normalization, mismatches, remove_stream, /readyz & /healthz & fallbacks.
    class _HoldSource:
        def __init__(self, cam_id: str) -> None:
            self.cam_id = cam_id
            self._stopped = threading.Event()
            self._idx = 0

        def open(self) -> None:
            self._stopped.clear()

        def read(self) -> VideoFrame | None:
            if self._stopped.is_set():
                return None
            time.sleep(0.015)
            i = self._idx
            self._idx += 1
            return VideoFrame(
                frame_idx=i,
                ts_ms=i * 15,
                frame_bgr=np.full((32, 32, 3), 90, dtype=np.uint8),
                cam_id=self.cam_id,
            )

        def close(self) -> None:
            self._stopped.set()

    class _ZeroG:
        def ground(self, *_a: Any, **_k: Any) -> list[OpenVocabDetection]:
            return []

    class _ZeroE:
        dim = 8

        def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
            return np.zeros((len(crops), 8), dtype=np.float32)

        def encode_text(self, texts: Sequence[str]) -> np.ndarray:
            return np.ones((len(texts), 8), dtype=np.float32)

    idx_p = SemanticVideoIndex(tmp_path / "p.sqlite3", embedding_dim=8)
    idx_other = SemanticVideoIndex(tmp_path / "other.sqlite3", embedding_dim=8)
    hub_p = LiveFrameHub()
    enc_z = _ZeroE()
    pool_r = MultiStreamEdgePool(index=idx_p)
    try:
        p_ok = HotPathPipeline(
            PipelineConfig(
                cam_id="cam-x",
                embedding_dim=8,
                motion_gate=MotionGateConfig(enabled=False),
            ),
            grounder=_ZeroG(),
            encoder=enc_z,
            index=idx_p,
            live_hub=hub_p,
            tracker_backend="python",
            publish_jpeg=False,
        )
        p_wrong_cam = HotPathPipeline(
            PipelineConfig(cam_id="cam-other", embedding_dim=8),
            grounder=_ZeroG(),
            encoder=enc_z,
            index=idx_p,
        )
        p_wrong_idx = HotPathPipeline(
            PipelineConfig(cam_id="cam-y", embedding_dim=8),
            grounder=_ZeroG(),
            encoder=enc_z,
            index=idx_other,
        )
        with pytest.raises(AppError, match="CV_INGEST_002"):
            pool_r.add_stream("cam-x", RtspStreamManager(_HoldSource("cam-x"), p_wrong_cam))  # type: ignore[arg-type]
        with pytest.raises(AppError, match="CV_QUERY_002"):
            pool_r.add_stream("cam-y", RtspStreamManager(_HoldSource("cam-y"), p_wrong_idx))  # type: ignore[arg-type]

        # Empty pool -> /readyz returns 503 ("pool_empty") and /streams/status returns 0 streams.
        st_empty = ServiceState(
            cam_id="pool-host",
            index=idx_p,
            text_encoder=enc_z,
            live_hub=hub_p,
            stream_pool=pool_r,
            manage_lifecycle=False,
        )
        with TestClient(create_app(st_empty)) as client:
            r_empty = client.get("/readyz")
            assert r_empty.status_code == 503
            assert "pool_empty" in r_empty.json()["reasons"]

        # Unattached ServiceState -> /api/v1/streams/status fallback.
        st_none = ServiceState(
            cam_id="none-host",
            index=idx_p,
            text_encoder=enc_z,
            live_hub=hub_p,
            manage_lifecycle=False,
        )
        with TestClient(create_app(st_none)) as client:
            assert client.get("/api/v1/streams/status").json()["total_streams"] == 0

        # Pool index mismatch rejected by ServiceState.
        pool_wrong = MultiStreamEdgePool(index=idx_other)
        with pytest.raises(AppError, match="CV_QUERY_002"):
            ServiceState(
                cam_id="bad",
                index=idx_p,
                text_encoder=enc_z,
                live_hub=hub_p,
                stream_pool=pool_wrong,
            )

        # Normalize whitespace cam_id on get/remove and verify live /readyz 200.
        mgr_x = RtspStreamManager(_HoldSource("cam-x"), p_ok, prompts=["car"])  # type: ignore[arg-type]
        pool_r.add_stream(" cam-x ", mgr_x)
        assert pool_r.get_stream(" cam-x ") is mgr_x
        with TestClient(create_app(st_empty)) as client:
            assert client.get("/readyz").status_code == 503
            pool_r.start_all()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not mgr_x.is_running:
                time.sleep(0.01)
            assert client.get("/readyz").status_code == 200
            assert client.get("/healthz").json()["stream_running"] is True
            pool_r.stop_all()
            assert client.get("/readyz").status_code == 503
            assert pool_r.remove_stream(" cam-x ") is True
            assert pool_r.remove_stream("cam-x") is False
    finally:
        idx_p.close()
        idx_other.close()
