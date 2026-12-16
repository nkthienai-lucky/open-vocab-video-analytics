"""CPU unit tests for Wave 9A: AsyncEmbedIndexWorker, CMC cap, lag guard & CUDA resize-first."""

from __future__ import annotations

import threading
import time
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from cv_edge_sdk.ingest.protocol import VideoFrame
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.tracking.types import TrackOutput

from ov_analytics.adapters.edge_grounder import EdgeOpenVocabAdapter
from ov_analytics.adapters.owlv2 import _preprocess_owlv2_bgr_to_cuda_tensor
from ov_analytics.errors import ov_error
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline import (
    AsyncEmbedIndexWorker,
    EmbedIndexJob,
    HotPathPipeline,
)
from ov_analytics.runtime import OpenVinoMultiTensorRunner
from ov_analytics.schemas import MotionGateConfig, OpenVocabDetection, PipelineConfig


def _trk(tid: int, box: tuple[float, float, float, float], conf: float = 0.9) -> TrackOutput:
    return TrackOutput(
        track_id=tid,
        xyxy=box,
        conf=conf,
        class_id=0,
        age_frames=1,
        time_since_update=0,
        hits=1,
        foot_xy=(0.5 * (box[0] + box[2]), box[3]),
        is_occluded=False,
    )


def test_async_embed_index_worker_lifecycle_drop_epoch_and_errors() -> None:
    started = threading.Event()
    gate = threading.Event()
    completed_batches: list[int] = []
    mode = {"fail": False}

    class _ControlledEncoder:
        dim = 8
        estimated_vram_mb = 0

        def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
            val = int(crops[0][0, 0, 0]) if crops else 0
            if val == 1:
                started.set()
                gate.wait(timeout=2.0)
            if mode["fail"]:
                raise ov_error("CV_VRAM_001", "synthetic embed oom")
            return np.ones((len(crops), 8), dtype=np.float32)

        def encode_text(self, texts: Sequence[str]) -> np.ndarray:
            return np.ones((len(texts), 8), dtype=np.float32)

    def _on_complete(job: EmbedIndexJob, embeddings: np.ndarray) -> int:
        _ = embeddings
        completed_batches.append(job.frame_idx)
        return len(job.selected_tracks)

    with pytest.raises(ValueError, match="max_queue"):
        AsyncEmbedIndexWorker(_ControlledEncoder(), _on_complete, max_queue=0)
    with pytest.raises(ValueError, match="tier_name"):
        AsyncEmbedIndexWorker(_ControlledEncoder(), _on_complete, tier_name=" ")

    worker = AsyncEmbedIndexWorker(_ControlledEncoder(), _on_complete, max_queue=1)
    with pytest.raises(AppError, match="CV_GROUND_003"):
        worker.submit(
            frame_idx=0,
            ts_ms=0,
            frame_wh=(100, 100),
            selected_tracks=[_trk(1, (0, 0, 20, 20))],
            selected_crops=[],
            unencoded_active=[],
            live_offset_ids=[],
        )

    worker.start()
    try:
        c1 = np.full((16, 16, 3), 1, dtype=np.uint8)
        c2 = np.full((16, 16, 3), 2, dtype=np.uint8)
        c3 = np.full((16, 16, 3), 3, dtype=np.uint8)
        t1 = _trk(1, (0, 0, 16, 16))
        t2 = _trk(2, (20, 0, 36, 16))
        t3 = _trk(3, (40, 0, 56, 16))

        assert worker.submit(
            frame_idx=1,
            ts_ms=33,
            frame_wh=(100, 100),
            selected_tracks=[t1],
            selected_crops=[c1],
            unencoded_active=[],
            live_offset_ids=[],
        )
        assert started.wait(timeout=2.0)

        # While job #1 blocks worker, job #2 queues, job #3 drops job #2 (max_queue=1).
        assert worker.submit(
            frame_idx=2,
            ts_ms=66,
            frame_wh=(100, 100),
            selected_tracks=[t2],
            selected_crops=[c2],
            unencoded_active=[],
            live_offset_ids=[],
        )
        assert (
            worker.submit(
                frame_idx=3,
                ts_ms=99,
                frame_wh=(100, 100),
                selected_tracks=[t3],
                selected_crops=[c3],
                unencoded_active=[],
                live_offset_ids=[],
            )
            is False
        )

        # Advance epoch before releasing job #1 -> stale #1 must NOT invoke on_complete!
        worker.reset_pending()
        gate.set()
        assert worker.drain(timeout_sec=2.0) is True
        assert 1 not in completed_batches

        # Normal job completion + error propagation
        assert worker.submit(
            frame_idx=4,
            ts_ms=132,
            frame_wh=(100, 100),
            selected_tracks=[t2],
            selected_crops=[c2],
            unencoded_active=[],
            live_offset_ids=[],
        )
        assert worker.drain(timeout_sec=2.0) is True
        assert 4 in completed_batches

        mode["fail"] = True
        worker.submit(
            frame_idx=5,
            ts_ms=165,
            frame_wh=(100, 100),
            selected_tracks=[t2],
            selected_crops=[c2],
            unencoded_active=[],
            live_offset_ids=[],
        )
        assert worker.drain(timeout_sec=2.0) is True
        # Subsequent queued success must NOT overwrite an un-popped error.
        mode["fail"] = False
        worker.submit(
            frame_idx=55,
            ts_ms=180,
            frame_wh=(100, 100),
            selected_tracks=[t2],
            selected_crops=[c2],
            unencoded_active=[],
            live_offset_ids=[],
        )
        assert worker.drain(timeout_sec=2.0) is True
        err = worker.pop_last_error()
        assert isinstance(err, AppError) and err.code_str == "CV_VRAM_001"
        assert worker.pop_last_error() is None
        with pytest.raises(ValueError, match="timeout_sec"):
            worker.drain(timeout_sec=0.0)

        # Alive-thread restart rejection + verify _closed_explicitly stays True afterward
        mode["fail"] = False
        gate.clear()
        started.clear()
        worker.submit(
            frame_idx=6,
            ts_ms=198,
            frame_wh=(100, 100),
            selected_tracks=[t1],
            selected_crops=[c1],
            unencoded_active=[],
            live_offset_ids=[],
        )
        assert started.wait(timeout=2.0)
        worker.stop(timeout_sec=0.05)
        with pytest.raises(AppError, match="CV_GROUND_002"):
            worker.start()
        # Verify worker remained explicitly closed even after failed restart attempt
        gate.set()
        time.sleep(0.05)
        with pytest.raises(AppError, match="CV_GROUND_002"):
            worker.submit(
                frame_idx=7,
                ts_ms=231,
                frame_wh=(100, 100),
                selected_tracks=[t2],
                selected_crops=[c2],
                unencoded_active=[],
                live_offset_ids=[],
            )
    finally:
        gate.set()
        worker.stop(timeout_sec=2.0)

    with pytest.raises(AppError, match="CV_GROUND_002"):
        worker.submit(
            frame_idx=8,
            ts_ms=264,
            frame_wh=(100, 100),
            selected_tracks=[t2],
            selected_crops=[c2],
            unencoded_active=[],
            live_offset_ids=[],
        )


def test_hotpath_cmc_cap_prefilter_lag_guard_and_async_embedding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cmc_shapes: list[tuple[int, int]] = []
    laplacian_calls = {"count": 0}
    embed_mode = {"fail": False}

    class _DummyGrounder:
        estimated_vram_mb = 0

        def ground(
            self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[OpenVocabDetection]:
            _ = (frame_bgr, score_threshold)
            return [
                OpenVocabDetection(
                    xyxy=(10.0 + i * 80.0, 20.0, 70.0 + i * 80.0, 100.0),
                    conf=0.95 - i * 0.1,
                    label=prompts[0],
                    prompt_index=0,
                )
                for i in range(4)
            ]

    class _SlowDummyEncoder:
        dim = 8
        estimated_vram_mb = 0

        def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
            time.sleep(0.03)
            if embed_mode["fail"]:
                raise ov_error("CV_VRAM_001", "async embed failure")
            return np.ones((len(crops), 8), dtype=np.float32)

        def encode_text(self, texts: Sequence[str]) -> np.ndarray:
            return np.ones((len(texts), 8), dtype=np.float32)

    orig_lap = cv2.Laplacian

    def _spy_laplacian(src: np.ndarray, ddepth: int, *args: Any, **kwargs: Any) -> np.ndarray:
        laplacian_calls["count"] += 1
        assert ddepth == cv2.CV_32F
        return orig_lap(src, ddepth, *args, **kwargs)

    monkeypatch.setattr(cv2, "Laplacian", _spy_laplacian)

    idx = SemanticVideoIndex(tmp_path / "w9a_hp.sqlite3", embedding_dim=8)
    try:
        cfg = PipelineConfig(
            cam_id="c-w9a",
            embedding_dim=8,
            keyframe_interval=1,
            enable_cmc=True,
            cmc_max_width=320,
            motion_gate=MotionGateConfig(enabled=False),
            max_crops_per_keyframe=2,
            min_crop_size_px=8,
            min_crop_blur_var=0.01,
            async_embedding=True,
            async_grounding=True,
            max_async_lag_frames=5,
        )
        hp = HotPathPipeline(
            cfg,
            grounder=_DummyGrounder(),
            encoder=_SlowDummyEncoder(),
            index=idx,
            tracker_backend="python",
            publish_jpeg=False,
        )

        # Spy CMC estimate: assert capped (320, 180) resolution & verify exact inverse scaling
        assert hp._cmc is not None

        def _fake_cmc_estimate(
            img: np.ndarray,
            *,
            mask_boxes: Any = None,
            frame_id: int = 0,
            ts_ms: int = 0,
        ) -> np.ndarray:
            _ = (mask_boxes, frame_id, ts_ms)
            cmc_shapes.append((int(img.shape[1]), int(img.shape[0])))
            return np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -2.5]], dtype=np.float32)

        monkeypatch.setattr(hp._cmc, "estimate", _fake_cmc_estimate)

        # Non-uniform sharp 1280x720 frame so Laplacian > 0.01
        rng = np.random.default_rng(7)
        frame = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)

        # Frame 0 runs sync grounding + pre-filters 4 tracks to max_crops=2 BEFORE Laplacian,
        # then submits asynchronously (`indexed_count == 0` synchronously, returns immediately).
        res0 = hp.process_frame(VideoFrame(0, 0, frame, "c-w9a"), ["car"])
        assert res0.indexed_count == 0
        assert cmc_shapes[-1] == (320, 180)
        assert laplacian_calls["count"] == 2  # pre-filtered BEFORE blur check!
        # Full-res shift: dx=5/(320/1280)=20.0, dy=-2.5/(180/720)=-10.0
        assert hp._cmc_warp_history[-1][1][0, 2] == pytest.approx(20.0, abs=1e-4)
        assert hp._cmc_warp_history[-1][1][1, 2] == pytest.approx(-10.0, abs=1e-4)

        assert hp._async_embedder is not None
        assert hp._async_embedder.drain(timeout_sec=2.0) is True
        assert hp.async_embed_stats()["indexed_total"] == 2

        # Small <= 480px frame still preserves CMCConfig.downscale (0.5 -> 160x120)
        small_frame = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
        _ = hp._estimate_cmc_capped(small_frame, frame_idx=0, ts_ms=0)
        assert cmc_shapes[-1] == (160, 120)

        # FIFO ordering when empty-crop keyframe follows non-empty keyframe under async_embedding
        reid_frames_seen: list[int] = []
        assert hp._reid is not None
        orig_resolve = hp._reid.resolve_and_update

        def _spy_resolve(*args: Any, **kwargs: Any) -> Any:
            reid_frames_seen.append(int(kwargs["frame_idx"]))
            return orig_resolve(*args, **kwargs)

        monkeypatch.setattr(hp._reid, "resolve_and_update", _spy_resolve)
        hp._async_embedder.submit(
            frame_idx=5,
            ts_ms=165,
            frame_wh=(1280, 720),
            selected_tracks=[_trk(1, (10, 20, 70, 100))],
            selected_crops=[frame[20:100, 10:70]],
            unencoded_active=[],
            live_offset_ids=[],
            class_labels=["car"],
            pipeline_epoch=hp._embed_epoch,
        )
        hp._async_embedder.submit(
            frame_idx=6,
            ts_ms=198,
            frame_wh=(1280, 720),
            selected_tracks=[],
            selected_crops=[],
            unencoded_active=[],
            live_offset_ids=[1],
            class_labels=(),
            pipeline_epoch=hp._embed_epoch,
        )
        assert hp._async_embedder.drain(timeout_sec=2.0) is True
        assert reid_frames_seen == [5, 6]

        # reset_tracking() bumps _embed_epoch so stale pipeline_epoch completions become no-ops
        stale_epoch = hp._embed_epoch
        hp.reset_tracking()
        assert hp._embed_epoch > stale_epoch
        assert (
            hp._on_async_embed_complete(
                EmbedIndexJob(
                    epoch=0,
                    pipeline_epoch=stale_epoch,
                    frame_idx=99,
                    ts_ms=999,
                    frame_wh=(1280, 720),
                    selected_tracks=(_trk(1, (10, 20, 70, 100)),),
                    selected_crops=(),
                    unencoded_active=(),
                    live_offset_ids=(),
                    class_labels=("car",),
                ),
                np.ones((1, 8), dtype=np.float32),
            )
            == 0
        )

        # Frame 1 post-reset runs sync bootstrap; Frame 2 initializes lazy async grounder
        _ = hp.process_frame(VideoFrame(1, 33, frame, "c-w9a"), ["car"])
        _ = hp.process_frame(VideoFrame(2, 66, frame, "c-w9a"), ["car"])
        assert hp._async_grounder is not None

        # Verify max_async_lag_frames drops overly stale detections cleanly
        hp._async_grounder.submit(0, frame, ["car"])
        time.sleep(0.02)
        res_lag = hp.process_frame(VideoFrame(20, 660, frame, "c-w9a"), ["car"])
        assert res_lag.ran_grounder is False

        # Verify run_source() drains async embedder and surfaces CV_VRAM_001 error. Frame 22 only
        # submits crops once frame 20's background result is ready, so wait for it first.
        deadline = time.monotonic() + 5.0
        while True:
            with hp._async_grounder._cond:
                latest = hp._async_grounder._latest_result
            if latest is not None and latest.frame_idx == 20:
                break
            assert time.monotonic() < deadline, "frame 20 grounding result never arrived"
            time.sleep(0.005)
        assert hp.drain_async(timeout_sec=5.0)
        embed_mode["fail"] = True
        with pytest.raises(AppError, match="CV_VRAM_001"):
            hp.run_source([VideoFrame(22, 726, frame, "c-w9a")], ["car"])  # type: ignore[arg-type]

        hp.close()
    finally:
        idx.close()


def test_cuda_preprocess_resize_before_pad_and_openvino_ht_and_imgsz(tmp_path: Path) -> None:
    call_order: list[tuple[str, Any]] = []

    class _SimTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr)

        def to(self, *_a: Any, dtype: Any = None, **_k: Any) -> _SimTensor:
            return _SimTensor(self.arr.astype(dtype)) if dtype is not None else self

        def flip(self, axis: int) -> _SimTensor:
            return _SimTensor(np.flip(self.arr, axis=axis).copy())

        def permute(self, *dims: int) -> _SimTensor:
            return _SimTensor(np.transpose(self.arr, dims))

        def unsqueeze(self, dim: int) -> _SimTensor:
            return _SimTensor(np.expand_dims(self.arr, axis=dim))

        def mul_(self, val: float) -> _SimTensor:
            self.arr = self.arr * val
            return self

        def sub_(self, other: _SimTensor) -> _SimTensor:
            self.arr = self.arr - other.arr
            return self

        def div_(self, other: _SimTensor) -> _SimTensor:
            self.arr = self.arr / other.arr
            return self

        def contiguous(self) -> _SimTensor:
            return _SimTensor(np.ascontiguousarray(self.arr, dtype=np.float32))

    def _interp(x: _SimTensor, *, size: tuple[int, int], **_k: Any) -> _SimTensor:
        call_order.append(("interpolate", size))
        th, tw = size
        n, c, _h, _w = x.arr.shape
        return _SimTensor(np.zeros((n, c, th, tw), dtype=np.float32))

    def _pad(x: _SimTensor, pad: tuple[int, int, int, int], **_k: Any) -> _SimTensor:
        call_order.append(("pad", pad))
        pl, pr, pt, pb = pad
        return _SimTensor(
            np.pad(
                x.arr,
                ((0, 0), (0, 0), (pt, pb), (pl, pr)),
                mode="constant",
                constant_values=float(_k.get("value", 0.0)),
            )
        )

    mock_torch = types.ModuleType("torch")
    mock_torch.float32 = np.float32  # type: ignore[attr-defined]
    mock_torch.from_numpy = lambda arr: _SimTensor(arr)  # type: ignore[attr-defined]
    mock_torch.tensor = lambda data, **_k: _SimTensor(np.asarray(data, dtype=np.float32))  # type: ignore[attr-defined]
    mock_torch.nn = types.SimpleNamespace(  # type: ignore[attr-defined]
        functional=types.SimpleNamespace(pad=_pad, interpolate=_interp)
    )

    bgr = np.zeros((240, 480, 3), dtype=np.uint8)
    out = _preprocess_owlv2_bgr_to_cuda_tensor(
        bgr, size_hw=(64, 64), device="cuda:0", torch_mod=mock_torch
    )
    assert out.arr.shape == (1, 3, 64, 64)
    # Must resize 240x480 -> (32, 64) BEFORE padding bottom by 32!
    assert call_order == [("interpolate", (32, 64)), ("pad", (0, 0, 0, 32))]

    # OpenVinoMultiTensorRunner enable_hyper_threading & EdgeOpenVocabAdapter imgsz_hw override
    configs: list[dict[str, Any]] = []
    with pytest.raises(ValueError, match="enable_hyper_threading"):
        OpenVinoMultiTensorRunner(tmp_path / "m.onnx", enable_hyper_threading="no")  # type: ignore[arg-type]

    onnx_f = tmp_path / "tiny.onnx"
    onnx_f.write_bytes(b"onnx")
    fake_ov = types.ModuleType("openvino")
    fake_ov.Core = lambda: types.SimpleNamespace(  # type: ignore[attr-defined]
        compile_model=lambda _p, _d, cfg: (
            configs.append(dict(cfg))
            or types.SimpleNamespace(
                inputs=[
                    types.SimpleNamespace(
                        get_any_name=lambda: "pixel_values",
                        get_names=lambda: {"pixel_values"},
                        get_element_type=lambda: "float32",
                    )
                ],
                outputs=[
                    types.SimpleNamespace(
                        get_any_name=lambda: "image_feats",
                        get_names=lambda: {"image_feats"},
                    )
                ],
                create_infer_request=lambda: object(),
            )
        )
    )
    runner = OpenVinoMultiTensorRunner(
        onnx_f,
        num_threads=4,
        enable_hyper_threading=False,
        verify_sha256=False,
        ov_mod=fake_ov,
    )
    runner.load()
    assert configs[-1]["ENABLE_HYPER_THREADING"] == "NO"
    assert configs[-1]["INFERENCE_NUM_THREADS"] == "4"
    runner.close()

    edge = EdgeOpenVocabAdapter(
        device="cpu",
        vision_runner=types.SimpleNamespace(metadata={"imgsz_hw": [512, 512]}),
    )
    assert edge._extract_target_hw() == (512, 512)
