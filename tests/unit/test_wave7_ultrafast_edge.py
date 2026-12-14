"""CPU unit tests for Wave 7 Ultra-Fast Edge optimizations."""

from __future__ import annotations

import sys
import threading
import time
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cv_edge_sdk.ingest.protocol import VideoFrame
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.adapters.edge_grounder import EdgeOpenVocabAdapter
from ov_analytics.adapters.owlv2 import _preprocess_owlv2_bgr_to_cuda_tensor
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline import (
    AsyncKeyframeGrounder,
    HotPathPipeline,
)
from ov_analytics.runtime import NullGpuProbe, VramBudgetGovernor
from ov_analytics.schemas import MotionGateConfig, OpenVocabDetection, PipelineConfig


def test_async_keyframe_grounder_lifecycle_drop_and_errors() -> None:
    gate = threading.Event()
    started = threading.Event()

    class _ControlledGrounder:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def ground(
            self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[OpenVocabDetection]:
            _ = score_threshold
            val = int(frame_bgr[0, 0, 0])
            self.calls.append(val)
            if val == 1:
                started.set()
                gate.wait(timeout=2.0)
            if val == 99:
                raise RuntimeError("transient detector boom")
            return [
                OpenVocabDetection(
                    xyxy=(10.0, 10.0, 40.0 + val, 40.0),
                    conf=0.85,
                    label=prompts[0],
                    prompt_index=0,
                )
            ]

    ag = AsyncKeyframeGrounder(
        _ControlledGrounder(),
        governor=VramBudgetGovernor(probe=NullGpuProbe()),
    )
    frame_ok = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(AppError, match="CV_GROUND_003"):
        ag.submit(-1, frame_ok, ["car"])
    with pytest.raises(AppError, match="CV_GROUND_003"):
        ag.submit(0, frame_ok, [])
    with pytest.raises(AppError, match="CV_GROUND_003"):
        ag.submit(0, frame_ok, "car")  # type: ignore[arg-type]
    with pytest.raises(AppError, match="CV_GROUND_003"):
        ag.submit(0, frame_ok, ["car"], score_threshold=True)  # type: ignore[arg-type]
    with pytest.raises(AppError, match="CV_GROUND_003"):
        ag.submit(0, np.zeros((4, 4), dtype=np.uint8), ["car"])

    ag.start()
    try:
        # 1. Slow job #1 blocks worker -> job #2 queued, job #3 drops job #2.
        assert ag.submit(1, np.full((32, 32, 3), 1, dtype=np.uint8), ["car"]) is True
        assert started.wait(timeout=1.0)
        assert ag.submit(2, np.full((32, 32, 3), 2, dtype=np.uint8), ["car"]) is True
        assert ag.submit(3, np.full((32, 32, 3), 3, dtype=np.uint8), ["car"]) is False
        gate.set()

        deadline = time.monotonic() + 2.0
        seen_frames: list[int] = []
        while time.monotonic() < deadline and len(seen_frames) < 2:
            res = ag.poll_result()
            if res is not None:
                seen_frames.append(res.frame_idx)
            time.sleep(0.01)
        assert 3 in seen_frames

        # 2. Failing job increments failed without crashing worker; subsequent job still succeeds.
        assert ag.submit(99, np.full((32, 32, 3), 99, dtype=np.uint8), ["car"]) is True
        time.sleep(0.08)
        assert ag.submit(4, np.full((32, 32, 3), 4, dtype=np.uint8), ["car"]) is True
        deadline = time.monotonic() + 2.0
        got4 = None
        while time.monotonic() < deadline and got4 is None:
            got4 = ag.poll_result()
            time.sleep(0.01)
        assert got4 is not None and got4.frame_idx == 4
        st = ag.stats()
        assert st["dropped"] >= 1
        assert st["failed"] == 1
        assert st["completed"] >= 2

        ag.reset_pending()
        assert ag.poll_result() is None
    finally:
        ag.stop()

    assert ag.stats()["running"] is False
    with pytest.raises(AppError, match="CV_GROUND_002"):
        ag.submit(5, frame_ok, ["car"])


def test_hot_path_crop_cap_async_grounding_and_cmc_warp(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        PipelineConfig(cam_id="c", max_crops_per_keyframe=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PipelineConfig(cam_id="c", async_grounding="yes")  # type: ignore[arg-type]

    # 1. max_crops_per_keyframe prioritizes unmapped Re-ID tracks and preserves overflow tracks.
    encoded_batches: list[int] = []

    class _ThreeDetGrounder:
        def ground(
            self, _frame_bgr: np.ndarray, _prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[OpenVocabDetection]:
            _ = score_threshold
            return [
                OpenVocabDetection(
                    xyxy=(10.0, 10.0, 50.0, 50.0), conf=0.95, label="car", prompt_index=0
                ),
                OpenVocabDetection(
                    xyxy=(70.0, 10.0, 110.0, 50.0), conf=0.80, label="car", prompt_index=0
                ),
                OpenVocabDetection(
                    xyxy=(130.0, 10.0, 160.0, 40.0), conf=0.50, label="car", prompt_index=0
                ),
            ]

    class _SpyEncoder:
        dim = 8

        def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
            encoded_batches.append(len(crops))
            out = np.zeros((len(crops), 8), dtype=np.float32)
            for i in range(len(crops)):
                out[i, i % 8] = 1.0
            return out

        def encode_text(self, texts: Sequence[str]) -> np.ndarray:
            return np.ones((len(texts), 8), dtype=np.float32)

    idx = SemanticVideoIndex(tmp_path / "cap.sqlite3", embedding_dim=8)
    try:
        cfg_cap = PipelineConfig(
            cam_id="c-cap",
            embedding_dim=8,
            keyframe_interval=1,
            enable_cmc=False,
            motion_gate=MotionGateConfig(enabled=False),
            max_crops_per_keyframe=2,
            min_crop_size_px=8,
            min_crop_blur_var=0.0,
        )
        hp_cap = HotPathPipeline(
            cfg_cap,
            grounder=_ThreeDetGrounder(),
            encoder=_SpyEncoder(),
            index=idx,
            tracker_backend="python",
            publish_jpeg=False,
        )
        frame_img = np.full((240, 320, 3), 120, dtype=np.uint8)
        res0 = hp_cap.process_frame(VideoFrame(0, 0, frame_img, "c-cap"), ["car"])
        assert res0.indexed_count == 2
        assert encoded_batches == [2]
        # Track 3 was deferred to unencoded_active on frame 0 -> unknown on frame 1 -> prioritized!
        res1 = hp_cap.process_frame(VideoFrame(1, 33, frame_img, "c-cap"), ["car"])
        assert res1.indexed_count == 2
        hp_cap.close()
    finally:
        idx.close()

    # 2. async_grounding non-blocking execution + CMC affine box projection + close/reset isolation.
    async_gate = threading.Event()

    class _DelayedGrounder:
        def ground(
            self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[OpenVocabDetection]:
            _ = (frame_bgr, score_threshold)
            # First call (sync warmup f0) immediate; subsequent async calls wait cleanly.
            if not async_gate.is_set():
                return [
                    OpenVocabDetection(
                        xyxy=(40.0, 40.0, 100.0, 100.0), conf=0.9, label=prompts[0], prompt_index=0
                    )
                ]
            time.sleep(0.03)
            return [
                OpenVocabDetection(
                    xyxy=(50.0, 50.0, 110.0, 110.0), conf=0.9, label=prompts[0], prompt_index=0
                )
            ]

    idx_a = SemanticVideoIndex(tmp_path / "async.sqlite3", embedding_dim=8)
    try:
        cfg_a = PipelineConfig(
            cam_id="c-async",
            embedding_dim=8,
            keyframe_interval=2,
            enable_cmc=True,
            motion_gate=MotionGateConfig(enabled=False),
            async_grounding=True,
            max_crops_per_keyframe=2,
        )
        hp_a = HotPathPipeline(
            cfg_a,
            grounder=_DelayedGrounder(),
            encoder=_SpyEncoder(),
            index=idx_a,
            tracker_backend="python",
            publish_jpeg=False,
        )
        # Test _warp_detections_since directly with synthetic translation warps
        w1 = np.array([[1.0, 0.0, 12.0], [0.0, 1.0, -5.0]], dtype=np.float32)
        w2 = np.array([[1.0, 0.0, 8.0], [0.0, 1.0, 10.0]], dtype=np.float32)
        hp_a._cmc_warp_history.append((1, w1))
        hp_a._cmc_warp_history.append((2, w2))
        det_sample = OpenVocabDetection(
            xyxy=(40.0, 40.0, 100.0, 100.0), conf=0.9, label="car", prompt_index=0
        )
        warped = hp_a._warp_detections_since(
            [det_sample],
            source_frame_idx=0,
            frame_wh=(320, 240),
        )
        assert warped[0][0] == pytest.approx((60.0, 45.0, 120.0, 105.0), abs=1e-4)
        hp_a._cmc_warp_history.clear()

        frame_img = np.full((240, 320, 3), 120, dtype=np.uint8)
        r0 = hp_a.process_frame(VideoFrame(0, 0, frame_img, "c-async"), ["car"])
        assert r0.ran_grounder is True
        async_gate.set()

        seen_async_update = False
        for i in range(1, 20):
            ri = hp_a.process_frame(VideoFrame(i, i * 33, frame_img, "c-async"), ["car"])
            if ri.ran_grounder:
                seen_async_update = True
            time.sleep(0.01)
        assert seen_async_update is True
        hp_a.reset_tracking()
        hp_a.close()
    finally:
        idx_a.close()


def test_edge_grounder_and_cuda_preprocess_math_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Mock lightweight PyTorch + Transformers for EdgeOpenVocabAdapter in CPU CI.
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr)

        def to(self, *_a: Any, **_k: Any) -> _FakeTensor:
            return self

        def detach(self) -> _FakeTensor:
            return self

        def float(self) -> _FakeTensor:
            return _FakeTensor(self.arr.astype(np.float32))

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = np.float32  # type: ignore[attr-defined]
    fake_torch.bfloat16 = np.float32  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: __import__("contextlib").nullcontext()  # type: ignore[attr-defined]
    fake_torch.is_floating_point = lambda _v: True  # type: ignore[attr-defined]
    fake_torch.tensor = lambda data, **_k: _FakeTensor(np.asarray(data, dtype=np.float32))  # type: ignore[attr-defined]

    class _FakeProc:
        def __call__(self, **_kw: Any) -> dict[str, Any]:
            return {"pixel_values": _FakeTensor(np.zeros((1, 3, 64, 64), dtype=np.float32))}

        @staticmethod
        def post_process_grounded_object_detection(
            *, outputs: Any, **_kw: Any
        ) -> list[dict[str, Any]]:
            _ = outputs
            return [
                {
                    "boxes": _FakeTensor(np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32)),
                    "scores": _FakeTensor(np.array([0.82], dtype=np.float32)),
                    "text_labels": ["car"],
                }
            ]

    class _FakeMod:
        def to(self, *_a: Any, **_k: Any) -> _FakeMod:
            return self

        def eval(self) -> _FakeMod:
            return self

        def __call__(self, **_kw: Any) -> dict[str, Any]:
            return {"logits": np.ones((1, 1))}

    fake_tr = types.ModuleType("transformers")
    fake_tr.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda *_a, **_k: _FakeProc())  # type: ignore[attr-defined]
    fake_tr.AutoModelForZeroShotObjectDetection = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *_a, **_k: _FakeMod()
    )
    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = types.SimpleNamespace(fromarray=lambda arr: arr)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tr)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)

    edge = EdgeOpenVocabAdapter(device="cpu")
    img = np.full((120, 160, 3), 100, dtype=np.uint8)
    with pytest.raises(AppError, match="CV_GROUND_003"):
        edge.ground(img, [])
    with pytest.raises(AppError, match="CV_GROUND_003"):
        edge.ground(np.zeros((16, 16, 3), dtype=np.float32), ["car"])

    dets = edge.ground(img, ["car"], score_threshold=0.25)
    assert len(dets) == 1
    assert dets[0].label == "car" and dets[0].conf == pytest.approx(0.82)
    assert edge.is_loaded is True
    edge.unload()
    assert edge.is_loaded is False

    # 2. Verify _preprocess_owlv2_bgr_to_cuda_tensor input validation cleanly on invalid inputs.
    with pytest.raises(AppError, match="CV_GROUND_003"):
        _preprocess_owlv2_bgr_to_cuda_tensor(
            np.zeros((16, 16, 3), dtype=np.float32), device="cuda:0", torch_mod=fake_torch
        )
    with pytest.raises(AppError, match="CV_GROUND_003"):
        _preprocess_owlv2_bgr_to_cuda_tensor(
            img,
            size_hw=(True, 16),
            device="cuda:0",
            torch_mod=fake_torch,  # type: ignore[arg-type]
        )


def test_wave7_pr18_review_regressions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # (a) Cross-epoch drop on reset_tracking(), CV_VRAM_001 error propagation, and close() guard.
    gate1 = threading.Event()
    started1 = threading.Event()
    mode = {"call": 0, "raise_oom": False}

    class _EpochGrounder:
        def ground(
            self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[OpenVocabDetection]:
            _ = (frame_bgr, prompts, score_threshold)
            mode["call"] += 1
            if mode["call"] == 1:
                return []  # frame 0 synchronous warmup
            if mode["call"] == 2:
                started1.set()
                gate1.wait(timeout=2.0)
                return [
                    OpenVocabDetection(
                        xyxy=(10.0, 10.0, 60.0, 60.0),
                        conf=0.95,
                        label="stale_car",
                        prompt_index=0,
                    )
                ]
            if mode["raise_oom"]:
                from ov_analytics.errors import ov_error

                raise ov_error("CV_VRAM_001", "vram ceiling")
            return []

    class _StubEncoder:
        dim = 8

        def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
            return np.ones((len(crops), 8), dtype=np.float32)

        def encode_text(self, texts: Sequence[str]) -> np.ndarray:
            return np.ones((len(texts), 8), dtype=np.float32)

    idx = SemanticVideoIndex(tmp_path / "epoch_idx.sqlite3", embedding_dim=8)
    try:
        cfg_ep = PipelineConfig(
            cam_id="c-ep",
            embedding_dim=8,
            keyframe_interval=1,
            enable_cmc=False,
            motion_gate=MotionGateConfig(enabled=False),
            async_grounding=True,
        )
        hp = HotPathPipeline(
            cfg_ep,
            grounder=_EpochGrounder(),
            encoder=_StubEncoder(),
            index=idx,
            tracker_backend="python",
            publish_jpeg=False,
        )
        frame = np.full((120, 160, 3), 80, dtype=np.uint8)
        hp.process_frame(VideoFrame(0, 0, frame, "c-ep"), ["car"])
        hp.process_frame(VideoFrame(1, 33, frame, "c-ep"), ["car"])
        assert started1.wait(timeout=2.0)
        hp.reset_tracking()
        gate1.set()
        for i in range(2, 10):
            res = hp.process_frame(VideoFrame(i, i * 33, frame, "c-ep"), ["car"])
            assert all(t.label != "stale_car" for t in res.tracks)
            if i == 3:
                assert hp._async_grounder is not None
                hp._async_grounder.reset_pending()
            time.sleep(0.01)

        # Next submission triggers CV_VRAM_001 and must propagate cleanly.
        mode["raise_oom"] = True
        with pytest.raises(AppError, match="CV_VRAM_001"):
            for i in range(10, 40):
                hp.process_frame(VideoFrame(i, i * 33, frame, "c-ep"), ["car"])
                time.sleep(0.01)

        hp.close()
        with pytest.raises(AppError, match="CV_GROUND_002"):
            hp.process_frame(VideoFrame(99, 999, frame, "c-ep"), ["car"])
    finally:
        idx.close()

    # (b) AsyncKeyframeGrounder alive-thread restart rejection + submit() dtype validation.
    stuck_gate = threading.Event()
    stuck_started = threading.Event()

    class _SlowGrounder:
        def ground(
            self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[OpenVocabDetection]:
            _ = (frame_bgr, prompts, score_threshold)
            stuck_started.set()
            stuck_gate.wait(timeout=2.0)
            return []

    ag = AsyncKeyframeGrounder(_SlowGrounder(), tier_name="hot")  # type: ignore[arg-type]
    with pytest.raises(AppError, match="CV_GROUND_003"):
        ag.submit(0, np.zeros((32, 32, 3), dtype=np.float32), ["car"])
    ag.start()
    try:
        assert ag.submit(0, np.zeros((32, 32, 3), dtype=np.uint8), ["car"]) is True
        assert stuck_started.wait(timeout=2.0)
        ag.stop(timeout_sec=0.05)
        with pytest.raises(AppError, match="CV_GROUND_002"):
            ag.start()
    finally:
        stuck_gate.set()
        ag.stop(timeout_sec=2.0)

    # (c) Valid execution of _preprocess_owlv2_bgr_to_cuda_tensor with mock Torch ops.
    class _CudaSimTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr)

        def to(self, *_a: Any, dtype: Any = None, **_k: Any) -> _CudaSimTensor:
            if dtype is not None:
                return _CudaSimTensor(self.arr.astype(dtype))
            return self

        def flip(self, axis: int) -> _CudaSimTensor:
            return _CudaSimTensor(np.flip(self.arr, axis=axis).copy())

        def permute(self, *dims: int) -> _CudaSimTensor:
            return _CudaSimTensor(np.transpose(self.arr, dims))

        def unsqueeze(self, dim: int) -> _CudaSimTensor:
            return _CudaSimTensor(np.expand_dims(self.arr, axis=dim))

        def mul_(self, val: float) -> _CudaSimTensor:
            self.arr = self.arr * val
            return self

        def sub_(self, other: _CudaSimTensor) -> _CudaSimTensor:
            self.arr = self.arr - other.arr
            return self

        def div_(self, other: _CudaSimTensor) -> _CudaSimTensor:
            self.arr = self.arr / other.arr
            return self

        def contiguous(self) -> _CudaSimTensor:
            return _CudaSimTensor(np.ascontiguousarray(self.arr, dtype=np.float32))

    def _pad(x: _CudaSimTensor, pad: tuple[int, int, int, int], **_k: Any) -> _CudaSimTensor:
        pl, pr, pt, pb = pad
        return _CudaSimTensor(
            np.pad(
                x.arr,
                ((0, 0), (0, 0), (pt, pb), (pl, pr)),
                mode="constant",
                constant_values=float(_k.get("value", 0.0)),
            )
        )

    def _interp(x: _CudaSimTensor, *, size: tuple[int, int], **_k: Any) -> _CudaSimTensor:
        th, tw = size
        n, c, _h, _w = x.arr.shape
        out = np.full((n, c, th, tw), float(x.arr[0, 0, 0, 0]), dtype=np.float32)
        for ch in range(c):
            out[:, ch, :, :] = float(x.arr[0, ch, 0, 0])
        return _CudaSimTensor(out)

    mock_torch = types.ModuleType("torch")
    mock_torch.float32 = np.float32  # type: ignore[attr-defined]
    mock_torch.bfloat16 = np.float32  # type: ignore[attr-defined]
    mock_torch.from_numpy = lambda arr: _CudaSimTensor(arr)  # type: ignore[attr-defined]
    mock_torch.tensor = lambda data, **_k: _CudaSimTensor(np.asarray(data, dtype=np.float32))  # type: ignore[attr-defined]
    mock_torch.nn = types.SimpleNamespace(  # type: ignore[attr-defined]
        functional=types.SimpleNamespace(pad=_pad, interpolate=_interp)
    )

    bgr = np.zeros((16, 24, 3), dtype=np.uint8)
    bgr[:, :, 0] = 255  # Blue -> RGB=(0, 0, 255)
    out_t = _preprocess_owlv2_bgr_to_cuda_tensor(
        bgr, size_hw=(32, 32), device="cuda:0", torch_mod=mock_torch
    )
    assert out_t.arr.shape == (1, 3, 32, 32)
    assert out_t.arr.dtype == np.float32
    assert out_t.arr[0, 0, 0, 0] < 0.0
    assert out_t.arr[0, 2, 0, 0] > 0.0

    # (d) EdgeOpenVocabAdapter: CUDA default estimated_vram_mb=800, legacy torch_dtype & OOM shed.
    mock_torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)  # type: ignore[attr-defined]
    mock_torch.inference_mode = lambda: __import__("contextlib").nullcontext()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", mock_torch)

    def _legacy_from_pretrained(
        model_id: str, *, local_files_only: bool = True, torch_dtype: Any = None
    ) -> Any:
        _ = (model_id, local_files_only, torch_dtype)
        raise RuntimeError("CUDA out of memory")

    fake_tr2 = types.ModuleType("transformers")
    fake_tr2.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda *_a, **_k: object())  # type: ignore[attr-defined]
    fake_tr2.AutoModelForZeroShotObjectDetection = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=_legacy_from_pretrained
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_tr2)

    gov = VramBudgetGovernor(probe=NullGpuProbe())
    edge_cuda = EdgeOpenVocabAdapter(device="cuda:0", governor=gov)
    assert edge_cuda.estimated_vram_mb == 800
    with pytest.raises(AppError, match="CV_VRAM_002"):
        edge_cuda.load()
    assert gov.state == "SHEDDING"
    edge_cuda.unload()
