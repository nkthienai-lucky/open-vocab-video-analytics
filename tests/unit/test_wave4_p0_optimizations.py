"""Unit tests for Wave 4 P0 GPU/CPU/I/O/Accuracy optimizations."""

from __future__ import annotations

import sys
import threading
import time
import types
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from cv_edge_sdk.inference.runner import build_sidecar_meta, sha256_file, write_sidecar_meta
from cv_edge_sdk.ingest.opencv_source import OpenCvVideoSource
from cv_edge_sdk.ingest.protocol import VideoFrame
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from cv_edge_sdk.tracking.types import TrackOutput
from fastapi.testclient import TestClient

from ov_analytics.adapters.owlv2 import Owlv2Adapter
from ov_analytics.adapters.siglip2 import Siglip2Encoder
from ov_analytics.adapters.smolvlm2 import (
    SmolVLM2Adapter,
    _parse_yesno_and_logit_prob,
    _validate_and_sample_frames,
)
from ov_analytics.api import RtspStreamManager, ServiceState, create_app
from ov_analytics.errors import ov_error
from ov_analytics.index.semantic_store import ObservationBatchItem, SemanticVideoIndex
from ov_analytics.pipeline.async_vlm_worker import AsyncVlmWorker
from ov_analytics.pipeline.hot_path import HotPathPipeline
from ov_analytics.pipeline.reid_recovery import AppearanceReIdLinker
from ov_analytics.runtime import NullGpuProbe, Siglip2EdgeVisionEncoder, VramBudgetGovernor
from ov_analytics.schemas import OpenVocabDetection, PipelineConfig, UnifiedTrackerConfig


def _install_fake_owlv2_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    embed_dim: int = 8,
) -> dict[str, Any]:
    state: dict[str, Any] = {"empty_cache_calls": 0, "text_batches": []}

    class _FakeTensor:
        def __init__(self, arr: np.ndarray, device: str = "cpu", dtype: Any = np.float32) -> None:
            self.arr = np.asarray(arr)
            self.device = device
            self.dtype = dtype

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(int(d) for d in self.arr.shape)

        def to(self, *args: Any, **kwargs: Any) -> _FakeTensor:
            dev = (
                args[0] if args and isinstance(args[0], str) else kwargs.get("device", self.device)
            )
            dt = kwargs.get("dtype", self.dtype)
            if dt is not None and np.issubdtype(self.arr.dtype, np.floating):
                arr_out = self.arr.astype(dt)
            else:
                arr_out = self.arr
            return _FakeTensor(arr_out, device=str(dev), dtype=dt)

        def reshape(self, *shape: int) -> _FakeTensor:
            return _FakeTensor(self.arr.reshape(shape), device=self.device, dtype=self.dtype)

        def norm(self, dim: int = -1, keepdim: bool = False) -> _FakeTensor:
            return _FakeTensor(
                np.linalg.norm(self.arr, axis=dim, keepdims=keepdim),
                device=self.device,
                dtype=self.dtype,
            )

        def clamp(self, min: float = 1e-6) -> _FakeTensor:  # noqa: A002
            return _FakeTensor(np.maximum(self.arr, min), device=self.device, dtype=self.dtype)

        def mean(self, dim: int = -1) -> _FakeTensor:
            return _FakeTensor(np.mean(self.arr, axis=dim), device=self.device, dtype=self.dtype)

        def __truediv__(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(self.arr / other.arr, device=self.device, dtype=self.dtype)

        def __mul__(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(self.arr * other.arr, device=self.device, dtype=self.dtype)

        def __gt__(self, other: int) -> _FakeTensor:
            return _FakeTensor(self.arr > other, device=self.device, dtype=bool)

        def __getitem__(self, idx: object) -> _FakeTensor:
            return _FakeTensor(self.arr[idx], device=self.device, dtype=self.dtype)

        def is_floating_point(self) -> bool:
            return bool(np.issubdtype(self.arr.dtype, np.floating))

        def detach(self) -> _FakeTensor:
            return self

        def float(self) -> _FakeTensor:
            return _FakeTensor(self.arr.astype(np.float32), device=self.device, dtype=np.float32)

        def cpu(self) -> _FakeTensor:
            return _FakeTensor(self.arr, device="cpu", dtype=self.dtype)

        def numpy(self) -> np.ndarray:
            return self.arr

    class _FakeTorch:
        float32 = np.float32
        bfloat16 = np.float32
        float16 = np.float16

        class cuda:  # noqa: N801
            @staticmethod
            def is_available() -> bool:
                return False

            @staticmethod
            def empty_cache() -> None:
                state["empty_cache_calls"] += 1

        @staticmethod
        def inference_mode() -> Any:
            class _Ctx:
                def __enter__(self) -> None:
                    return None

                def __exit__(self, *_args: object) -> None:
                    return None

            return _Ctx()

        @staticmethod
        def tensor(val: Any, device: str = "cpu") -> _FakeTensor:
            return _FakeTensor(np.asarray(val), device=device)

        @staticmethod
        def from_numpy(arr: np.ndarray) -> _FakeTensor:
            return _FakeTensor(arr, device="cpu")

        @staticmethod
        def reshape(t: _FakeTensor, shape: tuple[int, ...]) -> _FakeTensor:
            return t.reshape(*shape)

    class _FakeInnerOwlv2:
        def __init__(self) -> None:
            self.vision_model = object()

        def get_text_features(self, *, input_ids: _FakeTensor, **_kwargs: Any) -> _FakeTensor:
            n = input_ids.shape[0]
            base = np.arange(1, n * embed_dim + 1, dtype=np.float32).reshape(n, embed_dim)
            return _FakeTensor(base)

    class _FakeModel:
        def __init__(self) -> None:
            self.owlv2 = _FakeInnerOwlv2()
            self.box_head = object()

        def to(self, *_args: Any, **_kwargs: Any) -> _FakeModel:
            return self

        def eval(self) -> None:
            return None

        def class_predictor(
            self,
            image_feats: _FakeTensor,
            query_embeds: _FakeTensor,
            _query_mask: _FakeTensor,
        ) -> tuple[_FakeTensor, None]:
            b, q = image_feats.shape[0], query_embeds.shape[1]
            return _FakeTensor(np.ones((b, 4, q), dtype=np.float32)), None

    class _FakeProcessor:
        def __call__(
            self, *, text: Any = None, images: Any = None, **_kwargs: Any
        ) -> dict[str, Any]:
            if text is not None:
                prompts = text[0]
                state["text_batches"].append(list(prompts))
                return {"input_ids": _FakeTensor(np.ones((len(prompts), 4), dtype=np.int64))}
            _ = images
            return {"pixel_values": _FakeTensor(np.zeros((1, 3, 960, 960), dtype=np.float32))}

        @staticmethod
        def post_process_grounded_object_detection(
            *, outputs: Any, **_kwargs: Any
        ) -> list[dict[str, Any]]:
            q = outputs.logits.shape[-1]
            boxes = [[10.0 + i * 60.0, 10.0, 50.0 + i * 60.0, 50.0] for i in range(q)]
            return [
                {
                    "boxes": _FakeTensor(np.array(boxes, dtype=np.float32)),
                    "scores": _FakeTensor(np.array([0.8] * q)),
                    "text_labels": list(range(q)),
                }
            ]

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForZeroShotObjectDetection = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *_a, **_kw: _FakeModel()
    )
    fake_tf.AutoProcessor = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *_a, **_kw: _FakeProcessor()
    )
    fake_tf_owl = types.ModuleType("transformers.models.owlv2.modeling_owlv2")
    fake_tf_owl.Owlv2ObjectDetectionOutput = types.SimpleNamespace  # type: ignore[attr-defined]
    fake_img = types.ModuleType("PIL.Image")
    fake_img.fromarray = lambda arr: arr  # type: ignore[attr-defined]
    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = fake_img  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "transformers.models.owlv2.modeling_owlv2", fake_tf_owl)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_img)
    state["fake_tensor_cls"] = _FakeTensor
    return state


def test_owlv2_prunes_vision_submodules_uses_gpu_tensors_and_prompt_ensembling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_fake_owlv2_env(monkeypatch, embed_dim=8)
    tensor_cls = state["fake_tensor_cls"]

    class _GpuTensorSpyRunner:
        backend_name = "trt_fp16"
        input_names = ("pixel_values",)
        output_names = ("image_feats", "pred_boxes")

        def __init__(self) -> None:
            self.gpu_calls = 0

        def infer(self, _inputs: Any, *, check_finite: bool = True) -> dict[str, np.ndarray]:
            raise AssertionError("Expected zero-copy infer_gpu_tensors() path instead of infer()")

        def infer_gpu_tensors(self, inputs: dict[str, Any]) -> dict[str, Any]:
            self.gpu_calls += 1
            assert inputs["pixel_values"].shape == (1, 3, 960, 960)
            return {
                "image_feats": tensor_cls(np.ones((1, 4, 8), dtype=np.float32), device="cpu"),
                "pred_boxes": tensor_cls(np.zeros((1, 4, 4), dtype=np.float32), device="cpu"),
            }

        def close(self) -> None:
            return None

    spy = _GpuTensorSpyRunner()
    adapter = Owlv2Adapter(device="cpu", vision_runner=spy, enable_prompt_ensembling=True)
    dets = adapter.ground(np.zeros((120, 160, 3), dtype=np.uint8), ["car", "person"])
    assert spy.gpu_calls == 1
    assert len(dets) == 2
    assert not hasattr(adapter._model.owlv2, "vision_model")
    assert not hasattr(adapter._model, "box_head")
    # 2 classes x 2 prompt templates = 4 text prompts encoded once and cached.
    assert len(state["text_batches"]) == 1
    assert len(state["text_batches"][0]) == 4
    assert state["text_batches"][0][0] == "a photo of a car"


def test_siglip2_lru_text_cache_and_edge_graph_l2_skip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    encode_calls = {"n": 0}

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr

        def to(self, *_args: Any, **_kwargs: Any) -> _FakeTensor:
            return self

        def detach(self) -> _FakeTensor:
            return self

        def float(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

    class _FakeTorch:
        bfloat16 = np.float32

        class cuda:  # noqa: N801
            @staticmethod
            def is_available() -> bool:
                return False

            @staticmethod
            def empty_cache() -> None:
                return None

        Tensor = _FakeTensor

        @staticmethod
        def inference_mode() -> Any:
            class _Ctx:
                def __enter__(self) -> None:
                    return None

                def __exit__(self, *_a: object) -> None:
                    return None

            return _Ctx()

    class _FakeSiglipModel:
        logit_scale = None
        logit_bias = None

        def to(self, *_a: Any, **_kw: Any) -> _FakeSiglipModel:
            return self

        def eval(self) -> None:
            return None

        def get_text_features(self, *, input_ids: _FakeTensor, **_kw: Any) -> _FakeTensor:
            encode_calls["n"] += 1
            n = input_ids.arr.shape[0]
            out = np.arange(1, n * 8 + 1, dtype=np.float32).reshape(n, 8)
            return _FakeTensor(out)

    class _FakeProc:
        def __call__(self, *, text: list[str], **_kw: Any) -> dict[str, Any]:
            return {"input_ids": _FakeTensor(np.ones((len(text), 4), dtype=np.int64))}

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModel = types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakeSiglipModel())  # type: ignore[attr-defined]
    fake_tf.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakeProc())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    enc = Siglip2Encoder(device="cpu", text_cache_size=2)
    enc._dim = 8
    v1 = enc.encode_text(["red car", "person"])
    assert encode_calls["n"] == 1
    # Querying a subset hits per-string cache (0 additional model calls).
    v2 = enc.encode_text(["person"])
    assert encode_calls["n"] == 1
    assert np.allclose(v2[0], v1[1])
    # Returned array is a defensive copy.
    v2[0, 0] = 999.0
    assert not np.isclose(enc.encode_text(["person"])[0, 0], 999.0)
    # LRU evicts oldest when exceeding cache capacity=2.
    _ = enc.encode_text(["bus"])
    assert encode_calls["n"] == 2
    enc.unload()
    assert len(enc._text_cache) == 0

    # Siglip2EdgeVisionEncoder reads l2_normalized=True from sidecar & skips l2_normalize_rows.
    fake_engine = tmp_path / "sig.engine"
    fake_engine.write_bytes(b"ENG")
    base_meta = build_sidecar_meta(precision="fp16", engine_sha256=sha256_file(fake_engine))
    write_sidecar_meta(fake_engine, {**base_meta, "l2_normalized": True})
    import ov_analytics.runtime.siglip2_edge as s2_edge

    l2_calls = {"n": 0}
    orig_l2 = s2_edge.l2_normalize_rows

    def _spy_l2(arr: np.ndarray) -> np.ndarray:
        l2_calls["n"] += 1
        return orig_l2(arr)

    monkeypatch.setattr(s2_edge, "l2_normalize_rows", _spy_l2)
    scale = np.float32(1.0 / np.sqrt(8.0))
    fake_runner = types.SimpleNamespace(
        infer=lambda batch: np.ones((batch.shape[0], 8), dtype=np.float32) * scale
    )
    edge = Siglip2EdgeVisionEncoder(fake_engine, backend="trt_fp16", dim=8, strict_meta=True)
    edge._load_calibration_from_sidecar()
    edge._runner = fake_runner
    out = edge.encode_preprocessed_nchw(np.zeros((2, 3, 224, 224), dtype=np.float32))
    assert out.shape == (2, 8)
    assert l2_calls["n"] == 0


def test_smolvlm2_sdpa_cached_ids_max_tokens_2_threshold_and_motion_diverse_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_kwargs: list[dict[str, Any]] = []
    seen_generate: list[dict[str, Any]] = []

    class _FakeTokenizer:
        def __init__(self) -> None:
            self.encode_calls = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            self.encode_calls += 1
            if "yes" in text.lower():
                return [10]
            return [20]

    tok = _FakeTokenizer()

    class _FakeVlmModel:
        def to(self, *_a: Any, **_kw: Any) -> _FakeVlmModel:
            return self

        def eval(self) -> None:
            return None

        def generate(self, **kwargs: Any) -> Any:
            seen_generate.append(kwargs)
            logits = np.zeros((1, 25), dtype=np.float32)
            # p_yes ~ 0.62 -> below custom yes_threshold=0.75, above 0.5
            logits[0, 10] = 2.5
            logits[0, 20] = 2.0
            score_row = [
                types.SimpleNamespace(item=lambda v=val: float(v)) for val in (logits[0]).tolist()
            ]
            return types.SimpleNamespace(
                sequences=np.array([[10]], dtype=np.int64),
                scores=[score_row],
            )

    class _FakeProc:
        def __init__(self) -> None:
            self.tokenizer = tok

        def apply_chat_template(self, *_a: Any, **_kw: Any) -> str:
            return "prompt"

        def __call__(self, **_kw: Any) -> dict[str, Any]:
            return {"input_ids": np.ones((1, 1), dtype=np.int64)}

        def batch_decode(self, *_a: Any, **_kw: Any) -> list[str]:
            return ["Yes"]

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = np.float32  # type: ignore[attr-defined]
    fake_torch.bfloat16 = np.float32  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)  # type: ignore[attr-defined]
    fake_torch.is_floating_point = lambda _v: False  # type: ignore[attr-defined]
    fake_torch.inference_mode = nullcontext  # type: ignore[attr-defined]

    def _from_pretrained(_mid: str, **kwargs: Any) -> _FakeVlmModel:
        seen_kwargs.append(dict(kwargs))
        return _FakeVlmModel()

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForImageTextToText = types.SimpleNamespace(from_pretrained=_from_pretrained)  # type: ignore[attr-defined]
    fake_tf.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakeProc())  # type: ignore[attr-defined]
    fake_img = types.ModuleType("PIL.Image")
    fake_img.fromarray = lambda arr: arr  # type: ignore[attr-defined]
    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = fake_img  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_img)

    # Motion-diverse sampling picks active frames instead of blank static duplicates.
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(8)]
    frames[3][10:50, 10:50] = 240  # burst of motion at idx 3
    sampled = _validate_and_sample_frames(
        frames, max_frames=4, max_image_size=64, motion_diverse=True
    )
    assert len(sampled) == 4
    assert any(np.mean(f) > 50.0 for f in sampled)

    vlm = SmolVLM2Adapter(
        device="cpu",
        quantization="fp32",
        response_format="vqa_yesno",
        yes_threshold=0.75,
        motion_diverse_sampling=True,
    )
    res = vlm.verify_event("ev-w4", frames[:4], "Is motion visible?")
    assert seen_kwargs[0]["attn_implementation"] == "sdpa"
    assert seen_generate[0]["max_new_tokens"] == 2
    assert tok.encode_calls == 8  # encoded once at load(), zero re-encode per verify_event
    assert res.verified is False  # p_yes ~= 0.622 < 0.75 threshold

    # Direct threshold check with cached IDs
    raw_logits = [0.0] * 10 + [2.5] + [0.0] * 9 + [2.0]
    parsed = _parse_yesno_and_logit_prob(
        "Yes",
        event_id="ev-thr",
        scores=[[types.SimpleNamespace(item=lambda v=val: v) for val in raw_logits]],
        cached_yes_no_ids=([10], [20]),
        yes_threshold=0.60,
    )
    assert parsed.verified is True


def test_hot_path_calibration_sync_crop_margin_lazy_jpeg_and_coasting_reid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Calibration sync + crop_context_margin + subscriber-gated cv2.imencode
    class _CalEncoder:
        dim = 8
        logit_scale = 14.5
        logit_bias = -3.25

        def __init__(self) -> None:
            self.crops_shapes: list[tuple[int, ...]] = []

        def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
            self.crops_shapes = [tuple(c.shape) for c in crops_bgr]
            v = np.zeros((len(crops_bgr), 8), dtype=np.float32)
            v[:, 0] = 1.0
            return v

        def encode_text(self, texts: Sequence[str]) -> np.ndarray:
            return np.ones((len(texts), 8), dtype=np.float32)

    class _BoxGrounder:
        def ground(
            self, _frame_bgr: np.ndarray, _prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[OpenVocabDetection]:
            _ = score_threshold
            return [
                OpenVocabDetection(
                    xyxy=(100.0, 100.0, 200.0, 200.0),
                    conf=0.9,
                    label="car",
                    prompt_index=0,
                )
            ]

    imencode_calls = {"n": 0}
    orig_imencode = cv2.imencode

    def _spy_imencode(*args: Any, **kwargs: Any) -> Any:
        imencode_calls["n"] += 1
        return orig_imencode(*args, **kwargs)

    monkeypatch.setattr(cv2, "imencode", _spy_imencode)

    idx = SemanticVideoIndex(tmp_path / "hp.sqlite3", embedding_dim=8, gallery_backend="python")
    enc = _CalEncoder()
    hub = LiveFrameHub()
    cfg = PipelineConfig.for_open_vocab(
        "cam-w4",
        keyframe_interval=1,
        embedding_dim=8,
        enable_cmc=False,
        adaptive_keyframe_stride=False,
        min_crop_blur_var=0.0,
    )
    hp = HotPathPipeline(
        cfg,
        grounder=_BoxGrounder(),
        encoder=enc,
        index=idx,
        live_hub=hub,
        tracker_backend="python",
        publish_jpeg=True,
        always_publish_jpeg=False,
        crop_context_margin=0.20,
    )
    try:
        assert idx._logit_scale == pytest.approx(14.5)
        assert idx._logit_bias == pytest.approx(-3.25)

        frame = VideoFrame(
            frame_idx=0,
            ts_ms=40,
            frame_bgr=np.full((300, 400, 3), 80, dtype=np.uint8),
            cam_id="cam-w4",
        )
        hp.process_frame(frame, ["car"])
        # 100x100 bbox + 20% context margin -> 120x120 crop.
        assert enc.crops_shapes == [(120, 120, 3)]
        assert imencode_calls["n"] == 0

        with hub.subscribe():
            frame2 = VideoFrame(
                frame_idx=1,
                ts_ms=80,
                frame_bgr=np.full((300, 400, 3), 120, dtype=np.uint8),
                cam_id="cam-w4",
            )
            hp.process_frame(frame2, ["car"])
        assert imencode_calls["n"] == 1
    finally:
        idx.close()

    # Quality-weighted EMA & decayed class voting in AppearanceReIdLinker
    linker = AppearanceReIdLinker(cos_threshold=0.78, max_gap_frames=10, ema_alpha=0.30)
    e0 = np.zeros(8, dtype=np.float32)
    e0[0] = 1.0
    e_noisy = np.zeros(8, dtype=np.float32)
    e_noisy[0] = 0.2
    e_noisy[1] = 0.98
    for fidx in range(4):
        trk_f = TrackOutput(
            track_id=1,
            xyxy=(10.0, 10.0, 110.0, 110.0),
            conf=0.95,
            class_id=0,
            age_frames=fidx + 1,
            time_since_update=0,
            hits=fidx + 1,
            foot_xy=(60.0, 110.0),
            is_occluded=False,
        )
        linker.resolve_and_update(
            [trk_f],
            np.stack([e0]),
            frame_idx=fidx,
            frame_wh=(640, 480),
        )
    # 1-frame noisy flip to class_id=2 with low conf does NOT flip dominant class_id=0.
    noisy_trk = TrackOutput(
        track_id=1,
        xyxy=(10.0, 10.0, 80.0, 80.0),
        conf=0.15,
        class_id=2,
        age_frames=5,
        time_since_update=0,
        hits=5,
        foot_xy=(45.0, 80.0),
        is_occluded=False,
    )
    linker.resolve_and_update(
        [noisy_trk],
        np.stack([e_noisy]),
        frame_idx=4,
        frame_wh=(640, 480),
    )
    assert linker._active[1].class_id == 0
    assert linker._active[1].ema_embedding[0] > 0.9

    # Verify coasting track (not in live_raw_ids) is eligible for immediate Re-ID recovery.
    linker.resolve_and_update(
        [],
        np.empty((0, 8), dtype=np.float32),
        frame_idx=5,
        frame_wh=(640, 480),
        live_raw_ids=[],
    )
    spawn_trk = TrackOutput(
        track_id=99,
        xyxy=(14.0, 10.0, 114.0, 110.0),
        conf=0.9,
        class_id=0,
        age_frames=1,
        time_since_update=0,
        hits=1,
        foot_xy=(64.0, 110.0),
        is_occluded=False,
    )
    rec = linker.resolve_and_update(
        [spawn_trk],
        np.stack([e0]),
        frame_idx=6,
        frame_wh=(640, 480),
        live_raw_ids=[],
    )
    assert [t.track_id for t in rec] == [1]


def test_semantic_store_indexes_counters_vlm_backoff_and_stream_p95_p99(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "idx_w4.sqlite3"
    idx = SemanticVideoIndex(
        db_path,
        embedding_dim=8,
        gallery_backend="python",
        retention_max_observations=100,
    )
    try:
        rows = idx._db.fetchall(
            "SELECT name FROM sqlite_master WHERE type='index' "
            "AND tbl_name IN ('observations', 'tracks', 'mask_events', 'vlm_verifications')"
        )
        index_names = {str(r[0]) for r in rows}
        assert {"idx_obs_track_ts", "idx_tracks_cam_ts", "idx_vlm_ts"}.issubset(index_names)

        emb = np.zeros(8, dtype=np.float32)
        emb[0] = 1.0
        batch = [
            ObservationBatchItem(
                track_id=1 + (i % 3),
                cam_id="cam0",
                class_label="car",
                frame_idx=i,
                ts_ms=i * 10,
                bbox_xyxy=(1.0, 1.0, 10.0, 10.0),
                conf=0.9,
                embedding=emb,
            )
            for i in range(105)
        ]
        idx.upsert_observations_batch(batch)
        # Batch slack=10 prunes down to 90 (<= 100 cap).
        assert idx.observation_count() == 90
        assert idx.track_count() == 3

        # Failed atomic batch must leave cached counters consistent.
        bad_emb = np.zeros(8, dtype=np.float32)
        with pytest.raises(AppError):
            idx.upsert_observation(
                track_id=99,
                cam_id="cam0",
                class_label="car",
                frame_idx=999,
                ts_ms=9990,
                bbox_xyxy=(1.0, 1.0, 10.0, 10.0),
                conf=0.9,
                embedding=bad_emb,
            )
        assert idx.observation_count() == 90
        assert idx.track_count() == 3
    finally:
        idx.close()

    # Exponential backoff timing check via AsyncVlmWorker._verify_with_vram_retry
    attempt_times: list[float] = []

    class _FlakyVlm:
        def load(self) -> None:
            return None

        def unload(self) -> None:
            return None

        def verify_event(
            self, event_id: str, frames_bgr: Sequence[np.ndarray], question: str
        ) -> Any:
            _ = (event_id, frames_bgr, question)
            attempt_times.append(time.monotonic())
            if len(attempt_times) < 3:
                raise ov_error("CV_VRAM_001", "VRAM busy")
            from ov_analytics.schemas import VlmVerificationOutput

            return VlmVerificationOutput(
                event_id="ev-backoff",
                verified=True,
                confidence=0.9,
                reasoning="ok",
            )

    worker = AsyncVlmWorker(_FlakyVlm(), vram_retry_attempts=2, vram_retry_delay_sec=0.02)
    worker.start()
    try:
        clip = [np.zeros((16, 16, 3), dtype=np.uint8)]
        out = worker.submit("ev-backoff", clip, "ok?").result(timeout=2.0)
        assert out.verified is True
        d0 = attempt_times[1] - attempt_times[0]
        d1 = attempt_times[2] - attempt_times[1]
        assert d1 > d0 * 1.4
    finally:
        worker.stop()

    # RtspStreamManager p95/p99 + PrometheusMetricsBuilder + lazy snapshot fallback
    mp4 = tmp_path / "p95.mp4"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 64))
    for i in range(10):
        writer.write(np.full((64, 64, 3), (i * 20) % 255, dtype=np.uint8))
    writer.release()

    class _ZeroGrounder:
        def ground(self, *_a: Any, **_kw: Any) -> list[OpenVocabDetection]:
            return []

    class _ZeroEnc:
        dim = 8

        def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
            return np.zeros((len(crops), 8), dtype=np.float32)

        def encode_text(self, texts: Sequence[str]) -> np.ndarray:
            return np.ones((len(texts), 8), dtype=np.float32)

    idx2 = SemanticVideoIndex(tmp_path / "idx2.sqlite3", embedding_dim=8, gallery_backend="python")
    hub2 = LiveFrameHub()
    hp2 = HotPathPipeline(
        PipelineConfig(cam_id="cam-p95", embedding_dim=8, tracker=UnifiedTrackerConfig()),
        grounder=_ZeroGrounder(),
        encoder=_ZeroEnc(),
        index=idx2,
        live_hub=hub2,
        tracker_backend="python",
        publish_jpeg=True,
        always_publish_jpeg=False,
    )
    src = OpenCvVideoSource(mp4, cam_id="cam-p95")
    mgr = RtspStreamManager(src, hp2, prompts=["car"], max_frames=10, max_buffered_frames=4)
    state_api = ServiceState(
        cam_id="cam-p95",
        index=idx2,
        text_encoder=_ZeroEnc(),
        live_hub=hub2,
        stream_manager=mgr,
        governor=VramBudgetGovernor(probe=NullGpuProbe()),
        probe=NullGpuProbe(),
        manage_lifecycle=False,
    )
    app = create_app(state_api)
    try:
        with TestClient(app) as client:
            mgr.start()
            deadline = time.monotonic() + 3.0
            while (mgr.is_running or mgr.status()["frames_processed"] < 10) and (
                time.monotonic() < deadline
            ):
                time.sleep(0.02)
            st = client.get("/api/v1/stream/status").json()
            assert st["frames_processed"] == 10
            assert st["p95_compute_ms"] >= 0.0
            assert st["p99_compute_ms"] >= st["p95_compute_ms"]
            mx = client.get("/metrics").text
            assert "ov_stream_p95_compute_ms" in mx
            assert "ov_stream_p99_compute_ms" in mx
            # Lazy snapshot fallback encodes from buffer when always_publish_jpeg=False.
            snap = client.get("/api/v1/live/snapshot", params={"include_frame": True}).json()
            assert len(snap["payload"]["jpeg_b64"]) > 50

            # Major #1 regression check: MJPEG after pre-subscribe jpeg_bytes=None frames
            # must NOT close in 0ms; it waits timeout_sec and streams newly published JPEG.
            ok_img, jpg_buf = cv2.imencode(".jpg", np.zeros((32, 32, 3), dtype=np.uint8))
            assert ok_img
            jpg_raw = jpg_buf.tobytes()

            def _pub_delayed() -> None:
                time.sleep(0.08)
                hub2.publish({"cam_id": "cam-p95", "frame_idx": 999}, jpeg_bytes=jpg_raw)

            pub_t = threading.Thread(target=_pub_delayed, daemon=True)
            pub_t.start()
            with client.stream(
                "GET",
                "/api/v1/live/mjpeg",
                params={"max_frames": 1, "timeout_sec": 0.4},
            ) as mjpeg_resp:
                assert mjpeg_resp.status_code == 200
                body = b"".join(mjpeg_resp.iter_bytes())
            pub_t.join(timeout=2.0)
            assert body.count(b"--frame\r\n") == 1
    finally:
        idx2.close()


def test_wave4_review_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. Owlv2 CV_MODEL_003 OOM shed + unload -> reload + CV_MODEL_002 missing key
    _install_fake_owlv2_env(monkeypatch, embed_dim=8)
    gov = VramBudgetGovernor(probe=NullGpuProbe())
    shed_calls = {"n": 0}

    class _OomRunner:
        backend_name = "trt_fp16"
        input_names = ("pixel_values",)
        output_names = ("image_feats", "pred_boxes")

        def infer_gpu_tensors(self, _inputs: dict[str, Any]) -> dict[str, Any]:
            raise ov_error("CV_MODEL_003", "CUDA out of memory")

        def close(self) -> None:
            return None

    owl_oom = Owlv2Adapter(device="cpu", governor=gov, vision_runner=_OomRunner())
    orig_shed = gov.record_oom_shedding

    def _spy_shed(exc: BaseException) -> None:
        shed_calls["n"] += 1
        orig_shed(exc)

    monkeypatch.setattr(gov, "record_oom_shedding", _spy_shed)
    with pytest.raises(AppError) as exc_oom:
        owl_oom.ground(np.zeros((64, 64, 3), dtype=np.uint8), ["car"])
    assert exc_oom.value.code_str == "CV_MODEL_003"
    assert shed_calls["n"] == 1
    assert not owl_oom.is_loaded

    # Non-finite backoff delay & non-bool graph_l2_normalized validation
    with pytest.raises(ValueError, match="finite"):
        AsyncVlmWorker(types.SimpleNamespace(), vram_retry_delay_sec=float("nan"))
    with pytest.raises(TypeError, match="graph_l2_normalized"):
        Siglip2EdgeVisionEncoder(
            tmp_path / "x.engine",
            graph_l2_normalized="false",  # type: ignore[arg-type]
        )

    # Duplicate INSERT OR REPLACE & mask/vlm/prune counters consistency
    idx = SemanticVideoIndex(tmp_path / "cnt.sqlite3", embedding_dim=8, gallery_backend="python")
    try:
        emb = np.zeros(8, dtype=np.float32)
        emb[0] = 1.0
        idx.upsert_observation(
            track_id=1,
            cam_id="c0",
            class_label="car",
            frame_idx=0,
            ts_ms=100,
            bbox_xyxy=(1.0, 1.0, 20.0, 20.0),
            conf=0.9,
            embedding=emb,
        )
        # Re-upserting same (cam_id, track_id, frame_idx) must NOT inflate obs_count.
        idx.upsert_observation(
            track_id=1,
            cam_id="c0",
            class_label="car",
            frame_idx=0,
            ts_ms=100,
            bbox_xyxy=(2.0, 2.0, 21.0, 21.0),
            conf=0.95,
            embedding=emb,
        )
        assert idx.observation_count() == 1
        assert idx.track_count() == 1
        from ov_analytics.masks.rle import encode_mask_rle
        from ov_analytics.schemas import TrackMaskRecord, VlmVerificationOutput

        rle = encode_mask_rle(np.ones((4, 4), dtype=np.uint8))
        idx.record_mask_event(
            event_id="m1",
            cam_id="c0",
            record=TrackMaskRecord(
                track_id=1, frame_idx=0, ts_ms=100, class_label="car", mask_rle=rle
            ),
        )
        idx.record_mask_event(
            event_id="m1",
            cam_id="c0",
            record=TrackMaskRecord(
                track_id=1, frame_idx=0, ts_ms=100, class_label="car", mask_rle=rle
            ),
        )
        assert idx.mask_event_count() == 1
        idx.record_vlm_verification(
            output=VlmVerificationOutput(
                event_id="v1", verified=True, confidence=0.8, reasoning="ok"
            ),
            created_ts_ms=100,
        )
        idx.record_vlm_verification(
            output=VlmVerificationOutput(
                event_id="v1", verified=False, confidence=0.9, reasoning="upd"
            ),
            created_ts_ms=100,
        )
        assert idx.vlm_verification_count() == 1
        idx.prune_older_than(200)
        assert idx.observation_count() == 0
        assert idx.track_count() == 0
        assert idx.mask_event_count() == 0
        assert idx.vlm_verification_count() == 0
    finally:
        idx.close()
