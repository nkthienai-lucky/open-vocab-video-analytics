"""CPU-verifiable unit tests for Wave 2: Multimodal Accuracy & Calibration."""

from __future__ import annotations

import builtins
import math
import sys
import threading
import types
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cv_edge_sdk.inference.runner import build_sidecar_meta, write_sidecar_meta
from cv_edge_sdk.ingest.motion_gate import MotionGateConfig
from cv_edge_sdk.ingest.protocol import VideoFrame
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.tracking.types import TrackOutput

from ov_analytics.adapters import Sam2VideoTrackerAdapter, Siglip2Encoder, SmolVLM2Adapter
from ov_analytics.adapters.siglip2 import export_siglip2_vision_onnx
from ov_analytics.adapters.smolvlm2 import _parse_yesno_and_logit_prob
from ov_analytics.api import RtspStreamManager
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.masks.rle import decode_mask_rle
from ov_analytics.pipeline import HotPathPipeline, teacher_output_to_soft_prob
from ov_analytics.runtime.siglip2_edge import Siglip2EdgeVisionEncoder
from ov_analytics.schemas import (
    BoxPromptSpec,
    NaturalLanguageQuery,
    PipelineConfig,
    PointPromptSpec,
    VlmVerificationOutput,
)


def _unit(idx: int, dim: int = 8) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    return v


def test_semantic_store_track_deduplication(tmp_path: Path) -> None:
    idx = SemanticVideoIndex(tmp_path / "dedup.db", embedding_dim=8, gallery_backend="python")
    try:
        q_vec = _unit(0)
        # Empty index returns [] cleanly even when deduplicate_tracks=True.
        assert (
            SemanticVideoIndex(
                tmp_path / "empty.db", embedding_dim=8, gallery_backend="python"
            ).query(
                NaturalLanguageQuery(query_text="car", top_k=5, deduplicate_tracks=True),
                q_vec,
            )
            == []
        )

        # Track 1 has 35 high-sim observations (>25 over-fetch cap); tracks 2 and 3 sit below them.
        for fidx in range(35):
            emb = _unit(0) * (0.98 - 0.005 * fidx) + _unit(1) * 0.1
            idx.upsert_observation(
                track_id=1,
                cam_id="cam0",
                class_label="car",
                frame_idx=fidx,
                ts_ms=fidx * 40,
                bbox_xyxy=(10.0, 10.0, 80.0, 80.0),
                conf=0.9,
                embedding=emb,
            )
        idx.upsert_observation(
            track_id=2,
            cam_id="cam0",
            class_label="truck",
            frame_idx=2,
            ts_ms=80,
            bbox_xyxy=(100.0, 20.0, 200.0, 120.0),
            conf=0.85,
            embedding=_unit(0) * 0.7 + _unit(2) * 0.7,
        )
        idx.upsert_observation(
            track_id=3,
            cam_id="cam1",
            class_label="bus",
            frame_idx=4,
            ts_ms=160,
            bbox_xyxy=(50.0, 50.0, 150.0, 150.0),
            conf=0.8,
            embedding=_unit(0) * 0.6 + _unit(3) * 0.8,
        )

        # Default behavior returns raw observations (backward compatible with M2/parity tests).
        raw_hits = idx.query(NaturalLanguageQuery(query_text="car", top_k=5), q_vec)
        assert len(raw_hits) == 5
        assert all(h.track_id == 1 for h in raw_hits)

        # Track deduplication returns the highest-scoring observation per (cam_id, track_id).
        dedup_hits = idx.query(
            NaturalLanguageQuery(query_text="car", top_k=5, deduplicate_tracks=True),
            q_vec,
        )
        assert len(dedup_hits) == 3
        assert [(h.cam_id, h.track_id) for h in dedup_hits] == [
            ("cam0", 1),
            ("cam0", 2),
            ("cam1", 3),
        ]
        # Track 1's winning observation must be its frame 0 (highest cosine, smallest ts_ms=0).
        assert dedup_hits[0].t_start_ms == 0

        top2 = idx.query(
            NaturalLanguageQuery(query_text="car", top_k=2, deduplicate_tracks=True),
            q_vec,
        )
        assert len(top2) == 2
        assert [h.track_id for h in top2] == [1, 2]
    finally:
        idx.close()


def test_hot_path_crop_size_and_blur_quality_gate(tmp_path: Path) -> None:
    class _DummyGrounder:
        def ground(
            self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[Any]:
            return []

    class _DummyEncoder:
        dim = 8
        logit_scale = 10.0
        logit_bias = -2.0

        def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
            return np.zeros((0, 8), dtype=np.float32)

        def encode_text(self, texts: Sequence[str]) -> np.ndarray:
            return np.zeros((0, 8), dtype=np.float32)

    cfg = PipelineConfig.for_open_vocab(
        "cam-qgate",
        embedding_dim=8,
        min_crop_size_px=24,
        min_crop_blur_var=20.0,
        crop_context_margin=0.0,
        motion_gate=MotionGateConfig(enabled=False),
    )
    index = SemanticVideoIndex(tmp_path / "qgate.db", embedding_dim=8, gallery_backend="python")
    pipe = HotPathPipeline(
        cfg,
        grounder=_DummyGrounder(),
        encoder=_DummyEncoder(),
        index=index,
        tracker_backend="python",
        publish_jpeg=False,
    )
    try:
        frame = np.full((240, 320, 3), 80, dtype=np.uint8)
        # Sharp checkerboard inside track 3 region; track 2 region remains solid flat (blur=0).
        for y in range(20, 80, 4):
            for x in range(200, 260, 4):
                frame[y : y + 2, x : x + 2] = 240

        tracks = [
            # Too small (< 24px): rejected
            TrackOutput(
                track_id=1,
                xyxy=(10.0, 10.0, 25.0, 50.0),
                conf=0.9,
                class_id=0,
                age_frames=1,
                time_since_update=0,
                hits=1,
                foot_xy=(17.5, 50.0),
                is_occluded=False,
            ),
            # Large enough, but solid uniform color (Laplacian var == 0 < 20.0): rejected
            TrackOutput(
                track_id=2,
                xyxy=(40.0, 40.0, 100.0, 100.0),
                conf=0.9,
                class_id=0,
                age_frames=1,
                time_since_update=0,
                hits=1,
                foot_xy=(70.0, 100.0),
                is_occluded=False,
            ),
            # Large enough and sharp edges: accepted
            TrackOutput(
                track_id=3,
                xyxy=(200.0, 20.0, 260.0, 80.0),
                conf=0.9,
                class_id=0,
                age_frames=1,
                time_since_update=0,
                hits=1,
                foot_xy=(230.0, 80.0),
                is_occluded=False,
            ),
            # Coasting track (time_since_update > 0): rejected
            TrackOutput(
                track_id=4,
                xyxy=(200.0, 20.0, 260.0, 80.0),
                conf=0.9,
                class_id=0,
                age_frames=1,
                time_since_update=1,
                hits=1,
                foot_xy=(230.0, 80.0),
                is_occluded=False,
            ),
        ]
        valid, crops = pipe._extract_valid_crops(frame, tracks)
        assert [t.track_id for t in valid] == [3]
        assert len(crops) == 1
        assert crops[0].shape == (60, 60, 3)
    finally:
        index.close()


def test_siglip2_text_normalization_and_sidecar_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_texts: list[list[str]] = []

    class _FakeSiglipProc:
        def __call__(self, *, text: list[str], **kwargs: Any) -> dict[str, Any]:
            seen_texts.append(list(text))

            class _FakeIn:
                def to(self, _dev: str) -> _FakeIn:
                    return self

            return {"input_ids": _FakeIn()}

    class _FakeSiglipOut:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def detach(self) -> _FakeSiglipOut:
            return self

        def float(self) -> _FakeSiglipOut:
            return self

        def cpu(self) -> _FakeSiglipOut:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakeSiglipModel:
        def get_text_features(self, **kwargs: Any) -> Any:
            n = len(seen_texts[-1])
            return _FakeSiglipOut(np.ones((n, 768), dtype=np.float32))

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        reset_peak_memory_stats=lambda _d: None,
        max_memory_allocated=lambda _d: 0,
        empty_cache=lambda: None,
    )
    fake_torch.Tensor = _FakeSiglipOut  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: nullcontext()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    enc = Siglip2Encoder(device="cpu")
    enc._processor = _FakeSiglipProc()
    enc._model = _FakeSiglipModel()
    embs = enc.encode_text(["  Red CAR On Street  ", "BLACK DOG"])
    assert seen_texts == [["red car on street", "black dog"]]
    assert embs.shape == (2, 768)

    # Edge encoder reads logit_scale/logit_bias from sidecar .meta.json during load().
    onnx_path = tmp_path / "siglip2.onnx"
    onnx_path.write_bytes(b"fake-onnx")
    meta = build_sidecar_meta(precision="fp32", onnx_sha256=None)
    meta["logit_scale"] = 14.25
    meta["logit_bias"] = -1.75
    write_sidecar_meta(onnx_path, meta)

    monkeypatch.setattr(
        "ov_analytics.runtime.siglip2_edge.create_tensor_runner",
        lambda *a, **kw: types.SimpleNamespace(close=lambda: None),
    )
    edge = Siglip2EdgeVisionEncoder(onnx_path, backend="onnx_cpu", verify_sha256=False)
    # Edge encoder rejects non-finite sidecar metadata and isn't shadowed by unloaded text_encoder.
    bad_onnx = tmp_path / "bad_siglip2.onnx"
    bad_onnx.write_bytes(b"fake-onnx")
    (tmp_path / "bad_siglip2.onnx.meta.json").write_text(
        '{"precision": "fp32", "logit_scale": Infinity, "logit_bias": NaN}',
        encoding="utf-8",
    )
    unloaded_text = Siglip2Encoder(device="cpu")
    edge_bad = Siglip2EdgeVisionEncoder(
        bad_onnx,
        backend="onnx_cpu",
        verify_sha256=False,
        logit_scale=11.0,
        logit_bias=-3.0,
        text_encoder=unloaded_text,
    )
    edge_bad.load()
    assert edge_bad.logit_scale == pytest.approx(11.0)
    assert edge_bad.logit_bias == pytest.approx(-3.0)
    edge.unload()
    edge_bad.unload()

    # Loaded text_encoder overrides sidecar defaults.
    edge_with_unloaded = Siglip2EdgeVisionEncoder(
        onnx_path,
        backend="onnx_cpu",
        verify_sha256=False,
        text_encoder=unloaded_text,
    )
    edge_with_unloaded.load()
    assert edge_with_unloaded.logit_scale == pytest.approx(14.25)
    assert edge_with_unloaded.logit_bias == pytest.approx(-1.75)


def test_siglip2_export_persists_logit_scale_and_bias_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_torch = types.ModuleType("torch")

    class _FakeParam:
        def __init__(self, val: float) -> None:
            self._val = val

        def numel(self) -> int:
            return 10

        def exp(self) -> _FakeParam:
            return _FakeParam(math.exp(self._val))

        def detach(self) -> _FakeParam:
            return self

        def float(self) -> _FakeParam:
            return self

        def reshape(self, *_a: Any) -> _FakeParam:
            return self

        def item(self) -> builtins.float:
            return self._val

    class _FakeBaseModule:
        def __init__(self) -> None:
            pass

        def eval(self) -> _FakeBaseModule:
            return self

    class _FakeSiglipHfModel:
        def __init__(self) -> None:
            self.logit_scale = _FakeParam(math.log(15.0))
            self.logit_bias = _FakeParam(-2.5)
            self.vision_model = types.SimpleNamespace(parameters=lambda: [_FakeParam(1.0)])

        def to(self, _d: str) -> _FakeSiglipHfModel:
            return self

        def float(self) -> _FakeSiglipHfModel:
            return self

        def eval(self) -> _FakeSiglipHfModel:
            return self

    fake_nn_functional = types.SimpleNamespace(normalize=lambda x, **_kw: x)
    fake_torch.nn = types.SimpleNamespace(Module=_FakeBaseModule, functional=fake_nn_functional)  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.randn = lambda *a, **kw: "dummy"  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: nullcontext()  # type: ignore[attr-defined]
    fake_torch.onnx = types.SimpleNamespace(  # type: ignore[attr-defined]
        export=lambda _m, _a, path, **_kw: Path(path).write_bytes(b"onnx-bytes")
    )

    fake_onnx = types.ModuleType("onnx")
    fake_onnx.load_model = lambda path, **_kw: Path(path).read_bytes()  # type: ignore[attr-defined]
    fake_onnx.save_model = lambda data, path, **_kw: Path(path).write_bytes(data)  # type: ignore[attr-defined]

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModel = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *_a, **_kw: _FakeSiglipHfModel()
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_torch.nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_torch.nn.functional)
    monkeypatch.setitem(sys.modules, "onnx", fake_onnx)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    out_onnx = export_siglip2_vision_onnx(tmp_path / "exported_siglip2.onnx", device="cpu")
    meta_json = (out_onnx.parent / f"{out_onnx.name}.meta.json").read_text(encoding="utf-8")
    assert "15.0" in meta_json
    assert "-2.5" in meta_json


def test_sam2_occlusion_gating_clamping_uint8_path_and_rlock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeTorchTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr)
            self.to_dtypes: list[Any] = []

        @property
        def ndim(self) -> int:
            return int(self._arr.ndim)

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(self._arr.shape)

        def detach(self) -> _FakeTorchTensor:
            return self

        def float(self) -> _FakeTorchTensor:
            return _FakeTorchTensor(self._arr.astype(np.float32))

        def unsqueeze(self, dim: int) -> _FakeTorchTensor:
            return _FakeTorchTensor(np.expand_dims(self._arr, axis=dim))

        def max(self, dim: int | None = None) -> tuple[_FakeTorchTensor, _FakeTorchTensor]:
            assert dim is not None
            vals = np.max(self._arr, axis=dim)
            idx = np.argmax(self._arr, axis=dim)
            return _FakeTorchTensor(vals), _FakeTorchTensor(idx)

        def to(self, *, dtype: Any) -> _FakeTorchTensor:
            out = _FakeTorchTensor(self._arr.astype(dtype))
            out.to_dtypes.append(dtype)
            return out

        def cpu(self) -> _FakeTorchTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def __getitem__(self, item: Any) -> _FakeTorchTensor:
            return _FakeTorchTensor(self._arr[item])

        def __gt__(self, other: builtins.float) -> _FakeTorchTensor:
            return _FakeTorchTensor(self._arr > other)

        def __eq__(self, other: object) -> _FakeTorchTensor:  # type: ignore[override]
            return _FakeTorchTensor(self._arr == other)

        def __and__(self, other: _FakeTorchTensor) -> _FakeTorchTensor:
            return _FakeTorchTensor(np.logical_and(self._arr, other._arr))

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: False,
        reset_peak_memory_stats=lambda _d: None,
        max_memory_allocated=lambda _d: 0,
        empty_cache=lambda: None,
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTorchTensor  # type: ignore[attr-defined]
    fake_torch.uint8 = np.uint8  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: nullcontext()  # type: ignore[attr-defined]
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    fake_torch.stack = lambda items, dim=0: _FakeTorchTensor(  # type: ignore[attr-defined]
        np.stack([x._arr for x in items], axis=dim)
    )

    fake_img = types.ModuleType("PIL.Image")
    fake_img.fromarray = lambda arr: arr  # type: ignore[attr-defined]
    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = fake_img  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_img)

    class _MockSess:
        def __init__(self) -> None:
            self.obj_ids: list[int] = []
            self.obj_with_new_inputs: list[int] = []
            self.processed_frames: dict[int, Any] = {}
            self.output_dict_per_obj: dict[int, dict[str, dict[int, Any]]] = {}
            self.frames_tracked_per_obj: dict[int, dict[int, bool]] = {}
            self.point_inputs_per_obj: dict[int, dict[int, Any]] = {}
            self.mask_inputs_per_obj: dict[int, dict[int, Any]] = {}

    proc_calls: list[dict[str, Any]] = []

    class _MockProc:
        def init_video_session(self, **_kw: Any) -> _MockSess:
            return _MockSess()

        def add_inputs_to_inference_session(self, **kwargs: Any) -> None:
            proc_calls.append(kwargs)
            sess = kwargs["inference_session"]
            for oid in kwargs["obj_ids"]:
                if oid not in sess.obj_ids:
                    sess.obj_ids.append(oid)
                    sess.output_dict_per_obj[oid] = {
                        "cond_frame_outputs": {},
                        "non_cond_frame_outputs": {},
                    }
                    sess.frames_tracked_per_obj[oid] = {}
                    sess.point_inputs_per_obj[oid] = {}
                    sess.mask_inputs_per_obj[oid] = {}

        def __call__(self, *, images: Any, return_tensors: str = "pt") -> dict[str, Any]:
            return {"pixel_values": images}

        def post_process_masks(self, pred_masks: Any, **_kw: Any) -> Any:
            return pred_masks

    class _MockSam2:
        def __init__(self) -> None:
            self.step_mode: str = "visible"

        def __call__(self, *, inference_session: _MockSess, frame: Any, frame_idx: int) -> Any:
            inference_session.processed_frames[frame_idx] = frame
            bucket = "cond_frame_outputs" if frame_idx == 0 else "non_cond_frame_outputs"
            for oid in inference_session.obj_ids:
                inference_session.output_dict_per_obj[oid][bucket][frame_idx] = f"out_{frame_idx}"
                inference_session.frames_tracked_per_obj[oid][frame_idx] = True

            logits = np.full((2, 1, 16, 16), -4.0, dtype=np.float32)
            if self.step_mode != "empty_fg":
                logits[0, 0, 2:6, 2:6] = 5.0
                logits[1, 0, 4:8, 4:8] = 3.0
            obj_scores = (
                np.array([-2.5, -1.0], dtype=np.float32)
                if self.step_mode == "occ"
                else np.array([2.0, 1.5], dtype=np.float32)
            )
            return types.SimpleNamespace(
                pred_masks=_FakeTorchTensor(logits),
                object_score_logits=_FakeTorchTensor(obj_scores),
            )

    model = _MockSam2()
    adapter = Sam2VideoTrackerAdapter(device="cpu", max_recent_frames=6, max_total_entries=8)
    adapter._processor = _MockProc()
    adapter._model = model
    adapter._torch_dtype = "float32"

    assert isinstance(adapter._lock, type(threading.RLock()))

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    # Seed with out-of-bounds box & point coordinates -> clamped cleanly to image bounds.
    seed_rec = adapter.start_session(
        "s-occ",
        frame,
        {
            1: BoxPromptSpec(xyxy=(2.0, 3.0, 30.0, 40.0), label="obj1"),
            2: PointPromptSpec(xy=(50.0, 50.0), is_positive=True),
        },
        frame_idx=0,
        ts_ms=0,
    )
    assert proc_calls[0]["input_boxes"] == [[[2.0, 3.0, 16.0, 16.0]]]
    assert proc_calls[1]["input_points"] == [[[[15.0, 15.0]]]]
    # Verify multi-object argmax resolved overlap (obj 1 owns 4:6, 4:6 where 5.0 > 3.0).
    m1 = decode_mask_rle(seed_rec[1].mask_rle)
    m2 = decode_mask_rle(seed_rec[2].mask_rle)
    assert not np.any(m1 & m2)
    assert adapter.session_memory_len("s-occ") == 1

    # Visible frame 1 admitted to memory bank.
    adapter.propagate_frame("s-occ", frame, frame_idx=1, ts_ms=40)
    assert adapter.session_memory_len("s-occ") == 2

    # Occluded frame 2 (object_score_logits < 0) NOT admitted and evicted from session dict.
    model.step_mode = "occ"
    adapter.propagate_frame("s-occ", frame, frame_idx=2, ts_ms=80)
    assert adapter.session_memory_len("s-occ") == 2
    sess_state = adapter._sessions["s-occ"]
    assert 2 not in sess_state.session.processed_frames
    assert 2 not in sess_state.session.output_dict_per_obj[1]["non_cond_frame_outputs"]

    # Empty mask frame 3 (even with positive object_score_logits) NOT admitted and evicted.
    model.step_mode = "empty_fg"
    rec3 = adapter.propagate_frame("s-occ", frame, frame_idx=3, ts_ms=120)
    assert rec3[1].bbox_xyxy is None and rec3[2].bbox_xyxy is None
    assert adapter.session_memory_len("s-occ") == 2
    assert 3 not in sess_state.session.processed_frames

    # NaN object_score_logits also skipped from memory admission even when mask has foreground.
    def _nan_call(*, inference_session: _MockSess, frame: Any, frame_idx: int) -> Any:
        inference_session.processed_frames[frame_idx] = frame
        logits = np.full((2, 1, 16, 16), -4.0, dtype=np.float32)
        logits[0, 0, 2:6, 2:6] = 5.0
        return types.SimpleNamespace(
            pred_masks=_FakeTorchTensor(logits),
            object_score_logits=_FakeTorchTensor(np.array([float("nan"), 1.0], dtype=np.float32)),
        )

    monkeypatch.setattr(model, "__call__", _nan_call)
    adapter.propagate_frame("s-occ", frame, frame_idx=4, ts_ms=160)
    assert adapter.session_memory_len("s-occ") == 2
    assert 4 not in sess_state.session.processed_frames

    # Single-object Torch uint8 path + degenerate clamped box raises without leaking session.
    class _SingleObjSam2:
        def __call__(self, *, inference_session: _MockSess, frame: Any, frame_idx: int) -> Any:
            inference_session.obj_ids = [1]
            inference_session.processed_frames[frame_idx] = frame
            logits = np.full((1, 1, 16, 16), -4.0, dtype=np.float32)
            logits[0, 0, 3:7, 3:7] = 6.0
            return types.SimpleNamespace(
                pred_masks=_FakeTorchTensor(logits),
                object_score_logits=_FakeTorchTensor(np.array([2.0], dtype=np.float32)),
            )

    single_adapter = Sam2VideoTrackerAdapter(device="cpu")
    single_adapter._processor = _MockProc()
    single_adapter._model = _SingleObjSam2()
    single_adapter._torch_dtype = "float32"

    with pytest.raises(AppError) as exc_deg:
        single_adapter.start_session(
            "s-bad-box",
            frame,
            {1: BoxPromptSpec(xyxy=(20.0, 20.0, 30.0, 30.0))},
        )
    assert exc_deg.value.code_str == "CV_MASK_001"
    assert single_adapter.active_session_ids == ()

    # track_mask recovers cleanly when another thread calls unload() after has_session check.
    r1 = single_adapter.track_mask(
        frame, BoxPromptSpec(xyxy=(2.0, 2.0, 8.0, 8.0)), frame_idx=0, ts_ms=0, track_id=9
    )
    assert r1.bbox_xyxy is not None

    orig_propagate = single_adapter.propagate_frame

    def _race_unload_then_propagate(
        session_id: str,
        frame_bgr: np.ndarray,
        *,
        frame_idx: int,
        ts_ms: int,
    ) -> dict[int, Any]:
        single_adapter.unload()
        single_adapter._processor = _MockProc()
        single_adapter._model = _SingleObjSam2()
        single_adapter._torch_dtype = "float32"
        return orig_propagate(session_id, frame_bgr, frame_idx=frame_idx, ts_ms=ts_ms)

    monkeypatch.setattr(single_adapter, "propagate_frame", _race_unload_then_propagate)
    r2 = single_adapter.track_mask(
        frame, BoxPromptSpec(xyxy=(2.0, 2.0, 8.0, 8.0)), frame_idx=1, ts_ms=40, track_id=9
    )
    assert r2.track_id == 9 and r2.bbox_xyxy is not None


def test_stream_manager_uniform_temporal_sampling(tmp_path: Path) -> None:
    class _EmptySource:
        cam_id = "cam-buf"
        width = 4
        height = 4
        fps = 25.0
        active_kind = "synthetic"

        def open(self) -> None:
            return None

        def read(self) -> VideoFrame | None:
            return None

        def __iter__(self) -> Iterator[VideoFrame]:
            return iter(())

        def close(self) -> None:
            return None

        def __enter__(self) -> _EmptySource:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    class _NoopGrounder:
        def ground(
            self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[Any]:
            return []

    class _NoopEncoder:
        dim = 8
        logit_scale = 10.0
        logit_bias = -2.0

        def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
            return np.zeros((0, 8), dtype=np.float32)

        def encode_text(self, texts: Sequence[str]) -> np.ndarray:
            return np.zeros((0, 8), dtype=np.float32)

    cfg = PipelineConfig(cam_id="cam-buf", embedding_dim=8)
    idx = SemanticVideoIndex(tmp_path / "buf.db", embedding_dim=8, gallery_backend="python")
    pipe = HotPathPipeline(
        cfg,
        grounder=_NoopGrounder(),
        encoder=_NoopEncoder(),
        index=idx,
        tracker_backend="python",
        publish_jpeg=False,
    )
    try:
        mgr = RtspStreamManager(_EmptySource(), pipe, prompts=["person"], max_buffered_frames=20)
        assert mgr.latest_clip_frames(max_frames=4) == []

        for i in range(2):
            mgr._buffer.append(np.full((4, 4, 3), i, dtype=np.uint8))
        short = mgr.latest_clip_frames(max_frames=4)
        assert [int(f[0, 0, 0]) for f in short] == [0, 1]

        for i in range(2, 16):
            mgr._buffer.append(np.full((4, 4, 3), i, dtype=np.uint8))

        sampled = mgr.latest_clip_frames(max_frames=4)
        vals = [int(f[0, 0, 0]) for f in sampled]
        assert vals == [0, 5, 10, 15]

        # max_frames=1 returns most recent buffered frame.
        newest = mgr.latest_clip_frames(max_frames=1)
        assert len(newest) == 1 and int(newest[0][0, 0, 0]) == 15
    finally:
        idx.close()


def test_smolvlm2_verdict_parsing_logsumexp_and_distillation_calibration() -> None:
    # Leading token beats later "no", and fallback prefers final verdict token.
    out_lead = _parse_yesno_and_logit_prob(
        "Yes, there is no doubt a person is here.",
        event_id="ev-lead",
    )
    assert out_lead.verified is True

    out_last = _parse_yesno_and_logit_prob(
        "There is no occlusion preventing visibility, yes.",
        event_id="ev-last",
    )
    assert out_last.verified is True

    out_neg = _parse_yesno_and_logit_prob(
        "I checked carefully, the answer is no.",
        event_id="ev-neg",
    )
    assert out_neg.verified is False

    # Logsumexp aggregates all single-token yes/no variants without -inf poisoning.
    class _Tok:
        @staticmethod
        def encode(text: str, *, add_special_tokens: bool = False) -> list[int]:
            return {"Yes": [0], "yes": [1], "No": [2], "no": [3]}.get(text, [0, 1])

    scores = (np.array([[3.0, float("-inf"), 1.0, 1.0]], dtype=np.float32),)
    out_lse = _parse_yesno_and_logit_prob(
        "Yes.", event_id="ev-lse", scores=scores, tokenizer=_Tok()
    )
    expected_z_yes = 3.0
    expected_z_no = math.log(math.exp(1.0) + math.exp(1.0))
    expected_p = 1.0 / (1.0 + math.exp(-(expected_z_yes - expected_z_no)))
    assert out_lse.confidence == pytest.approx(expected_p, rel=1e-4)

    # teacher_output_to_soft_prob has no (0.25, 0.75) dead zone.
    assert teacher_output_to_soft_prob(
        VlmVerificationOutput(event_id="a", verified=True, confidence=0.60, reasoning="r")
    ) == pytest.approx(0.60)
    assert teacher_output_to_soft_prob(
        VlmVerificationOutput(event_id="b", verified=False, confidence=0.60, reasoning="r")
    ) == pytest.approx(0.40)
    assert teacher_output_to_soft_prob(
        VlmVerificationOutput(event_id="c", verified=True, confidence=0.50, reasoning="r")
    ) == pytest.approx(0.50)


def test_smolvlm2_nf4_skips_vision_and_connector(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_bnb_kwargs: list[dict[str, Any]] = []

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]

    class _FakeProc:
        image_processor = types.SimpleNamespace(do_image_splitting=False, size={})

    class _FakeModel:
        def eval(self) -> None:
            return None

    def _fake_bnb(**kwargs: Any) -> dict[str, Any]:
        seen_bnb_kwargs.append(kwargs)
        return kwargs

    fake_tf = types.ModuleType("transformers")
    fake_tf.BitsAndBytesConfig = _fake_bnb  # type: ignore[attr-defined]
    fake_tf.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakeProc())  # type: ignore[attr-defined]
    fake_tf.AutoModelForImageTextToText = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *_a, **_kw: _FakeModel()
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    adapter = SmolVLM2Adapter(device="cuda:0", quantization="nf4_4bit")
    adapter.load()
    assert len(seen_bnb_kwargs) == 1
    assert seen_bnb_kwargs[0]["llm_int8_skip_modules"] == ["vision_model", "connector"]
