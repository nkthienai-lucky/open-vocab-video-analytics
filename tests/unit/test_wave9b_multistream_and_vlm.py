"""CPU unit tests for Wave 9B: dynamic batched OWLv2, SQLite NOT EXISTS & SmolVLM2 NVMe NF4."""

from __future__ import annotations

import json
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cv_edge_sdk.ingest.protocol import VideoFrame

from ov_analytics.adapters.owlv2 import (
    Owlv2Adapter,
    build_owlv2_trt_engine,
    export_owlv2_vision_onnx,
)
from ov_analytics.adapters.smolvlm2 import SmolVLM2Adapter, _is_prequantized_local_dir
from ov_analytics.api import RtspStreamManager
from ov_analytics.api.app import ServiceState, _execute_query
from ov_analytics.errors import ov_error
from ov_analytics.index.semantic_store import ObservationBatchItem, SemanticVideoIndex
from ov_analytics.pipeline import HotPathPipeline
from ov_analytics.schemas import (
    MotionGateConfig,
    NaturalLanguageQuery,
    OpenVocabDetection,
    PipelineConfig,
)


def _make_fake_owlv2_env(
    monkeypatch: pytest.MonkeyPatch,
    batch_sizes_seen: list[int],
    class_pred_batches: list[int],
) -> None:
    class _SimTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr)
            self.device = "cpu"
            self.dtype = self.arr.dtype

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(self.arr.shape)

        def is_floating_point(self) -> bool:
            return np.issubdtype(self.arr.dtype, np.floating)

        def to(self, *_args: Any, dtype: Any = None, **_kwargs: Any) -> _SimTensor:
            return _SimTensor(self.arr.astype(dtype)) if dtype is not None else self

        def detach(self) -> _SimTensor:
            return self

        def float(self) -> _SimTensor:
            return _SimTensor(self.arr.astype(np.float32))

        def cpu(self) -> _SimTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        def expand(self, *sizes: int) -> _SimTensor:
            target = tuple(s if s != -1 else self.arr.shape[i] for i, s in enumerate(sizes))
            return _SimTensor(np.broadcast_to(self.arr, target).copy())

        def repeat(self, *repeats: int) -> _SimTensor:
            return _SimTensor(np.tile(self.arr, repeats))

        def reshape(self, *shape: Any) -> _SimTensor:
            shp = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
            return _SimTensor(np.reshape(self.arr, shp))

        def unsqueeze(self, dim: int) -> _SimTensor:
            return _SimTensor(np.expand_dims(self.arr, axis=dim))

        def mean(self, dim: int | None = None, keepdim: bool = False) -> _SimTensor:
            return _SimTensor(np.mean(self.arr, axis=dim, keepdims=keepdim))

        def norm(self, dim: int = -1, keepdim: bool = False, **_kw: Any) -> _SimTensor:
            return _SimTensor(np.linalg.norm(self.arr, axis=dim, keepdims=keepdim))

        def clamp(self, min: float | None = None, max: float | None = None) -> _SimTensor:
            return _SimTensor(np.clip(self.arr, min, max))

        def __mul__(self, other: Any) -> _SimTensor:
            val = other.arr if isinstance(other, _SimTensor) else other
            return _SimTensor(self.arr * val)

        def __gt__(self, other: Any) -> _SimTensor:
            val = other.arr if isinstance(other, _SimTensor) else other
            return _SimTensor(self.arr > val)

        def __truediv__(self, other: Any) -> _SimTensor:
            denom = other.arr if isinstance(other, _SimTensor) else other
            return _SimTensor(self.arr / denom)

        def __getitem__(self, item: Any) -> _SimTensor:
            return _SimTensor(self.arr[item])

    class _FakeInnerOwlv2:
        def get_text_features(self, *, input_ids: _SimTensor, **_kwargs: Any) -> _SimTensor:
            return _SimTensor(np.ones((int(input_ids.shape[0]), 8), dtype=np.float32))

        def vision_model(self, *_a: Any, **_kw: Any) -> None:
            return None

    class _FakeOwlv2Model:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(vision_config=types.SimpleNamespace(image_size=64))
            self.owlv2 = _FakeInnerOwlv2()
            self.box_head = types.SimpleNamespace()

        def class_predictor(
            self,
            image_feats: _SimTensor,
            query_embeds: _SimTensor,
            _query_mask: _SimTensor,
        ) -> tuple[_SimTensor, None]:
            bs = int(image_feats.shape[0])
            assert int(query_embeds.shape[0]) == bs
            class_pred_batches.append(bs)
            return _SimTensor(np.zeros((bs, 4, 1), dtype=np.float32)), None

        def eval(self) -> _FakeOwlv2Model:
            return self

        def to(self, *_args: Any, **_kwargs: Any) -> _FakeOwlv2Model:
            return self

    class _FakeImageProc:
        def __init__(self) -> None:
            self.size = {"height": 64, "width": 64}

    class _FakeProcessor:
        def __init__(self) -> None:
            self.image_processor = _FakeImageProc()

        def __call__(self, text: Any = None, **_kwargs: Any) -> dict[str, _SimTensor]:
            n = len(text[0]) if isinstance(text, list) and text else 1
            return {
                "input_ids": _SimTensor(np.ones((n, 4), dtype=np.int64)),
                "attention_mask": _SimTensor(np.ones((n, 4), dtype=np.int64)),
            }

        def post_process_grounded_object_detection(
            self,
            *,
            outputs: Any,
            threshold: float,
            target_sizes: _SimTensor,
            text_labels: list[list[str]] | None = None,
        ) -> list[dict[str, Any]]:
            _ = (threshold, text_labels)
            bs = int(outputs.pred_boxes.shape[0])
            res: list[dict[str, Any]] = []
            for b in range(bs):
                h, w = float(target_sizes.arr[b, 0]), float(target_sizes.arr[b, 1])
                res.append(
                    {
                        "boxes": _SimTensor(
                            np.array([[10.0, 12.0, min(w - 1.0, 70.0), min(h - 1.0, 80.0)]])
                        ),
                        "scores": _SimTensor(np.array([0.85 - 0.05 * b], dtype=np.float32)),
                        "text_labels": ["car"],
                    }
                )
            return res

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = np.float32  # type: ignore[attr-defined]
    fake_torch.float16 = np.float16  # type: ignore[attr-defined]
    fake_torch.bfloat16 = np.float32  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        reset_peak_memory_stats=lambda *_a: None,
        max_memory_allocated=lambda *_a: 0,
    )
    fake_torch.tensor = lambda data, **_kw: _SimTensor(np.asarray(data))  # type: ignore[attr-defined]
    fake_torch.from_numpy = lambda arr: _SimTensor(arr)  # type: ignore[attr-defined]
    fake_torch.cat = lambda seq, dim=0: _SimTensor(  # type: ignore[attr-defined]
        np.concatenate([t.arr for t in seq], axis=dim)
    )
    fake_torch.reshape = lambda t, shp: _SimTensor(np.reshape(t.arr, shp))  # type: ignore[attr-defined]
    fake_torch.inference_mode = nullcontext  # type: ignore[attr-defined]

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoProcessor = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *_a, **_kw: _FakeProcessor()
    )
    fake_transformers.AutoModelForZeroShotObjectDetection = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *_a, **_kw: _FakeOwlv2Model()
    )
    fake_owlv2_mod = types.ModuleType("transformers.models.owlv2.modeling_owlv2")
    fake_owlv2_mod.Owlv2ObjectDetectionOutput = lambda pred_boxes, logits: types.SimpleNamespace(  # type: ignore[attr-defined]
        pred_boxes=pred_boxes, logits=logits
    )

    fake_pil = types.ModuleType("PIL")
    fake_pil_image = types.ModuleType("PIL.Image")
    fake_pil_image.fromarray = lambda arr: arr  # type: ignore[attr-defined]
    fake_pil.Image = fake_pil_image  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_pil_image)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.owlv2.modeling_owlv2",
        fake_owlv2_mod,
    )


def test_owlv2_ground_batch_true_batching_chunking_and_export_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    batch_sizes_seen: list[int] = []
    class_pred_batches: list[int] = []
    _make_fake_owlv2_env(monkeypatch, batch_sizes_seen, class_pred_batches)

    class _TrtLikeMetaRunner:
        """Mimics real TrtMultiTensorRunner storing sidecar dict in `_meta` (no `.metadata`)."""

        def __init__(self, max_bs: int) -> None:
            self._meta = {"input_shapes": {"min": [1, 3, 64, 64], "max": [max_bs, 3, 64, 64]}}

        def load(self) -> None:
            return None

        def infer(self, feed: dict[str, np.ndarray], **_kw: Any) -> dict[str, np.ndarray]:
            pv = feed["pixel_values"]
            bs = int(pv.shape[0])
            batch_sizes_seen.append(bs)
            return {
                "image_feats": np.zeros((bs, 4, 8), dtype=np.float32),
                "pred_boxes": np.zeros((bs, 4, 4), dtype=np.float32),
            }

        def unload(self) -> None:
            return None

    class _TrtProfileOnlyRunner(_TrtLikeMetaRunner):
        """Mimics runner where `_meta` lacks `input_shapes`, falling back to `_engine`."""

        def __init__(self, max_bs: int) -> None:
            super().__init__(max_bs)
            self._meta = {}
            self.input_names = ("pixel_values",)
            self._engine = types.SimpleNamespace(
                get_tensor_profile_shape=lambda _name, _idx: (
                    (1, 3, 64, 64),
                    (max_bs, 3, 64, 64),
                    (max_bs, 3, 64, 64),
                )
            )

    adapter = Owlv2Adapter(device="cpu", vision_runner=_TrtLikeMetaRunner(max_bs=4))
    assert adapter._max_supported_batch_size() == 4
    frames = [np.full((120 + i * 10, 160 + i * 10, 3), 20 * i, dtype=np.uint8) for i in range(3)]
    out3 = adapter.ground_batch(frames, ["car"], score_threshold=0.25)
    assert len(out3) == 3
    assert batch_sizes_seen == [3]
    assert class_pred_batches == [3]
    assert all(len(dets) == 1 and dets[0].label == "car" for dets in out3)

    # Multi-chunk prompts (`max_prompts_per_call=1`) with 2 prompts in _infer_batch_locked
    batch_sizes_seen.clear()
    class_pred_batches.clear()
    adapter_chunked = Owlv2Adapter(
        device="cpu",
        vision_runner=_TrtProfileOnlyRunner(max_bs=4),
        max_prompts_per_call=1,
    )
    assert adapter_chunked._max_supported_batch_size() == 4
    out_multi = adapter_chunked.ground_batch(frames[:2], ["car", "truck"], score_threshold=0.25)
    assert len(out_multi) == 2
    assert batch_sizes_seen == [2]
    assert class_pred_batches == [2, 2]

    # Chunking when len(frames) == 5 > max_bs == 4 -> [4] then [1]
    batch_sizes_seen.clear()
    class_pred_batches.clear()
    frames5 = frames + [frames[0], frames[1]]
    out5 = adapter.ground_batch(frames5, ["car"], score_threshold=0.25)
    assert len(out5) == 5
    assert batch_sizes_seen == [4, 1]
    assert class_pred_batches == [4, 1]

    # Legacy B=1 runner falls back cleanly to per-frame calls
    batch_sizes_seen.clear()
    class_pred_batches.clear()
    adapter_b1 = Owlv2Adapter(device="cpu", vision_runner=_TrtLikeMetaRunner(max_bs=1))
    out_b1 = adapter_b1.ground_batch(frames, ["car"], score_threshold=0.25)
    assert len(out_b1) == 3
    assert batch_sizes_seen == [1, 1, 1]
    assert class_pred_batches == [1, 1, 1]

    for bad_bs in (True, 0, -2):
        with pytest.raises(ValueError, match="max_batch_size"):
            export_owlv2_vision_onnx(tmp_path / "m.onnx", max_batch_size=bad_bs)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_batch_size"):
            build_owlv2_trt_engine(
                tmp_path / "m.onnx",
                tmp_path / "m.engine",
                max_batch_size=bad_bs,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="workspace_mb"):
        build_owlv2_trt_engine(tmp_path / "m.onnx", tmp_path / "m.engine", workspace_mb=0)
    with pytest.raises(ValueError, match="imgsz_hw"):
        build_owlv2_trt_engine(tmp_path / "m.onnx", tmp_path / "m.engine", imgsz_hw=(0, 960))


def test_semantic_store_not_exists_retention_and_calibration_fastpath(tmp_path: Path) -> None:
    idx = SemanticVideoIndex(
        tmp_path / "w9b.sqlite3",
        embedding_dim=4,
        retention_max_observations=2,
    )
    try:
        assert idx.calibration == (10.0, -2.0)

        def _fail_if_called(*_a: Any, **_kw: Any) -> None:
            raise AssertionError("_lock should not be needed on unchanged calibration")

        # Unchanged values skip _lock cleanly
        idx._lock = types.SimpleNamespace(  # type: ignore[assignment]
            __enter__=_fail_if_called, __exit__=lambda *_: False
        )
        idx.set_calibration(10.0, -2.0)
    finally:
        # Restore real RLock before closing / indexing
        import threading

        idx._lock = threading.RLock()

    try:
        idx.set_calibration(12.5, -1.5)
        assert idx.calibration == (12.5, -1.5)

        emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        for frame_idx, tid in ((1, 1), (2, 1), (3, 2)):
            idx.upsert_observations_batch(
                [
                    ObservationBatchItem(
                        track_id=tid,
                        cam_id="cam0",
                        class_label="car",
                        frame_idx=frame_idx,
                        ts_ms=frame_idx * 100,
                        bbox_xyxy=(10.0, 10.0, 40.0, 40.0),
                        conf=0.9,
                        embedding=emb,
                    )
                ]
            )
        # Retention cap=2 deletes frame 1 (tid=1), keeping frame 2 (tid=1) & frame 3 (tid=2)
        assert idx.observation_count() <= 2
        stats = idx.prune_older_than(250)
        assert stats["observations"] == 1
        assert stats["tracks"] == 1
        assert idx.track_count() == 1
        # Prune everything strictly before 400 -> track 2 orphan deleted via NOT EXISTS
        stats_all = idx.prune_older_than(400)
        assert stats_all["observations"] == 1
        assert stats_all["tracks"] == 1
        assert idx.track_count() == 0

        # _execute_query skips set_calibration when index.calibration already matches encoder
        set_cal_calls: list[tuple[float, float]] = []

        class _SpyIndex:
            dim = 4
            calibration = (12.5, -1.5)

            def set_calibration(self, scale: float, bias: float) -> None:
                set_cal_calls.append((scale, bias))

            def query(self, *_a: Any, **_kw: Any) -> list[Any]:
                return []

        class _Encoder:
            dim = 4
            logit_scale = 12.5
            logit_bias = -1.5

            def encode_text(self, texts: list[str]) -> np.ndarray:
                return np.ones((len(texts), 4), dtype=np.float32)

        state = ServiceState(
            cam_id="cam0",
            index=_SpyIndex(),  # type: ignore[arg-type]
            text_encoder=_Encoder(),  # type: ignore[arg-type]
            live_hub=types.SimpleNamespace(),  # type: ignore[arg-type]
        )
        _execute_query(state, NaturalLanguageQuery(query_text="red car", top_k=3))
        assert set_cal_calls == []

        _Encoder.logit_scale = 15.0  # type: ignore[misc]
        _execute_query(state, NaturalLanguageQuery(query_text="red car", top_k=3))
        assert set_cal_calls == [(15.0, -1.5)]
    finally:
        idx.close()


def test_smolvlm2_prequantized_local_dir_load_and_save(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pre_dir = tmp_path / "smolvlm2_nf4"
    pre_dir.mkdir(parents=True)
    assert _is_prequantized_local_dir(str(pre_dir)) is False

    (pre_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "idefics3",
                "quantization_config": {
                    "quant_method": "bitsandbytes",
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                },
            }
        ),
        encoding="utf-8",
    )
    assert _is_prequantized_local_dir(str(pre_dir)) is True

    # Non-commercial local directory masquerading under neutral folder name must be blocked!
    nc_dir = tmp_path / "neutral_vlm_dir"
    nc_dir.mkdir(parents=True)
    (nc_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2_vl", "_name_or_path": "Qwen/Qwen2.5-VL-3B-Instruct"}),
        encoding="utf-8",
    )
    with pytest.raises(Exception, match="CV_VLM_001"):
        SmolVLM2Adapter(model_id=str(nc_dir), allow_non_commercial_teacher=False)

    captured_kwargs: list[dict[str, Any]] = []
    saved_paths: list[tuple[str, str]] = []

    class _FakeVlmModel:
        def eval(self) -> _FakeVlmModel:
            return self

        def to(self, *_a: Any, **_kw: Any) -> _FakeVlmModel:
            raise AssertionError("Pre-quantized device_map model must not call .to()")

        def save_pretrained(self, out: str) -> None:
            saved_paths.append(("model", out))

    class _FakeVlmProcessor:
        def __init__(self) -> None:
            self.image_processor = types.SimpleNamespace(
                do_image_splitting=True,
                size={"longest_edge": 1024},
            )
            self.tokenizer = types.SimpleNamespace(
                encode=lambda text, add_special_tokens=False: [1 if "Yes" in text else 2]
            )

        def save_pretrained(self, out: str) -> None:
            saved_paths.append(("processor", out))

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = np.float32  # type: ignore[attr-defined]
    fake_torch.float32 = np.float32  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)  # type: ignore[attr-defined]

    def _from_pretrained_model(_mid: str, **kwargs: Any) -> _FakeVlmModel:
        captured_kwargs.append(dict(kwargs))
        return _FakeVlmModel()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoProcessor = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *_a, **_kw: _FakeVlmProcessor()
    )
    fake_transformers.AutoModelForImageTextToText = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=_from_pretrained_model
    )
    fake_pil = types.ModuleType("PIL")
    fake_pil_image = types.ModuleType("PIL.Image")
    fake_pil_image.fromarray = lambda arr: arr  # type: ignore[attr-defined]
    fake_pil.Image = fake_pil_image  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_pil_image)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    # Mismatched quantization/CPU on pre-quantized NF4 dir fails fast with CV_VLM_001
    with pytest.raises(Exception, match="CV_VLM_001"):
        SmolVLM2Adapter(model_id=str(pre_dir), device="cuda:0", quantization="bf16").load()

    governor_calls: list[str] = []

    class _FakeGovernor:
        def register_shed_handler(self, *_a: Any, **_kw: Any) -> None:
            return None

        def acquire_tier(self, tier: str, _vram: int) -> Any:
            governor_calls.append(tier)
            return nullcontext()

        def record_oom_shedding(self, *_a: Any) -> None:
            return None

    adapter = SmolVLM2Adapter(
        model_id=str(pre_dir),
        device="cuda:0",
        quantization="nf4_4bit",
        governor=_FakeGovernor(),  # type: ignore[arg-type]
    )
    adapter.load()
    assert adapter.active_quantization == "nf4_4bit"
    assert "quantization_config" not in captured_kwargs[-1]
    assert captured_kwargs[-1]["device_map"] == {"": "cuda:0"}
    assert captured_kwargs[-1]["local_files_only"] is True

    with pytest.raises(ValueError, match="non-blank local path"):
        adapter.save_prequantized("   ")

    export_dir = tmp_path / "saved_nf4"
    out = adapter.save_prequantized(export_dir)
    assert out == export_dir
    assert governor_calls == ["vlm"]
    assert ("model", str(export_dir)) in saved_paths
    assert ("processor", str(export_dir)) in saved_paths


def test_hotpath_drain_async_and_post_close_embed_stats_preserved(tmp_path: Path) -> None:
    class _Grounder:
        estimated_vram_mb = 0

        def ground(
            self, _frame: np.ndarray, prompts: list[str], **_kw: Any
        ) -> list[OpenVocabDetection]:
            return [
                OpenVocabDetection(
                    xyxy=(10.0, 10.0, 70.0, 70.0),
                    conf=0.9,
                    label=prompts[0],
                    prompt_index=0,
                )
            ]

    class _Encoder:
        dim = 4
        estimated_vram_mb = 0

        def encode_crops(self, crops: list[np.ndarray]) -> np.ndarray:
            return np.ones((len(crops), 4), dtype=np.float32)

        def encode_text(self, texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 4), dtype=np.float32)

    idx = SemanticVideoIndex(tmp_path / "w9b_hp.sqlite3", embedding_dim=4)
    try:
        hp = HotPathPipeline(
            PipelineConfig(
                cam_id="c-drain",
                embedding_dim=4,
                keyframe_interval=1,
                enable_cmc=False,
                motion_gate=MotionGateConfig(enabled=False),
                async_embedding=True,
                async_grounding=False,
            ),
            grounder=_Grounder(),  # type: ignore[arg-type]
            encoder=_Encoder(),  # type: ignore[arg-type]
            index=idx,
            tracker_backend="python",
            publish_jpeg=False,
        )
        frame = np.full((96, 96, 3), 128, dtype=np.uint8)
        hp.process_frame(VideoFrame(0, 0, frame, "c-drain"), ["car"])
        with pytest.raises(ValueError, match="timeout_sec"):
            hp.drain_async(timeout_sec=-1.0)
        assert hp.drain_async(timeout_sec=2.0) is True
        hp.close()
        post = hp.async_embed_stats()
        assert post["running"] is False
        assert post["submitted"] >= 1
        assert post["completed"] >= 1
        assert post["indexed_total"] >= 1

        # Verify RtspStreamManager calls drain_async() before close() on natural EOF
        drain_calls: list[float] = []

        class _MockPipeline:
            config = types.SimpleNamespace(cam_id="c-eof")

            def process_frame(self, *_a: Any, **_kw: Any) -> Any:
                return types.SimpleNamespace(
                    gate_reason="keyframe", indexed_count=0, jpeg_bytes=None
                )

            def drain_async(self, timeout_sec: float = 5.0) -> bool:
                drain_calls.append(timeout_sec)
                return True

            def close(self) -> None:
                return None

        class _SingleFrameSrc:
            cam_id = "c-eof"
            active_kind = "synthetic"
            _read = False

            def open(self) -> None:
                self._read = False

            def read(self) -> VideoFrame | None:
                if self._read:
                    return None
                self._read = True
                return VideoFrame(0, 0, frame, "c-eof")

            def close(self) -> None:
                return None

        mgr = RtspStreamManager(
            _SingleFrameSrc(),  # type: ignore[arg-type]
            _MockPipeline(),  # type: ignore[arg-type]
            prompts=["car"],
            max_frames=1,
            auto_reconnect=False,
        )
        mgr.start()
        assert mgr._thread is not None
        mgr._thread.join(timeout=3.0)
        assert drain_calls == [3.0]
        assert ov_error("CV_VLM_001", "x").code_str == "CV_VLM_001"
    finally:
        idx.close()
