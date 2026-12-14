"""CPU unit tests for Wave 8: OpenVinoMultiTensorRunner & EdgeOpenVocabAdapter optimizations."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.adapters.edge_grounder import (
    EdgeOpenVocabAdapter,
    _preprocess_owlvit_bgr_to_nchw,
)
from ov_analytics.runtime import OpenVinoMultiTensorRunner


def _write_dummy_with_sidecar(
    path: Path,
    *,
    payload: bytes = b"dummy-model",
    sha_key: str = "onnx_sha256",
    tamper_sha: bool = False,
) -> None:
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    if tamper_sha:
        digest = "0" * 64
    meta = {
        "schema_version": 1,
        sha_key: digest,
        "input_name": "pixel_values",
        "output_names": ["image_feats", "pred_boxes"],
    }
    Path(f"{path}.meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _make_fake_openvino(
    captured_configs: list[dict[str, Any]],
    *,
    fused_port_names: bool = False,
) -> types.ModuleType:
    class _Port:
        def __init__(
            self,
            any_name: str,
            names: set[str],
            friendly_name: str,
            elem_type: str = "<Type: 'float32'>",
        ) -> None:
            self._any = any_name
            self._names = set(names)
            self._friendly = friendly_name
            self._elem = elem_type

        def get_any_name(self) -> str:
            return self._any

        def get_names(self) -> set[str]:
            return set(self._names)

        def get_node(self) -> Any:
            return types.SimpleNamespace(get_friendly_name=lambda: self._friendly)

        def get_element_type(self) -> str:
            return self._elem

    class _Tensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.data = arr

    class _InferReq:
        def __init__(self, in_any: str) -> None:
            self._in_any = in_any
            self._outs: list[np.ndarray] = []

        def infer(self, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            arr = feed[self._in_any]
            feats = np.full((arr.shape[0], 4, 8), float(arr.mean()), dtype=np.float32)
            boxes = np.full((arr.shape[0], 4, 4), 0.5, dtype=np.float32)
            self._outs = [feats, boxes]
            return {"image_feats": feats, "pred_boxes": boxes}

        def get_output_tensor(self, idx: int) -> _Tensor:
            return _Tensor(self._outs[idx])

    class _Compiled:
        def __init__(self) -> None:
            in_any = "/vision_model/Cast_output_0" if fused_port_names else "pixel_values"
            self.inputs = [
                _Port(
                    in_any,
                    {in_any, "pixel_values"},
                    "pixel_values",
                )
            ]
            self.outputs = [
                _Port(
                    "/ln/out" if fused_port_names else "image_feats",
                    {"/ln/out", "image_feats"} if fused_port_names else {"image_feats"},
                    "image_feats/sink_port_0",
                ),
                _Port("pred_boxes", {"pred_boxes"}, "pred_boxes/sink_port_0"),
            ]
            self._in_any = in_any

        def create_infer_request(self) -> _InferReq:
            return _InferReq(self._in_any)

    class _Core:
        def compile_model(self, _model: str, _device: str, config: dict[str, Any]) -> _Compiled:
            captured_configs.append(dict(config))
            return _Compiled()

    mod = types.ModuleType("openvino")
    mod.Core = _Core  # type: ignore[attr-defined]
    return mod


def test_openvino_multitensor_runner_lifecycle_and_validation(tmp_path: Path) -> None:
    configs: list[dict[str, Any]] = []
    fake_ov = _make_fake_openvino(configs, fused_port_names=True)

    # Validation errors on bad suffix & missing file
    bad_ext = tmp_path / "model.engine"
    bad_ext.write_bytes(b"x")
    with pytest.raises(AppError, match="CV_MODEL_001"):
        OpenVinoMultiTensorRunner(bad_ext, ov_mod=fake_ov).load()

    with pytest.raises(AppError, match="CV_MODEL_001"):
        OpenVinoMultiTensorRunner(tmp_path / "missing.onnx", ov_mod=fake_ov).load()

    # SHA-256 mismatch check
    bad_sha_xml = tmp_path / "bad.xml"
    _write_dummy_with_sidecar(bad_sha_xml, sha_key="xml_sha256", tamper_sha=True)
    with pytest.raises(AppError, match="CV_MODEL_00"):
        OpenVinoMultiTensorRunner(bad_sha_xml, strict_meta=True, ov_mod=fake_ov).load()

    # Constructor validation
    with pytest.raises(ValueError, match="num_threads"):
        OpenVinoMultiTensorRunner(tmp_path / "ok.onnx", num_threads=0)
    with pytest.raises(ValueError, match="performance_hint"):
        OpenVinoMultiTensorRunner(tmp_path / "ok.onnx", performance_hint="FAST")  # type: ignore[arg-type]

    # Happy path with LATENCY + num_threads + fused OpenVINO tensor names
    ok_xml = tmp_path / "owlvit.xml"
    _write_dummy_with_sidecar(ok_xml, payload=b"<net/>", sha_key="xml_sha256")
    runner = OpenVinoMultiTensorRunner(
        ok_xml,
        performance_hint="LATENCY",
        num_threads=8,
        inference_precision="f32",
        verify_sha256=True,
        strict_meta=True,
        ov_mod=fake_ov,
    )
    assert runner.backend_name == "openvino_cpu"
    assert runner.is_loaded is False

    runner.load()
    assert runner.is_loaded is True
    assert runner.input_names == ("pixel_values",)
    assert runner.output_names == ("image_feats", "pred_boxes")
    assert configs[-1] == {
        "PERFORMANCE_HINT": "LATENCY",
        "NUM_STREAMS": "1",
        "INFERENCE_NUM_THREADS": "8",
        "INFERENCE_PRECISION_HINT": "f32",
    }

    pv = np.full((1, 3, 16, 16), 0.25, dtype=np.float32)
    out = runner.infer({"pixel_values": pv})
    assert set(out.keys()) == {"image_feats", "pred_boxes"}
    assert out["image_feats"].shape == (1, 4, 8)
    assert out["image_feats"][0, 0, 0] == pytest.approx(0.25)

    # Alias lookup works and invalid inputs raise CV_MODEL_003
    out_alias = runner.infer({"/vision_model/Cast_output_0": pv})
    assert out_alias["pred_boxes"].shape == (1, 4, 4)

    with pytest.raises(AppError, match="CV_MODEL_003"):
        runner.infer({})
    with pytest.raises(AppError, match="CV_MODEL_003"):
        runner.infer({"pixel_values": pv, "extra": pv})
    with pytest.raises(AppError, match="CV_MODEL_003"):
        runner.infer({"pixel_values": pv, "/vision_model/Cast_output_0": pv})
    with pytest.raises(AppError, match="CV_MODEL_003"):
        bad_nan = pv.copy()
        bad_nan[0, 0, 0, 0] = np.nan
        runner.infer({"pixel_values": bad_nan}, check_finite=True)

    runner.close()
    assert runner.is_loaded is False
    with pytest.raises(AppError, match="CV_MODEL_002"):
        runner.infer({"pixel_values": pv})

    # THROUGHPUT hint sets no implicit NUM_STREAMS=1
    configs.clear()
    tp_runner = OpenVinoMultiTensorRunner(
        ok_xml,
        performance_hint="THROUGHPUT",
        verify_sha256=False,
        ov_mod=fake_ov,
    )
    tp_runner.load()
    assert configs[-1] == {"PERFORMANCE_HINT": "THROUGHPUT"}
    tp_runner.unload()


def test_edge_grounder_prompt_cache_fast_preprocess_and_openvino_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. _preprocess_owlvit_bgr_to_nchw math & error validation
    bgr = np.zeros((24, 32, 3), dtype=np.uint8)
    bgr[:, :, 0] = 255  # Pure blue -> RGB (0, 0, 255)
    nchw = _preprocess_owlvit_bgr_to_nchw(bgr, (32, 32))
    assert nchw.shape == (1, 3, 32, 32)
    assert nchw.dtype == np.float32
    assert nchw[0, 0, 0, 0] < 0.0
    assert nchw[0, 2, 0, 0] > 1.0

    with pytest.raises(AppError, match="CV_GROUND_003"):
        _preprocess_owlvit_bgr_to_nchw(np.zeros((16, 16, 3), dtype=np.float32), (32, 32))

    # 2. Decoupled EdgeOpenVocabAdapter with LRU prompt cache & OpenVINO runner mock
    text_calls: list[list[str]] = []
    runner_calls = {"load": 0, "infer": 0}

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr)

        @property
        def shape(self) -> tuple[int, ...]:
            return self.arr.shape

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

        def reshape(self, *shape: int) -> _FakeTensor:
            return _FakeTensor(self.arr.reshape(*shape))

        def clamp(self, min: float = 1e-6) -> _FakeTensor:
            return _FakeTensor(np.maximum(self.arr, min))

        def __truediv__(self, other: Any) -> _FakeTensor:
            rhs = other.arr if isinstance(other, _FakeTensor) else other
            return _FakeTensor(self.arr / rhs)

        def __getitem__(self, item: Any) -> _FakeTensor:
            return _FakeTensor(self.arr[item])

        def __gt__(self, val: float) -> _FakeTensor:
            return _FakeTensor(self.arr > val)

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = np.float32  # type: ignore[attr-defined]
    fake_torch.bfloat16 = np.float32  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: __import__("contextlib").nullcontext()  # type: ignore[attr-defined]
    fake_torch.is_floating_point = lambda _v: True  # type: ignore[attr-defined]
    fake_torch.tensor = lambda data, **_k: _FakeTensor(np.asarray(data, dtype=np.float32))  # type: ignore[attr-defined]
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)  # type: ignore[attr-defined]
    fake_torch.linalg = types.SimpleNamespace(  # type: ignore[attr-defined]
        norm=lambda x, ord=2, dim=-1, keepdim=True: _FakeTensor(
            np.linalg.norm(x.arr, ord=ord, axis=dim, keepdims=keepdim)
        )
    )

    class _FakeImgProc:
        size = {"height": 64, "width": 64}

    class _FakeProc:
        image_processor = _FakeImgProc()

        def __call__(self, *, text: Any = None, **_kw: Any) -> dict[str, Any]:
            n = len(text[0]) if text else 1
            return {
                "input_ids": _FakeTensor(np.ones((n, 16), dtype=np.int64)),
                "attention_mask": _FakeTensor(np.ones((n, 16), dtype=np.int64)),
            }

        @staticmethod
        def post_process_grounded_object_detection(**_kw: Any) -> list[dict[str, Any]]:
            return [
                {
                    "boxes": _FakeTensor(np.array([[10.0, 12.0, 70.0, 72.0]], dtype=np.float32)),
                    "scores": _FakeTensor(np.array([0.88], dtype=np.float32)),
                    "text_labels": ["car"],
                }
            ]

    class _FakeOwlViTBackbone:
        vision_model = object()

        def get_text_features(self, *, input_ids: _FakeTensor, **_k: Any) -> Any:
            n = int(input_ids.shape[0])
            text_calls.append([f"q{n}"])
            return types.SimpleNamespace(
                pooler_output=_FakeTensor(np.ones((n, 8), dtype=np.float32))
            )

    class _FakeDecoupledModel:
        owlvit = _FakeOwlViTBackbone()
        box_head = object()

        def to(self, *_a: Any, **_k: Any) -> _FakeDecoupledModel:
            return self

        def eval(self) -> _FakeDecoupledModel:
            return self

        def class_predictor(
            self, _feats: Any, q_embeds: _FakeTensor, _q_mask: Any
        ) -> tuple[_FakeTensor, Any]:
            nq = int(q_embeds.shape[1])
            return _FakeTensor(np.ones((1, 4, nq), dtype=np.float32)), None

    class _FakeVisionRunner:
        is_loaded = False

        def load(self) -> None:
            runner_calls["load"] += 1
            self.is_loaded = True

        def infer(
            self, inputs: dict[str, np.ndarray], *, check_finite: bool = True
        ) -> dict[str, np.ndarray]:
            _ = check_finite
            runner_calls["infer"] += 1
            assert inputs["pixel_values"].shape == (1, 3, 64, 64)
            return {
                "image_feats": np.ones((1, 4, 8), dtype=np.float32),
                "pred_boxes": np.full((1, 4, 4), 0.5, dtype=np.float32),
            }

    fake_tr = types.ModuleType("transformers")
    fake_tr.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda *_a, **_k: _FakeProc())  # type: ignore[attr-defined]
    fake_tr.AutoModelForZeroShotObjectDetection = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda *_a, **_k: _FakeDecoupledModel()
    )
    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = types.SimpleNamespace(fromarray=lambda arr: arr)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tr)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)

    runner = _FakeVisionRunner()
    edge = EdgeOpenVocabAdapter(
        device="cpu",
        vision_runner=runner,
        use_fast_preprocess=True,
        max_prompt_cache=2,
    )
    frame = np.full((120, 160, 3), 100, dtype=np.uint8)

    # First call loads runner, strips heavy PyTorch vision_model/box_head, caches prompt tuple
    dets1 = edge.ground(frame, ["car"], score_threshold=0.25)
    assert len(dets1) == 1
    assert runner_calls == {"load": 1, "infer": 1}
    assert len(text_calls) == 1

    # Second call with same prompt reuses cached text embedding
    _ = edge.ground(frame, ["car"], score_threshold=0.25)
    assert runner_calls == {"load": 1, "infer": 2}
    assert len(text_calls) == 1

    # Exceeding max_prompt_cache=2 evicts oldest ("car",) so repeating ("car",) recomputes
    _ = edge.ground(frame, ["bus"], score_threshold=0.25)
    _ = edge.ground(frame, ["truck"], score_threshold=0.25)
    assert len(edge._prompt_cache) == 2
    assert len(text_calls) == 3

    _ = edge.ground(frame, ["car"], score_threshold=0.25)
    assert len(text_calls) == 4

    # Missing output key in vision_runner propagates CV_MODEL_002
    monkeypatch.setattr(runner, "infer", lambda *_a, **_k: {"image_feats": np.ones((1, 4, 8))})
    with pytest.raises(AppError, match="CV_MODEL_002"):
        edge.ground(frame, ["car"], score_threshold=0.25)

    edge.unload()
    assert len(edge._prompt_cache) == 0
