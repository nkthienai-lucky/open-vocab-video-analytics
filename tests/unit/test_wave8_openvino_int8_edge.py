"""CPU unit tests for Wave 8: OpenVinoMultiTensorRunner & EdgeOpenVocabAdapter optimizations."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from concurrent.futures import ThreadPoolExecutor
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
    bin_payload: bytes | None = None,
    bin_sha_override: str | None = None,
    tamper_sha: bool = False,
) -> None:
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    if tamper_sha:
        digest = "0" * 64
    meta: dict[str, Any] = {
        "schema_version": 1,
        sha_key: digest,
        "input_name": "pixel_values",
        "output_names": ["image_feats", "pred_boxes"],
    }
    if bin_payload is not None:
        bin_path = path.with_suffix(".bin")
        bin_path.write_bytes(bin_payload)
        meta["bin_sha256"] = bin_sha_override or hashlib.sha256(bin_payload).hexdigest()
    elif bin_sha_override is not None:
        meta["bin_sha256"] = bin_sha_override
    Path(f"{path}.meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _make_fake_openvino(
    captured_configs: list[dict[str, Any]],
    *,
    fused_port_names: bool = False,
    dict_only_infer: bool = False,
    bf16_input: bool = False,
    duplicate_out_names: bool = False,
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

    class _InferReqDictOnly:
        def __init__(self, in_any: str) -> None:
            self._in_any = in_any

        def infer(self, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            arr = feed[self._in_any]
            feats = np.full((arr.shape[0], 4, 8), float(arr.mean()), dtype=np.float32)
            boxes = np.full((arr.shape[0], 4, 4), 0.5, dtype=np.float32)
            key_f = "/ln/out" if fused_port_names else "image_feats"
            return {key_f: feats, "pred_boxes": boxes}

    class _InferReqTensor(_InferReqDictOnly):
        def __init__(self, in_any: str) -> None:
            super().__init__(in_any)
            self._outs: list[np.ndarray] = []

        def infer(self, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            res = super().infer(feed)
            self._outs = list(res.values())
            return res

        def get_output_tensor(self, idx: int) -> _Tensor:
            return _Tensor(self._outs[idx])

    class _Compiled:
        def __init__(self) -> None:
            in_any = "/vision_model/Cast_output_0" if fused_port_names else "pixel_values"
            in_type = "<Type: 'bf16'>" if bf16_input else "<Type: 'float32'>"
            self.inputs = [_Port(in_any, {in_any, "pixel_values"}, "pixel_values", in_type)]
            second_out = "image_feats" if duplicate_out_names else "pred_boxes"
            self.outputs = [
                _Port(
                    "/ln/out" if fused_port_names else "image_feats",
                    {"/ln/out", "image_feats"} if fused_port_names else {"image_feats"},
                    "image_feats/sink_port_0",
                ),
                _Port(second_out, {second_out}, f"{second_out}/sink_port_0"),
            ]
            self._in_any = in_any

        def create_infer_request(self) -> Any:
            return (
                _InferReqDictOnly(self._in_any)
                if dict_only_infer
                else _InferReqTensor(self._in_any)
            )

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

    # SHA-256 mismatch check (.xml and .bin)
    bad_sha_xml = tmp_path / "bad.xml"
    _write_dummy_with_sidecar(bad_sha_xml, sha_key="xml_sha256", tamper_sha=True)
    with pytest.raises(AppError, match="CV_MODEL_00"):
        OpenVinoMultiTensorRunner(bad_sha_xml, strict_meta=True, ov_mod=fake_ov).load()

    missing_bin_xml = tmp_path / "missing_bin.xml"
    _write_dummy_with_sidecar(
        missing_bin_xml, payload=b"<net/>", sha_key="xml_sha256", bin_sha_override="abc123"
    )
    with pytest.raises(AppError, match="CV_MODEL_001"):
        OpenVinoMultiTensorRunner(missing_bin_xml, strict_meta=True, ov_mod=fake_ov).load()

    bad_bin_xml = tmp_path / "bad_bin.xml"
    _write_dummy_with_sidecar(
        bad_bin_xml,
        payload=b"<net/>",
        sha_key="xml_sha256",
        bin_payload=b"real-weights",
        bin_sha_override="0" * 64,
    )
    with pytest.raises(AppError, match="CV_MODEL_001"):
        OpenVinoMultiTensorRunner(bad_bin_xml, strict_meta=True, ov_mod=fake_ov).load()

    no_bin_sha_xml = tmp_path / "no_bin_sha.xml"
    _write_dummy_with_sidecar(no_bin_sha_xml, payload=b"<net/>", sha_key="xml_sha256")
    with pytest.raises(AppError, match="CV_MODEL_001"):
        OpenVinoMultiTensorRunner(no_bin_sha_xml, strict_meta=True, ov_mod=fake_ov).load()

    # Constructor strict validation (including rejecting float / bool / bad hint)
    with pytest.raises(ValueError, match="num_threads"):
        OpenVinoMultiTensorRunner(tmp_path / "ok.onnx", num_threads=0)
    with pytest.raises(ValueError, match="num_threads"):
        OpenVinoMultiTensorRunner(tmp_path / "ok.onnx", num_threads=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_streams"):
        OpenVinoMultiTensorRunner(tmp_path / "ok.onnx", num_streams=True)
    with pytest.raises(ValueError, match="performance_hint"):
        OpenVinoMultiTensorRunner(tmp_path / "ok.onnx", performance_hint="FAST")  # type: ignore[arg-type]

    # Reject bf16 & duplicate port names on compile
    ok_xml = tmp_path / "owlvit.xml"
    _write_dummy_with_sidecar(
        ok_xml, payload=b"<net/>", sha_key="xml_sha256", bin_payload=b"weights-ok"
    )
    with pytest.raises(AppError, match="CV_MODEL_002"):
        OpenVinoMultiTensorRunner(
            ok_xml, strict_meta=True, ov_mod=_make_fake_openvino([], bf16_input=True)
        ).load()
    with pytest.raises(AppError, match="CV_MODEL_001"):
        OpenVinoMultiTensorRunner(
            ok_xml, strict_meta=True, ov_mod=_make_fake_openvino([], duplicate_out_names=True)
        ).load()

    # Lazy infer() auto-loads; LATENCY + num_threads + .bin SHA-256 + fused tensor names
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

    pv = np.full((1, 3, 16, 16), 0.25, dtype=np.float32)
    out = runner.infer({"pixel_values": pv})
    assert runner.is_loaded is True
    assert runner.input_names == ("pixel_values",)
    assert runner.output_names == ("image_feats", "pred_boxes")
    assert configs[-1] == {
        "PERFORMANCE_HINT": "LATENCY",
        "NUM_STREAMS": "1",
        "INFERENCE_NUM_THREADS": "8",
        "INFERENCE_PRECISION_HINT": "f32",
    }
    assert set(out.keys()) == {"image_feats", "pred_boxes"}
    assert out["image_feats"].shape == (1, 4, 8)
    assert out["image_feats"][0, 0, 0] == pytest.approx(0.25)

    # Alias lookup + check_finite=False + CV_MODEL_002 for all bad inputs (never CV_MODEL_003)
    assert runner.infer({"/vision_model/Cast_output_0": pv})["pred_boxes"].shape == (1, 4, 4)
    bad_nan = pv.copy()
    bad_nan[0, 0, 0, 0] = np.nan
    with pytest.raises(AppError, match="CV_MODEL_002"):
        runner.infer({"pixel_values": bad_nan}, check_finite=True)
    assert "image_feats" in runner.infer({"pixel_values": bad_nan}, check_finite=False)

    for bad_feed in (
        "not-a-mapping",
        {},
        {"pixel_values": pv, "extra": pv},
        {"pixel_values": pv, "/vision_model/Cast_output_0": pv},
        {"pixel_values": [1.0, 2.0]},
        {"pixel_values": np.empty((0, 3), dtype=np.float32)},
        {"pixel_values": np.array([["bad"]], dtype=object)},
    ):
        with pytest.raises(AppError, match="CV_MODEL_002"):
            runner.infer(bad_feed)  # type: ignore[arg-type]

    # Reversible unload() -> load(), vs permanent close() -> CV_MODEL_002 on load() and infer()
    runner.unload()
    assert runner.is_loaded is False
    runner.load()
    assert runner.is_loaded is True

    runner.close()
    assert runner.is_loaded is False
    with pytest.raises(AppError, match="CV_MODEL_002"):
        runner.infer({"pixel_values": pv})
    with pytest.raises(AppError, match="CV_MODEL_002"):
        runner.load()

    # THROUGHPUT hint + dict-only infer fallback (no get_output_tensor)
    configs.clear()
    tp_runner = OpenVinoMultiTensorRunner(
        ok_xml,
        performance_hint="THROUGHPUT",
        verify_sha256=False,
        ov_mod=_make_fake_openvino(configs, fused_port_names=True, dict_only_infer=True),
    )
    tp_runner.load()
    assert configs[-1] == {"PERFORMANCE_HINT": "THROUGHPUT"}
    tp_out = tp_runner.infer({"pixel_values": pv})
    assert set(tp_out.keys()) == {"image_feats", "pred_boxes"}
    tp_runner.close()


def test_openvino_multitensor_runner_real_openvino_concurrent(tmp_path: Path) -> None:
    ov = pytest.importorskip("openvino")
    from cv_edge_sdk.inference.runner import sha256_file, write_sidecar_meta
    from openvino import opset13 as ops

    param = ops.parameter([1, 4], ov.Type.f32, name="x")
    param.get_output_tensor(0).set_names({"x"})
    const = ops.constant(np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32), ov.Type.f32)
    add = ops.add(param, const, name="y")
    add.get_output_tensor(0).set_names({"y"})
    ir_xml = tmp_path / "tiny_real.xml"
    ov.save_model(ov.Model([add], [param], "tiny_real"), str(ir_xml))

    write_sidecar_meta(
        ir_xml,
        {
            "schema_version": 1,
            "xml_sha256": sha256_file(ir_xml),
            "bin_sha256": sha256_file(ir_xml.with_suffix(".bin")),
            "input_name": "x",
            "output_names": ["y"],
        },
    )

    runner = OpenVinoMultiTensorRunner(
        ir_xml, performance_hint="LATENCY", num_threads=2, strict_meta=True
    )
    runner.load()
    try:
        assert runner.input_names == ("x",)
        assert runner.output_names == ("y",)

        def _call(v: float) -> np.ndarray:
            return runner.infer({"x": np.full((1, 4), v, dtype=np.float32)})["y"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_call, [0.5, 1.5, 2.5, 3.5]))
        assert results[0][0].tolist() == pytest.approx([1.5, 2.5, 3.5, 4.5])
        assert results[3][0].tolist() == pytest.approx([4.5, 5.5, 6.5, 7.5])
    finally:
        runner.close()


def test_edge_grounder_prompt_cache_fast_preprocess_and_openvino_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. _preprocess_owlvit_bgr_to_nchw math & error validation
    bgr = np.zeros((24, 32, 3), dtype=np.uint8)
    bgr[:, :, 0] = 255
    nchw = _preprocess_owlvit_bgr_to_nchw(bgr, (32, 32))
    assert nchw.shape == (1, 3, 32, 32)
    assert nchw.dtype == np.float32
    assert nchw[0, 0, 0, 0] < 0.0
    assert nchw[0, 2, 0, 0] > 1.0

    with pytest.raises(AppError, match="CV_GROUND_003"):
        _preprocess_owlvit_bgr_to_nchw(np.zeros((16, 16, 3), dtype=np.float32), (32, 32))

    # 2. Decoupled EdgeOpenVocabAdapter with LRU cache (move_to_end), L2 norm & pruning assertions
    text_calls: list[list[str]] = []
    observed_norms: list[np.ndarray] = []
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
    fake_torch.reshape = lambda t, shape: _FakeTensor(np.reshape(t.arr, shape))  # type: ignore[attr-defined]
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
        def __init__(self) -> None:
            self.vision_model = object()

        def get_text_features(self, *, input_ids: _FakeTensor, **_k: Any) -> Any:
            n = int(input_ids.shape[0])
            text_calls.append([f"q{n}"])
            return types.SimpleNamespace(
                pooler_output=_FakeTensor(np.full((n, 8), 3.0, dtype=np.float32))
            )

    class _FakeDecoupledModel:
        def __init__(self) -> None:
            self.owlvit = _FakeOwlViTBackbone()
            self.box_head = object()

        def to(self, *_a: Any, **_k: Any) -> _FakeDecoupledModel:
            return self

        def eval(self) -> _FakeDecoupledModel:
            return self

        def image_embedder(self, *, pixel_values: _FakeTensor, **_k: Any) -> tuple[_FakeTensor]:
            _ = pixel_values
            return (_FakeTensor(np.ones((1, 2, 2, 8), dtype=np.float32)),)

        def box_predictor(self, *_a: Any) -> _FakeTensor:
            return _FakeTensor(np.full((1, 4, 4), 0.5, dtype=np.float32))

        def class_predictor(
            self, _feats: Any, q_embeds: _FakeTensor, _q_mask: Any
        ) -> tuple[_FakeTensor, Any]:
            observed_norms.append(np.linalg.norm(q_embeds.arr, axis=-1))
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

    # First call loads runner, prunes PyTorch vision_model/box_head, normalizes text_embeds
    dets1 = edge.ground(frame, ["car"], score_threshold=0.25)
    assert len(dets1) == 1
    assert runner_calls == {"load": 1, "infer": 1}
    assert len(text_calls) == 1
    assert observed_norms[-1] == pytest.approx(1.0)
    assert not hasattr(edge._model.owlvit, "vision_model")
    assert not hasattr(edge._model, "box_head")

    # LRU test: insert bus -> touch car (moves car to MRU) -> insert truck evicts bus, keeps car
    _ = edge.ground(frame, ["bus"], score_threshold=0.25)
    assert len(text_calls) == 2
    _ = edge.ground(frame, ["car"], score_threshold=0.25)
    assert len(text_calls) == 2
    _ = edge.ground(frame, ["truck"], score_threshold=0.25)
    assert len(text_calls) == 3
    assert set(edge._prompt_cache.keys()) == {("car",), ("truck",)}
    _ = edge.ground(frame, ["car"], score_threshold=0.25)
    assert len(text_calls) == 3

    # Unload clears cache & reload works cleanly
    edge.unload()
    assert len(edge._prompt_cache) == 0
    edge.load()
    assert edge.is_loaded is True

    # Missing output key in vision_runner propagates CV_MODEL_002
    monkeypatch.setattr(runner, "infer", lambda *_a, **_k: {"image_feats": np.ones((1, 4, 8))})
    with pytest.raises(AppError, match="CV_MODEL_002"):
        edge.ground(frame, ["car"], score_threshold=0.25)
    edge.unload()

    # PyTorch-decoupled path (vision_runner=None) keeps submodules & runs image_embedder
    edge_pt = EdgeOpenVocabAdapter(device="cpu", vision_runner=None, use_fast_preprocess=True)
    assert len(edge_pt.ground(frame, ["car"], score_threshold=0.25)) == 1
    assert hasattr(edge_pt._model.owlvit, "vision_model")
    edge_pt.unload()
