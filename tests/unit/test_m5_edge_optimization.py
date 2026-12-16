"""CPU-verifiable unit tests for MultiTensorRunner, PrecisionGate, and Siglip2EdgeVisionEncoder."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from cv_edge_sdk.inference.runner import build_sidecar_meta, sha256_file, write_sidecar_meta
from cv_edge_sdk.observability.errors import AppError
from onnx import TensorProto, helper

from ov_analytics.adapters import BaseEmbeddingEncoder
from ov_analytics.errors import ov_error
from ov_analytics.runtime import (
    BaseMultiTensorRunner,
    OnnxMultiTensorRunner,
    Siglip2EdgeVisionEncoder,
    TrtMultiTensorRunner,
    VramBudgetGovernor,
    assert_precision_gate_passed,
    create_multi_tensor_runner,
    evaluate_embedding_parity,
    preprocess_siglip2_crops,
)
from ov_analytics.schemas import VramBudgetConfig


def _write_two_input_onnx(path: Path) -> Path:
    """Create a real 2-input / 2-output ONNX graph: out_sum = x + y, out_diff = x - y."""
    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 4])
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 4])
    sum_info = helper.make_tensor_value_info("out_sum", TensorProto.FLOAT, ["N", 4])
    diff_info = helper.make_tensor_value_info("out_diff", TensorProto.FLOAT, ["N", 4])

    add_node = helper.make_node("Add", inputs=["x", "y"], outputs=["out_sum"])
    sub_node = helper.make_node("Sub", inputs=["x", "y"], outputs=["out_diff"])
    graph = helper.make_graph(
        [add_node, sub_node],
        "two_io_graph",
        [x_info, y_info],
        [sum_info, diff_info],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save_model(model, str(path))
    meta = build_sidecar_meta(
        precision="fp32",
        onnx_sha256=sha256_file(path),
        input_name="x",
        output_names=("out_sum", "out_diff"),
    )
    write_sidecar_meta(path, meta)
    return path


def _write_vision_identity_onnx(path: Path, *, dim: int = 8) -> Path:
    """Create a real single-input ONNX vision mock: (N, 3, 4, 4) -> ReduceMean -> (N, dim)."""
    inp_info = helper.make_tensor_value_info("images", TensorProto.FLOAT, ["N", 3, 224, 224])
    out_info = helper.make_tensor_value_info("embeddings", TensorProto.FLOAT, ["N", dim])
    # GlobalAveragePool over H,W -> (N, 3, 1, 1) -> Flatten -> MatMul (3, dim) -> (N, dim)
    w_init = onnx.numpy_helper.from_array(
        np.eye(3, dim, dtype=np.float32),
        name="proj_w",
    )
    pool = helper.make_node("GlobalAveragePool", inputs=["images"], outputs=["pooled"])
    flat = helper.make_node("Flatten", inputs=["pooled"], outputs=["flat"], axis=1)
    mm = helper.make_node("MatMul", inputs=["flat", "proj_w"], outputs=["embeddings"])
    graph = helper.make_graph(
        [pool, flat, mm],
        "tiny_vision",
        [inp_info],
        [out_info],
        initializer=[w_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save_model(model, str(path))
    meta = build_sidecar_meta(
        precision="fp32",
        onnx_sha256=sha256_file(path),
        input_name="images",
        output_names=("embeddings",),
        input_shapes={"min": (1, 3, 224, 224), "opt": (4, 3, 224, 224), "max": (8, 3, 224, 224)},
    )
    write_sidecar_meta(path, meta)
    return path


def test_precision_gate_pass_fail_and_validation() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(size=(12, 64)).astype(np.float32)
    cand_close = ref + 1e-4 * rng.normal(size=(12, 64)).astype(np.float32)

    report_ok, summary_ok = evaluate_embedding_parity(
        "siglip2_vision",
        ref,
        cand_close,
        max_cosine_drop=0.005,
        candidate_backend="trt_fp16",
        fallback_backend="onnx_cuda",
    )
    assert report_ok.passed is True
    assert assert_precision_gate_passed(report_ok) is report_ok
    assert summary_ok.num_samples == 12
    assert summary_ok.min_cosine_sim > 0.999

    cand_bad = cand_close.copy()
    cand_bad[3] = -ref[3]  # Single adversarial outlier fails min_cosine_sim gate!
    report_fail, summary_fail = evaluate_embedding_parity(
        "siglip2_vision",
        ref,
        cand_bad,
        max_cosine_drop=0.005,
    )
    assert report_fail.passed is False
    assert report_fail.error_code == "CV_MODEL_004"
    assert summary_fail.min_cosine_sim < 0.0
    with pytest.raises(AppError) as exc_pg:
        assert_precision_gate_passed(report_fail)
    assert exc_pg.value.code_str == "CV_MODEL_004"

    # Reject NaN / zero-norm / shape mismatch / negative drop, and track raw_max_abs_diff.
    assert summary_ok.raw_max_abs_diff > 0.0
    bad_nan = ref.copy()
    bad_nan[0, 0] = float("nan")
    bad_zero = ref.copy()
    bad_zero[2, :] = 0.0
    for fn in (
        lambda: evaluate_embedding_parity("m", ref, bad_nan),
        lambda: evaluate_embedding_parity("m", ref, bad_zero),
        lambda: evaluate_embedding_parity("m", ref, ref[:, :32]),
        lambda: evaluate_embedding_parity("m", ref, ref, max_cosine_drop=-0.1),
    ):
        with pytest.raises(AppError) as exc_bad:
            fn()
        assert exc_bad.value.code_str == "CV_MODEL_004"


def test_onnx_multi_tensor_runner_real_execution_and_sha_tamper(tmp_path: Path) -> None:
    model_path = _write_two_input_onnx(tmp_path / "two_io.onnx")
    runner = create_multi_tensor_runner(
        model_path, "onnx_cpu", verify_sha256=True, strict_meta=True
    )
    assert isinstance(runner, BaseMultiTensorRunner)
    assert isinstance(runner, OnnxMultiTensorRunner)
    assert runner.backend_name == "onnx_cpu"
    assert runner.input_names == ("x", "y")
    assert runner.output_names == ("out_sum", "out_diff")

    x = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32)
    y = np.array([[0.5, 1.0, 1.5, 2.0], [1.0, 1.0, 1.0, 1.0]], dtype=np.float32)
    out = runner.infer({"x": x, "y": y})
    assert np.allclose(out["out_sum"], x + y)
    assert np.allclose(out["out_diff"], x - y)

    # Missing/extra inputs & NaN fail cleanly with CV_MODEL_002.
    with pytest.raises(AppError) as exc_miss:
        runner.infer({"x": x})
    assert exc_miss.value.code_str == "CV_MODEL_002"

    bad_x = x.copy()
    bad_x[0, 0] = float("inf")
    with pytest.raises(AppError) as exc_inf:
        runner.infer({"x": bad_x, "y": y})
    assert exc_inf.value.code_str == "CV_MODEL_002"

    # Uncastable object dtype fails inside CV_MODEL_002 rather than raw ValueError.
    obj_x = np.array([["bad", "1", "2", "3"]], dtype=object)
    obj_y = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    with pytest.raises(AppError) as exc_cast:
        runner.infer({"x": obj_x, "y": obj_y})
    assert exc_cast.value.code_str == "CV_MODEL_002"

    runner.close()
    with pytest.raises(AppError) as exc_ort_closed:
        runner.infer({"x": x, "y": y})
    assert exc_ort_closed.value.code_str == "CV_MODEL_002"

    # Tampered sidecar SHA-256 fails cleanly with CV_MODEL_001.
    meta_path = model_path.with_name(f"{model_path.name}.meta.json")
    orig_meta = meta_path.read_text(encoding="utf-8")
    meta_path.write_text(
        orig_meta.replace(sha256_file(model_path), "0" * 64),
        encoding="utf-8",
    )
    with pytest.raises(AppError) as exc_sha:
        create_multi_tensor_runner(model_path, "onnx_cpu", verify_sha256=True)
    assert exc_sha.value.code_str == "CV_MODEL_001"

    # Corrupted sidecar JSON fails cleanly with CV_MODEL_001 instead of JSONDecodeError.
    meta_path.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(AppError) as exc_corrupt:
        create_multi_tensor_runner(model_path, "onnx_cpu", strict_meta=True)
    assert exc_corrupt.value.code_str == "CV_MODEL_001"


def test_trt_multi_tensor_runner_lifecycle_and_validation_with_stubs(tmp_path: Path) -> None:
    eng_path = tmp_path / "dummy.engine"
    eng_path.write_bytes(b"FAKE_TRT_ENGINE")
    write_sidecar_meta(
        eng_path,
        build_sidecar_meta(
            precision="fp16",
            trt_version="10.16.1.11",
            engine_sha256=sha256_file(eng_path),
            input_name="a",
            output_names=("c",),
        ),
    )

    class _FakeDataType:
        FLOAT = "FLOAT"
        HALF = "HALF"
        INT32 = "INT32"
        INT8 = "INT8"
        BOOL = "BOOL"

    class _FakeIOMode:
        INPUT = "INPUT"
        OUTPUT = "OUTPUT"

    class _FakeContext:
        def __init__(self, store: dict[str, np.ndarray]) -> None:
            self._store = store
            self._ptrs: dict[str, int] = {}
            self._shapes: dict[str, tuple[int, ...]] = {}

        def set_input_shape(self, name: str, shape: tuple[int, ...]) -> bool:
            self._shapes[name] = shape
            return True

        def get_tensor_shape(self, name: str) -> tuple[int, ...]:
            return self._shapes.get("a", (2, 3))

        def set_tensor_address(self, name: str, ptr: int) -> None:
            self._ptrs[name] = ptr

        def execute_async_v3(self, _stream_ptr: int) -> bool:
            self._store["c_out"][:] = self._store["a_in"] * 2.0 + self._store["b_in"]
            return True

    host_store: dict[str, np.ndarray] = {}

    class _FakeEngine:
        num_io_tensors = 3

        def get_tensor_name(self, idx: int) -> str:
            return ("a", "b", "c")[idx]

        def get_tensor_mode(self, name: str) -> str:
            return _FakeIOMode.OUTPUT if name == "c" else _FakeIOMode.INPUT

        def get_tensor_dtype(self, _name: str) -> str:
            return _FakeDataType.FLOAT

        def create_execution_context(self) -> _FakeContext:
            return _FakeContext(host_store)

    class _FakeRuntime:
        def __init__(self, _logger: Any) -> None:
            pass

        def deserialize_cuda_engine(self, _raw: bytes) -> _FakeEngine:
            return _FakeEngine()

    class _FakeDeviceTensor:
        def __init__(self, arr: np.ndarray, key: str | None = None) -> None:
            self._arr = arr
            if key is not None:
                host_store[key] = self._arr

        def to(self, *, dtype: Any) -> _FakeDeviceTensor:
            return _FakeDeviceTensor(
                self._arr.astype(np.float32), "a_in" if "a_in" not in host_store else "b_in"
            )

        def data_ptr(self) -> int:
            return id(self._arr)

        def detach(self) -> _FakeDeviceTensor:
            return self

        def cpu(self) -> _FakeDeviceTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    fake_stream = types.SimpleNamespace(
        cuda_stream=999,
        synchronize=lambda: None,
        wait_stream=lambda _other: None,
    )
    fake_torch = types.SimpleNamespace(
        float32=np.float32,
        float16=np.float16,
        int32=np.int32,
        int8=np.int8,
        bool=np.bool_,
        as_tensor=lambda arr, device: _FakeDeviceTensor(np.array(arr)),
        empty=lambda shape, dtype, device: _FakeDeviceTensor(
            np.zeros(shape, dtype=np.float32), "c_out"
        ),
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            current_stream=lambda _dev: fake_stream,
            Stream=lambda device: fake_stream,
        ),
    )

    class _FakeLogger:
        WARNING = 2

        def __init__(self, _lvl: int) -> None:
            pass

    fake_trt = types.SimpleNamespace(
        __version__="10.16.1.11",
        DataType=_FakeDataType,
        TensorIOMode=_FakeIOMode,
        Runtime=_FakeRuntime,
        Logger=_FakeLogger,
    )

    runner = TrtMultiTensorRunner(
        eng_path,
        strict_meta=True,
        trt_mod=fake_trt,
        torch_mod=fake_torch,
    )
    assert runner.input_names == ("a", "b")
    assert runner.output_names == ("c",)
    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    b = np.array([[0.5, 0.5, 0.5], [1.0, 1.0, 1.0]], dtype=np.float32)
    res = runner.infer({"a": a, "b": b})
    assert np.allclose(res["c"], a * 2.0 + b)
    runner.close()
    with pytest.raises(AppError) as exc_closed:
        runner.infer({"a": a, "b": b})
    assert exc_closed.value.code_str == "CV_MODEL_002"


def test_siglip2_edge_encoder_preprocessing_chunking_and_governor(tmp_path: Path) -> None:
    model_path = _write_vision_identity_onnx(tmp_path / "vision.onnx", dim=8)
    gov = VramBudgetGovernor(VramBudgetConfig())
    encoder = Siglip2EdgeVisionEncoder(
        model_path,
        backend="onnx_cpu",
        dim=8,
        batch_size=2,
        estimated_vram_mb=1200,
        governor=gov,
    )
    assert isinstance(encoder, BaseEmbeddingEncoder)
    assert not encoder.is_loaded
    assert np.array_equal(
        encoder.encode_crops([]),
        np.zeros((0, 8), dtype=np.float32),
    )

    # Pure OpenCV preprocessing bounds [-1.0, 1.0] & NCHW float32.
    crops = [
        np.full((480, 640, 3), 255, dtype=np.uint8),
        np.zeros((64, 64, 3), dtype=np.uint8),
        np.full((300, 300, 3), 128, dtype=np.uint8),
    ]
    nchw = preprocess_siglip2_crops(crops)
    assert nchw.shape == (3, 3, 224, 224)
    assert nchw.dtype == np.float32
    assert float(nchw[0].min()) >= 0.99 and float(nchw[1].max()) <= -0.99

    embs = encoder.encode_crops(crops)
    assert encoder.is_loaded
    assert embs.shape == (3, 8)
    assert embs.dtype == np.float32
    norms = np.linalg.norm(embs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    # encode_text without text_encoder raises CV_MODEL_001 cleanly.
    with pytest.raises(AppError) as exc_txt:
        encoder.encode_text(["red bag"])
    assert exc_txt.value.code_str == "CV_MODEL_001"

    # VramBudgetGovernor shedding tier "hot" calls encoder.unload().
    assert gov.resident_mb_for("hot") == 1200
    gov.evict_tier("hot")
    assert not encoder.is_loaded
    assert gov.resident_mb_for("hot") == 0

    # Invalid crop shape & non-uint8 dtype raise CV_GROUND_003.
    with pytest.raises(AppError) as exc_crop:
        encoder.encode_crops([np.zeros((32, 32), dtype=np.uint8)])
    assert exc_crop.value.code_str == "CV_GROUND_003"
    with pytest.raises(AppError) as exc_dtype:
        encoder.encode_crops([np.zeros((32, 32, 3), dtype=np.float32)])
    assert exc_dtype.value.code_str == "CV_GROUND_003"

    # Bad NCHW shape raises CV_MODEL_002.
    with pytest.raises(AppError) as exc_nchw:
        encoder.encode_preprocessed_nchw(np.zeros((2, 3, 128, 128), dtype=np.float32))
    assert exc_nchw.value.code_str == "CV_MODEL_002"


def test_trt_bf16_output_and_edge_error_paths_with_stubs(tmp_path: Path) -> None:
    """Verify BF16 output conversion, TRT error wrapping, and explicit SDK runner teardown."""

    class _FakeBf16Tensor:
        def __init__(
            self, arr: np.ndarray, *, key: str | None = None, store: dict[str, Any]
        ) -> None:
            self._arr = arr
            self.dtype = "bf16_dtype" if arr.dtype == np.float32 and key == "y_out" else arr.dtype
            if key is not None:
                store[key] = self

        def to(self, *, dtype: Any) -> _FakeBf16Tensor:
            return _FakeBf16Tensor(self._arr.astype(np.float32), key="x_in", store=t_store)

        def float(self) -> _FakeBf16Tensor:
            self.dtype = np.float32
            return self

        def data_ptr(self) -> int:
            return id(self._arr)

        def detach(self) -> _FakeBf16Tensor:
            return self

        def cpu(self) -> _FakeBf16Tensor:
            return self

        def numpy(self) -> np.ndarray:
            if self.dtype == "bf16_dtype":
                raise TypeError("Got unsupported ScalarType BFloat16")
            return self._arr

    eng_path = tmp_path / "bf16.engine"
    eng_path.write_bytes(b"BF16_ENGINE")
    write_sidecar_meta(
        eng_path,
        build_sidecar_meta(
            precision="fp16",
            trt_version="10.16.1.11",
            engine_sha256=sha256_file(eng_path),
            input_name="x",
            output_names=("y",),
        ),
    )
    t_store: dict[str, Any] = {}

    class _FakeDT:
        FLOAT = "FLOAT"
        HALF = "HALF"
        BF16 = "BF16"
        INT32 = "INT32"
        INT8 = "INT8"
        BOOL = "BOOL"

    class _FakeIO:
        INPUT = "INPUT"
        OUTPUT = "OUTPUT"

    class _FakeCtx:
        def __init__(self) -> None:
            self._shapes: dict[str, tuple[int, ...]] = {}
            self.fail_exec = False
            self.unresolved_out = False

        def set_input_shape(self, name: str, shape: tuple[int, ...]) -> bool:
            if shape[0] == 99:
                return False
            self._shapes[name] = shape
            return True

        def get_tensor_shape(self, name: str) -> tuple[int, ...]:
            if self.unresolved_out and name == "y":
                return (-1, 4)
            return self._shapes.get("x", (2, 4))

        def set_tensor_address(self, _name: str, _ptr: int) -> None:
            pass

        def execute_async_v3(self, _stream: int) -> bool:
            if self.fail_exec:
                return False
            t_store["y_out"]._arr[:] = t_store["x_in"]._arr + 1.0
            return True

    fake_ctx = _FakeCtx()

    class _FakeEng:
        num_io_tensors = 2

        def get_tensor_name(self, idx: int) -> str:
            return ("x", "y")[idx]

        def get_tensor_mode(self, name: str) -> str:
            return _FakeIO.OUTPUT if name == "y" else _FakeIO.INPUT

        def get_tensor_dtype(self, name: str) -> str:
            return _FakeDT.BF16 if name == "y" else _FakeDT.FLOAT

        def create_execution_context(self) -> _FakeCtx:
            return fake_ctx

    fake_trt = types.SimpleNamespace(
        __version__="10.16.1.11",
        DataType=_FakeDT,
        TensorIOMode=_FakeIO,
        Runtime=lambda _l: types.SimpleNamespace(deserialize_cuda_engine=lambda _b: _FakeEng()),
        Logger=types.SimpleNamespace(WARNING=2, __call__=lambda _lvl: None),
    )
    fake_torch = types.SimpleNamespace(
        float32=np.float32,
        float16=np.float16,
        bfloat16="bf16_dtype",
        int32=np.int32,
        int8=np.int8,
        bool=np.bool_,
        as_tensor=lambda arr, device: _FakeBf16Tensor(np.array(arr), store=t_store),
        empty=lambda shape, dtype, device: _FakeBf16Tensor(
            np.zeros(shape, dtype=np.float32), key="y_out", store=t_store
        ),
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            current_stream=lambda _d: types.SimpleNamespace(
                cuda_stream=1, synchronize=lambda: None, wait_stream=lambda _other: None
            ),
            Stream=lambda device: types.SimpleNamespace(
                cuda_stream=2, synchronize=lambda: None, wait_stream=lambda _other: None
            ),
        ),
    )

    runner = TrtMultiTensorRunner(
        eng_path,
        strict_meta=True,
        trt_mod=fake_trt,
        torch_mod=fake_torch,
        trt_logger=object(),
    )
    out = runner.infer({"x": np.ones((2, 4), dtype=np.float32)})
    assert np.allclose(out["y"], 2.0)

    # Trigger set_input_shape=False, unresolved output=-1, and execute_async_v3=False.
    with pytest.raises(AppError) as e_shape:
        runner.infer({"x": np.ones((99, 4), dtype=np.float32)})
    assert e_shape.value.code_str == "CV_MODEL_002"

    fake_ctx.unresolved_out = True
    with pytest.raises(AppError) as e_unres:
        runner.infer({"x": np.ones((3, 4), dtype=np.float32)})
    assert e_unres.value.code_str == "CV_MODEL_002"
    fake_ctx.unresolved_out = False

    fake_ctx.fail_exec = True
    with pytest.raises(AppError) as e_exec:
        runner.infer({"x": np.ones((2, 4), dtype=np.float32)})
    assert e_exec.value.code_str == "CV_MODEL_002"
    runner.close()

    # Check Siglip2EdgeVisionEncoder unload clears _context -> _engine -> _runtime.
    gov = VramBudgetGovernor(VramBudgetConfig())
    dummy_sdk_runner = types.SimpleNamespace(
        _context="ctx",
        _engine="eng",
        _runtime="rt",
        infer=lambda _b: (_ for _ in ()).throw(ov_error("CV_MODEL_003", "CUDA out of memory")),
    )
    enc = Siglip2EdgeVisionEncoder(tmp_path / "m.engine", governor=gov)
    enc._runner = dummy_sdk_runner  # type: ignore[assignment]
    with pytest.raises(AppError) as e_oom:
        enc.encode_preprocessed_nchw(np.zeros((1, 3, 224, 224), dtype=np.float32))
    assert e_oom.value.code_str == "CV_MODEL_003"
    assert not enc.is_loaded
    assert dummy_sdk_runner._context is None
    assert dummy_sdk_runner._engine is None
    assert dummy_sdk_runner._runtime is None
