"""Multi-input/multi-output ONNX Runtime and TensorRT 10.16 runners (ADR-003)."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from cv_edge_sdk.inference.runner import read_sidecar_meta, sha256_file
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.errors import ov_error

_logger = logging.getLogger(__name__)

MultiBackendName = Literal["onnx_cpu", "onnx_cuda", "trt_fp16", "trt_int8"]

_ORT_TYPE_TO_DTYPE: dict[str, np.dtype[Any]] = {
    "tensor(float)": np.dtype(np.float32),
    "tensor(float16)": np.dtype(np.float16),
    "tensor(double)": np.dtype(np.float64),
    "tensor(int64)": np.dtype(np.int64),
    "tensor(int32)": np.dtype(np.int32),
    "tensor(uint8)": np.dtype(np.uint8),
    "tensor(int8)": np.dtype(np.int8),
    "tensor(bool)": np.dtype(np.bool_),
}


@runtime_checkable
class BaseMultiTensorRunner(Protocol):
    """Contract for multi-input/multi-output ONNX/TRT edge inference runners."""

    @property
    def backend_name(self) -> str: ...

    @property
    def input_names(self) -> tuple[str, ...]: ...

    @property
    def output_names(self) -> tuple[str, ...]: ...

    def infer_multi(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]: ...

    def close(self) -> None: ...


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def _validate_inputs_mapping(
    inputs: Mapping[str, np.ndarray],
    expected_names: tuple[str, ...],
) -> None:
    actual_keys = set(inputs.keys())
    expected_set = set(expected_names)
    if actual_keys != expected_set:
        missing = sorted(expected_set - actual_keys)
        extra = sorted(actual_keys - expected_set)
        raise ov_error(
            "CV_MODEL_002",
            f"Input mismatch: missing={missing}, extra={extra}, expected={list(expected_names)}",
        )
    for name in expected_names:
        arr = inputs[name]
        if not isinstance(arr, np.ndarray) or arr.size == 0:
            raise ov_error("CV_MODEL_002", f"Input '{name}' must be a non-empty numpy.ndarray")
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise ov_error("CV_MODEL_002", f"Input '{name}' contains NaN or Inf values")


def verify_sidecar_sha256(
    model_path: Path,
    *,
    sha_key: str,
    verify_sha256: bool,
    strict_meta: bool,
) -> dict[str, Any]:
    """Validate artifact existence, sidecar JSON integrity, and optional SHA-256 digest."""
    if not model_path.is_file():
        raise ov_error("CV_MODEL_001", f"Model artifact not found: {model_path}")
    if not verify_sha256 and not strict_meta:
        return {}
    try:
        meta = read_sidecar_meta(model_path)
    except (ValueError, OSError) as exc:
        raise ov_error(
            "CV_MODEL_001",
            f"Corrupt or unreadable sidecar metadata for {model_path.name}: {exc}",
        ) from exc
    if strict_meta and not meta:
        raise ov_error("CV_MODEL_001", f"Missing required sidecar metadata for {model_path}")
    if verify_sha256:
        expected_sha = meta.get(sha_key)
        if expected_sha is None:
            if strict_meta:
                raise ov_error("CV_MODEL_001", f"Missing '{sha_key}' in metadata for {model_path}")
        else:
            try:
                actual_sha = sha256_file(model_path)
            except OSError as exc:
                raise ov_error(
                    "CV_MODEL_001", f"Failed hashing artifact {model_path.name}: {exc}"
                ) from exc
            if str(expected_sha).lower() != actual_sha.lower():
                raise ov_error(
                    "CV_MODEL_001",
                    f"SHA-256 mismatch for {model_path.name}: "
                    f"expected={expected_sha}, actual={actual_sha}",
                )
    return meta


class OnnxMultiTensorRunner:
    """Multi-tensor ONNX Runtime CPU/CUDA runner with sidecar SHA-256 verification."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        use_cuda: bool = False,
        require_cuda: bool = False,
        verify_sha256: bool = True,
        strict_meta: bool = False,
        ort_mod: Any | None = None,
    ) -> None:
        self._model_path = Path(model_path)
        self._use_cuda = bool(use_cuda)
        self._require_cuda = bool(require_cuda)
        self._lock = threading.RLock()
        self._meta = verify_sidecar_sha256(
            self._model_path,
            sha_key="onnx_sha256",
            verify_sha256=verify_sha256,
            strict_meta=strict_meta,
        )

        try:
            ort = ort_mod if ort_mod is not None else __import__("onnxruntime")
            if self._use_cuda and hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception as exc:
                    _logger.warning("onnxruntime.preload_dlls warning: %s", exc)

            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if self._use_cuda
                else ["CPUExecutionProvider"]
            )
            sess_opts = ort.SessionOptions() if hasattr(ort, "SessionOptions") else None
            kwargs: dict[str, Any] = {"providers": providers}
            if sess_opts is not None:
                kwargs["sess_options"] = sess_opts
            session = ort.InferenceSession(os.fspath(self._model_path), **kwargs)
            active_providers = (
                list(session.get_providers()) if hasattr(session, "get_providers") else providers
            )
            if self._require_cuda and "CUDAExecutionProvider" not in active_providers:
                raise ov_error(
                    "CV_MODEL_002",
                    f"CUDAExecutionProvider unavailable for {self._model_path.name}: "
                    f"{active_providers}",
                )
            self._backend_name = (
                "onnx_cuda" if "CUDAExecutionProvider" in active_providers else "onnx_cpu"
            )
            self._session: Any = session
            meta_inputs = list(session.get_inputs())
            meta_outputs = list(session.get_outputs())
            if not meta_inputs or not meta_outputs:
                raise ov_error(
                    "CV_MODEL_001",
                    f"ONNX model {self._model_path.name} must expose >=1 input and >=1 output",
                )
            self._input_names = tuple(str(inp.name) for inp in meta_inputs)
            self._output_names = tuple(str(out.name) for out in meta_outputs)
            input_dtypes: dict[str, np.dtype[Any]] = {}
            for inp in meta_inputs:
                inp_type = str(inp.type)
                if inp_type not in _ORT_TYPE_TO_DTYPE:
                    raise ov_error(
                        "CV_MODEL_002",
                        f"Unsupported ONNX input dtype '{inp_type}' for '{inp.name}'",
                    )
                input_dtypes[str(inp.name)] = _ORT_TYPE_TO_DTYPE[inp_type]
            self._input_dtypes = input_dtypes
        except AppError:
            raise
        except Exception as exc:
            raise ov_error(
                "CV_MODEL_001", f"Failed to initialize OnnxMultiTensorRunner: {exc}"
            ) from exc

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def input_names(self) -> tuple[str, ...]:
        return self._input_names

    @property
    def output_names(self) -> tuple[str, ...]:
        return self._output_names

    def infer_multi(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        with self._lock:
            if self._session is None:
                raise ov_error("CV_MODEL_002", "OnnxMultiTensorRunner is closed")
            _validate_inputs_mapping(inputs, self._input_names)
            try:
                feed: dict[str, np.ndarray] = {
                    name: np.ascontiguousarray(inputs[name], dtype=self._input_dtypes[name])
                    for name in self._input_names
                }
                raw_outputs = self._session.run(list(self._output_names), feed)
            except Exception as exc:
                raise ov_error("CV_MODEL_002", f"ONNXRuntime infer_multi failed: {exc}") from exc
            return {
                name: np.asarray(val)
                for name, val in zip(self._output_names, raw_outputs, strict=True)
            }

    def close(self) -> None:
        with self._lock:
            self._session = None


def _trt_dtype_to_torch(trt_mod: Any, torch_mod: Any, trt_dtype: Any) -> Any:
    mapping = {
        trt_mod.DataType.FLOAT: torch_mod.float32,
        trt_mod.DataType.HALF: torch_mod.float16,
        trt_mod.DataType.INT32: torch_mod.int32,
        trt_mod.DataType.INT8: torch_mod.int8,
        trt_mod.DataType.BOOL: torch_mod.bool,
    }
    for opt_trt, opt_torch in (
        ("INT64", "int64"),
        ("UINT8", "uint8"),
        ("BF16", "bfloat16"),
    ):
        t_dt = getattr(trt_mod.DataType, opt_trt, None)
        pt_dt = getattr(torch_mod, opt_torch, None)
        if t_dt is not None and pt_dt is not None:
            mapping[t_dt] = pt_dt

    if trt_dtype not in mapping:
        raise ov_error("CV_MODEL_002", f"Unsupported TensorRT dtype: {trt_dtype!r}")
    return mapping[trt_dtype]


class TrtMultiTensorRunner:
    """Multi-tensor TensorRT 10.16 execution engine using execute_async_v3."""

    def __init__(
        self,
        engine_path: Path | str,
        *,
        backend_name: str = "trt_fp16",
        device: str = "cuda:0",
        verify_sha256: bool = True,
        strict_meta: bool = False,
        trt_mod: Any | None = None,
        torch_mod: Any | None = None,
        trt_logger: Any | None = None,
    ) -> None:
        if not isinstance(device, str) or not device.strip():
            raise ov_error("CV_MODEL_001", "device must be non-blank string")
        self._engine_path = Path(engine_path)
        self._backend_name = backend_name
        self._device = device
        self._lock = threading.RLock()
        self._meta = verify_sidecar_sha256(
            self._engine_path,
            sha_key="engine_sha256",
            verify_sha256=verify_sha256,
            strict_meta=strict_meta,
        )

        self._trt_logger: Any = None
        self._runtime: Any = None
        self._engine: Any = None
        self._context: Any = None

        try:
            if trt_mod is not None:
                trt: Any = trt_mod
            else:
                import tensorrt as _trt_mod

                trt = _trt_mod
            if torch_mod is not None:
                torch: Any = torch_mod
            else:
                import torch as _torch_mod

                torch = _torch_mod
            self._trt = trt
            self._torch = torch

            if trt_logger is not None:
                logger_obj = trt_logger
            elif trt_mod is not None and hasattr(trt_mod, "Logger"):
                severity = getattr(trt_mod.Logger, "WARNING", 2)
                logger_obj = trt_mod.Logger(severity)
            else:
                from cv_edge_sdk.inference.trt import get_trt_logger

                logger_obj = get_trt_logger()
            self._trt_logger = logger_obj

            if strict_meta:
                meta_ver = self._meta.get("trt_version")
                cur_major = str(getattr(trt, "__version__", "")).split(".", 1)[0]
                if meta_ver and cur_major and str(meta_ver).split(".", 1)[0] != cur_major:
                    raise ov_error(
                        "CV_MODEL_001",
                        f"TensorRT version mismatch: engine={meta_ver}, runtime={trt.__version__}",
                    )
                meta_sm = self._meta.get("sm_capability")
                if meta_sm and torch.cuda.is_available():
                    major, minor = torch.cuda.get_device_capability(self._device)
                    actual_sm = f"sm_{major}{minor}"
                    if str(meta_sm) != actual_sm:
                        raise ov_error(
                            "CV_MODEL_001",
                            f"SM capability mismatch: engine={meta_sm}, device={actual_sm}",
                        )

            self._runtime = trt.Runtime(logger_obj)
            engine = self._runtime.deserialize_cuda_engine(self._engine_path.read_bytes())
            if engine is None:
                raise ov_error(
                    "CV_MODEL_001", f"Failed to deserialize TRT engine {self._engine_path}"
                )
            self._engine = engine
            context = self._engine.create_execution_context()
            if context is None:
                raise ov_error("CV_MODEL_001", "Failed to create TRT execution context")
            self._context = context

            in_names: list[str] = []
            out_names: list[str] = []
            for idx in range(int(self._engine.num_io_tensors)):
                t_name = str(self._engine.get_tensor_name(idx))
                mode = self._engine.get_tensor_mode(t_name)
                if mode == trt.TensorIOMode.INPUT:
                    in_names.append(t_name)
                elif mode == trt.TensorIOMode.OUTPUT:
                    out_names.append(t_name)
            if not in_names or not out_names:
                raise ov_error(
                    "CV_MODEL_001",
                    f"TRT engine {self._engine_path.name} must expose >=1 input and >=1 output",
                )

            self._input_names = tuple(in_names)
            self._output_names = tuple(out_names)
        except AppError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise ov_error(
                "CV_MODEL_001", f"Failed to initialize TrtMultiTensorRunner: {exc}"
            ) from exc

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def input_names(self) -> tuple[str, ...]:
        return self._input_names

    @property
    def output_names(self) -> tuple[str, ...]:
        return self._output_names

    def infer_multi(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        with self._lock:
            if self._context is None or self._engine is None:
                raise ov_error("CV_MODEL_002", "TrtMultiTensorRunner is closed")
            _validate_inputs_mapping(inputs, self._input_names)

            try:
                device_tensors: dict[str, Any] = {}
                for name in self._input_names:
                    arr = np.ascontiguousarray(inputs[name])
                    target_pt = _trt_dtype_to_torch(
                        self._trt, self._torch, self._engine.get_tensor_dtype(name)
                    )
                    t_dev = self._torch.as_tensor(arr, device=self._device).to(dtype=target_pt)
                    device_tensors[name] = t_dev
                    ok_shape = self._context.set_input_shape(name, tuple(int(d) for d in arr.shape))
                    if ok_shape is False:
                        raise ov_error(
                            "CV_MODEL_002",
                            f"Failed to set TRT input shape {arr.shape} for '{name}'",
                        )
                    self._context.set_tensor_address(name, int(t_dev.data_ptr()))

                out_tensors: dict[str, Any] = {}
                for out_name in self._output_names:
                    out_shape = tuple(int(d) for d in self._context.get_tensor_shape(out_name))
                    if not out_shape or any(dim < 0 for dim in out_shape):
                        raise ov_error(
                            "CV_MODEL_002",
                            f"Unresolved TRT output shape {out_shape} for '{out_name}'",
                        )
                    out_pt = _trt_dtype_to_torch(
                        self._trt, self._torch, self._engine.get_tensor_dtype(out_name)
                    )
                    out_dev = self._torch.empty(out_shape, dtype=out_pt, device=self._device)
                    out_tensors[out_name] = out_dev
                    self._context.set_tensor_address(out_name, int(out_dev.data_ptr()))

                stream = self._torch.cuda.current_stream(self._device)
                ok_exec = self._context.execute_async_v3(int(stream.cuda_stream))
                if ok_exec is False:
                    raise ov_error("CV_MODEL_002", "TensorRT execute_async_v3 returned False")
                stream.synchronize()

                bf16 = getattr(self._torch, "bfloat16", None)
                results: dict[str, np.ndarray] = {}
                for name, tensor in out_tensors.items():
                    t_out = tensor.detach()
                    if bf16 is not None and getattr(t_out, "dtype", None) == bf16:
                        t_out = t_out.float()
                    results[name] = np.asarray(t_out.cpu().numpy())
                return results
            except AppError:
                raise
            except Exception as exc:
                if _is_cuda_oom(exc):
                    raise ov_error("CV_MODEL_003", f"CUDA OOM in TRT infer_multi: {exc}") from exc
                raise ov_error("CV_MODEL_002", f"TRT infer_multi failed: {exc}") from exc

    def close(self) -> None:
        with self._lock:
            self._context = None
            self._engine = None
            self._runtime = None
            self._trt_logger = None


def create_multi_tensor_runner(
    model_path: Path | str,
    backend: MultiBackendName,
    *,
    device: str = "cuda:0",
    require_cuda: bool = False,
    verify_sha256: bool = True,
    strict_meta: bool = False,
) -> BaseMultiTensorRunner:
    """Create a multi-input/output ONNX or TensorRT runner with OV_ERROR_REGISTRY errors."""
    if backend == "onnx_cpu":
        return OnnxMultiTensorRunner(
            model_path,
            use_cuda=False,
            require_cuda=False,
            verify_sha256=verify_sha256,
            strict_meta=strict_meta,
        )
    if backend == "onnx_cuda":
        return OnnxMultiTensorRunner(
            model_path,
            use_cuda=True,
            require_cuda=require_cuda,
            verify_sha256=verify_sha256,
            strict_meta=strict_meta,
        )
    if backend in ("trt_fp16", "trt_int8"):
        return TrtMultiTensorRunner(
            model_path,
            backend_name=backend,
            device=device,
            verify_sha256=verify_sha256,
            strict_meta=strict_meta,
        )
    raise ov_error("CV_MODEL_001", f"Unsupported multi-tensor backend: {backend!r}")
