"""Zero-Torch multi-input/output OpenVINO CPU runner conforming to MultiTensorRunner."""

from __future__ import annotations

import os
import threading
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

import numpy as np
from cv_edge_sdk.inference.multi_tensor import verify_sidecar_sha256
from cv_edge_sdk.inference.runner import sha256_file
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.errors import OV_ERROR_REGISTRY, ov_error

PerformanceHint = Literal["LATENCY", "THROUGHPUT"]

_SUPPORTED_SUFFIXES = frozenset({".onnx", ".xml"})
_OV_CORE_LOCK = threading.RLock()
_SHARED_OV_CORE: Any = None


def _get_shared_ov_core(ov_module: Any) -> Any:
    global _SHARED_OV_CORE
    with _OV_CORE_LOCK:
        if _SHARED_OV_CORE is None:
            _SHARED_OV_CORE = ov_module.Core()
        return _SHARED_OV_CORE


_OV_TYPE_TO_DTYPE: dict[str, np.dtype[Any]] = {
    "float32": np.dtype(np.float32),
    "f32": np.dtype(np.float32),
    "float64": np.dtype(np.float64),
    "f64": np.dtype(np.float64),
    "float16": np.dtype(np.float16),
    "f16": np.dtype(np.float16),
    "int64": np.dtype(np.int64),
    "i64": np.dtype(np.int64),
    "int64_t": np.dtype(np.int64),
    "int32": np.dtype(np.int32),
    "i32": np.dtype(np.int32),
    "int32_t": np.dtype(np.int32),
    "int8": np.dtype(np.int8),
    "i8": np.dtype(np.int8),
    "int8_t": np.dtype(np.int8),
    "uint8": np.dtype(np.uint8),
    "u8": np.dtype(np.uint8),
    "uint8_t": np.dtype(np.uint8),
    "boolean": np.dtype(np.bool_),
    "bool": np.dtype(np.bool_),
}


def _resolve_ov_dtype(ov_type: Any) -> np.dtype[Any] | None:
    """Map an OpenVINO element_type representation to a NumPy dtype (rejecting bf16 truncation)."""
    raw = str(ov_type).strip().lower()
    if "bf16" in raw or "bfloat16" in raw:
        return None
    if "'" in raw:
        parts = raw.split("'")
        if len(parts) >= 2 and parts[1] in _OV_TYPE_TO_DTYPE:
            return _OV_TYPE_TO_DTYPE[parts[1]]
    for token, dtype in _OV_TYPE_TO_DTYPE.items():
        if token == raw or f"'{token}'" in raw:
            return dtype
    if hasattr(ov_type, "to_dtype"):
        try:
            dt: np.dtype[Any] = np.dtype(ov_type.to_dtype())
            return dt
        except Exception:
            return None
    return None


def _resolve_port_names(
    port: Any, port_idx: int, known_names: set[str]
) -> tuple[str, str, set[str]]:
    """Return (canonical_name, ov_raw_key, all_aliases) resolving fused OpenVINO tensor names."""
    node_friendly: str | None = None
    if hasattr(port, "get_node"):
        with suppress(Exception):
            node = port.get_node()
            if node is not None and hasattr(node, "get_friendly_name"):
                node_friendly = str(node.get_friendly_name())

    any_name: str | None = None
    if hasattr(port, "get_any_name"):
        with suppress(Exception):
            any_name = str(port.get_any_name())
    raw_key = any_name or node_friendly or f"port_{port_idx}"

    aliases: set[str] = {raw_key}
    if hasattr(port, "get_names"):
        with suppress(Exception):
            aliases.update(str(n) for n in port.get_names())

    for candidate in sorted(aliases):
        if candidate in known_names:
            return candidate, raw_key, aliases
    plain = [n for n in sorted(aliases) if "/" not in n]
    if plain:
        return plain[0], raw_key, aliases
    if node_friendly is not None and node_friendly in aliases:
        return node_friendly, raw_key, aliases
    return raw_key, raw_key, aliases


def _extract_known_port_sets(meta: dict[str, Any] | None) -> tuple[set[str], set[str]]:
    known_inputs: set[str] = set()
    known_outputs: set[str] = set()
    if not isinstance(meta, dict):
        return known_inputs, known_outputs
    inp_n = meta.get("input_name")
    if isinstance(inp_n, str) and inp_n:
        known_inputs.add(inp_n)
    inp_ns = meta.get("input_names")
    if isinstance(inp_ns, (list, tuple)):
        known_inputs.update(str(n) for n in inp_ns if isinstance(n, str) and n)
    out_n = meta.get("output_name")
    if isinstance(out_n, str) and out_n:
        known_outputs.add(out_n)
    out_ns = meta.get("output_names")
    if isinstance(out_ns, (list, tuple)):
        known_outputs.update(str(n) for n in out_ns if isinstance(n, str) and n)
    return known_inputs, known_outputs


class OpenVinoMultiTensorRunner:
    """Thread-safe OpenVINO CPU multi-tensor inference runner for .onnx and IR .xml models."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        device: str = "CPU",
        performance_hint: PerformanceHint = "LATENCY",
        num_streams: int | None = None,
        num_threads: int | None = None,
        enable_hyper_threading: bool | None = None,
        inference_precision: str | None = None,
        verify_sha256: bool = True,
        strict_meta: bool = False,
        ov_mod: Any | None = None,
    ) -> None:
        if performance_hint not in ("LATENCY", "THROUGHPUT"):
            raise ValueError(
                f"performance_hint must be 'LATENCY' or 'THROUGHPUT', got {performance_hint!r}"
            )
        if num_streams is not None and (
            isinstance(num_streams, bool) or not isinstance(num_streams, int) or num_streams < 1
        ):
            raise ValueError(f"num_streams must be strict int >= 1 or None, got {num_streams!r}")
        if num_threads is not None and (
            isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 1
        ):
            raise ValueError(f"num_threads must be strict int >= 1 or None, got {num_threads!r}")
        if enable_hyper_threading is not None and not isinstance(enable_hyper_threading, bool):
            raise ValueError(
                f"enable_hyper_threading must be bool or None, got {enable_hyper_threading!r}"
            )
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-blank string")

        self._model_path = Path(model_path)
        self._device = device.strip()
        self._performance_hint: PerformanceHint = performance_hint
        self._num_streams = (
            int(num_streams)
            if num_streams is not None
            else (1 if performance_hint == "LATENCY" else None)
        )
        self._num_threads = int(num_threads) if num_threads is not None else None
        self._enable_hyper_threading = enable_hyper_threading
        self._inference_precision = (
            inference_precision.strip() if isinstance(inference_precision, str) else None
        )
        self._verify_sha256 = bool(verify_sha256)
        self._strict_meta = bool(strict_meta)
        self._ov_mod = ov_mod

        self._lock = threading.RLock()
        self._compiled: Any = None
        self._request: Any = None
        self._meta: dict[str, Any] | None = None
        self._input_names: tuple[str, ...] = ()
        self._output_names: tuple[str, ...] = ()
        self._input_dtypes: dict[str, np.dtype[Any]] = {}
        self._input_ov_keys: dict[str, str] = {}
        self._input_alias_to_canonical: dict[str, str] = {}
        self._output_alias_to_canonical: dict[str, str] = {}
        self._permanently_closed = False

    @property
    def backend_name(self) -> str:
        return "openvino_cpu"

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._compiled is not None and self._request is not None

    @property
    def input_names(self) -> tuple[str, ...]:
        with self._lock:
            return self._input_names

    @property
    def output_names(self) -> tuple[str, ...]:
        with self._lock:
            return self._output_names

    @property
    def metadata(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._meta) if self._meta is not None else None

    def _verify_ir_bin_sha256(self, meta: dict[str, Any] | None) -> None:
        if not self._verify_sha256:
            return
        bin_path = self._model_path.with_suffix(".bin")
        expected_bin_sha = meta.get("bin_sha256") if isinstance(meta, dict) else None
        if isinstance(expected_bin_sha, str) and expected_bin_sha.strip():
            if not bin_path.is_file():
                raise ov_error(
                    "CV_MODEL_001",
                    f"Missing OpenVINO IR weights file '{bin_path}' referenced by bin_sha256",
                )
            actual_bin_sha = sha256_file(bin_path)
            if actual_bin_sha != expected_bin_sha.strip():
                raise ov_error(
                    "CV_MODEL_001",
                    f"OpenVINO IR weights SHA-256 mismatch for '{bin_path.name}'",
                )
        elif self._strict_meta:
            raise ov_error(
                "CV_MODEL_001",
                f"Sidecar metadata missing required 'bin_sha256' for '{self._model_path.name}'",
            )

    def load(self) -> None:
        """Verify model & sidecar, compile OpenVINO model for target device, and warm request."""
        with self._lock:
            if self._permanently_closed:
                raise ov_error(
                    "CV_MODEL_002",
                    f"OpenVinoMultiTensorRunner for '{self._model_path.name}' was closed",
                )
            if self._compiled is not None and self._request is not None:
                return
            suffix = self._model_path.suffix.lower()
            if suffix not in _SUPPORTED_SUFFIXES:
                raise ov_error(
                    "CV_MODEL_001",
                    f"Unsupported model suffix '{suffix}' for OpenVinoMultiTensorRunner "
                    f"(expected .onnx or .xml): {self._model_path}",
                )
            if not self._model_path.is_file():
                raise ov_error("CV_MODEL_001", f"Model file not found: {self._model_path}")

            sha_key = "onnx_sha256" if suffix == ".onnx" else "xml_sha256"
            meta = verify_sidecar_sha256(
                self._model_path,
                sha_key=sha_key,
                verify_sha256=self._verify_sha256,
                strict_meta=self._strict_meta,
                registry=OV_ERROR_REGISTRY,
            )
            if suffix == ".xml":
                self._verify_ir_bin_sha256(meta)
            known_inputs, known_outputs = _extract_known_port_sets(meta)

            try:
                ov = self._ov_mod
                ov_config: dict[str, Any] = {"PERFORMANCE_HINT": self._performance_hint}
                if self._num_streams is not None:
                    ov_config["NUM_STREAMS"] = str(self._num_streams)
                if self._num_threads is not None:
                    ov_config["INFERENCE_NUM_THREADS"] = str(self._num_threads)
                if self._enable_hyper_threading is not None:
                    ov_config["ENABLE_HYPER_THREADING"] = (
                        "YES" if self._enable_hyper_threading else "NO"
                    )
                if self._inference_precision:
                    ov_config["INFERENCE_PRECISION_HINT"] = self._inference_precision

                if ov is None:
                    import openvino as _ov_runtime

                    with _OV_CORE_LOCK:
                        core = _get_shared_ov_core(_ov_runtime)
                        compiled = core.compile_model(
                            os.fspath(self._model_path), self._device, ov_config
                        )
                else:
                    core = ov.Core()
                    compiled = core.compile_model(
                        os.fspath(self._model_path), self._device, ov_config
                    )
                ports_in = list(compiled.inputs)
                ports_out = list(compiled.outputs)
                if not ports_in or not ports_out:
                    raise ov_error(
                        "CV_MODEL_001",
                        f"OpenVINO model {self._model_path.name} must expose >=1 input and output",
                    )

                in_names: list[str] = []
                in_dtypes: dict[str, np.dtype[Any]] = {}
                in_ov_keys: dict[str, str] = {}
                in_aliases: dict[str, str] = {}
                for idx, port in enumerate(ports_in):
                    canonical, raw_key, aliases = _resolve_port_names(port, idx, known_inputs)
                    if canonical in in_dtypes:
                        raise ov_error(
                            "CV_MODEL_001",
                            f"Duplicate OpenVINO input canonical port name '{canonical}'",
                        )
                    resolved_dt = _resolve_ov_dtype(port.get_element_type())
                    if resolved_dt is None:
                        raise ov_error(
                            "CV_MODEL_002",
                            f"Unsupported OpenVINO input dtype '{port.get_element_type()}' "
                            f"for '{canonical}'",
                        )
                    for alias in aliases:
                        if alias in in_aliases and in_aliases[alias] != canonical:
                            raise ov_error(
                                "CV_MODEL_001",
                                f"OpenVINO input alias collision '{alias}' across ports",
                            )
                        in_aliases[alias] = canonical
                    in_names.append(canonical)
                    in_dtypes[canonical] = resolved_dt
                    in_ov_keys[canonical] = raw_key

                out_names: list[str] = []
                seen_out: set[str] = set()
                out_aliases: dict[str, str] = {}
                for idx, port in enumerate(ports_out):
                    canonical, _raw_key, aliases = _resolve_port_names(port, idx, known_outputs)
                    if canonical in seen_out:
                        raise ov_error(
                            "CV_MODEL_001",
                            f"Duplicate OpenVINO output canonical port name '{canonical}'",
                        )
                    seen_out.add(canonical)
                    for alias in aliases:
                        if alias in out_aliases and out_aliases[alias] != canonical:
                            raise ov_error(
                                "CV_MODEL_001",
                                f"OpenVINO output alias collision '{alias}' across ports",
                            )
                        out_aliases[alias] = canonical
                    out_names.append(canonical)

                request = compiled.create_infer_request()

                self._meta = meta
                self._compiled = compiled
                self._request = request
                self._input_names = tuple(in_names)
                self._output_names = tuple(out_names)
                self._input_dtypes = in_dtypes
                self._input_ov_keys = in_ov_keys
                self._input_alias_to_canonical = in_aliases
                self._output_alias_to_canonical = out_aliases
            except AppError:
                raise
            except Exception as exc:
                raise ov_error(
                    "CV_MODEL_001",
                    f"Failed to compile OpenVINO model '{self._model_path.name}': {exc}",
                ) from exc

    def _validate_inputs(
        self,
        inputs: Mapping[str, np.ndarray],
        *,
        check_finite: bool,
    ) -> dict[str, np.ndarray]:
        if not isinstance(inputs, Mapping):
            raise ov_error("CV_MODEL_002", "inputs must be a Mapping of tensor_name -> ndarray")

        canonical_inputs: dict[str, np.ndarray] = {}
        extra: list[str] = []
        for key, val in inputs.items():
            canonical = self._input_alias_to_canonical.get(key)
            if canonical is None:
                extra.append(key)
            elif canonical in canonical_inputs:
                raise ov_error(
                    "CV_MODEL_002",
                    f"Duplicate alias provided for OpenVINO input '{canonical}': '{key}'",
                )
            else:
                canonical_inputs[canonical] = val

        if extra:
            raise ov_error(
                "CV_MODEL_002",
                f"Unexpected OpenVINO input tensor(s): {extra}",
            )
        missing = [name for name in self._input_names if name not in canonical_inputs]
        if missing:
            raise ov_error(
                "CV_MODEL_002",
                f"Missing required OpenVINO input tensor(s): {missing}",
            )

        feed: dict[str, np.ndarray] = {}
        for name in self._input_names:
            arr = canonical_inputs[name]
            if not isinstance(arr, np.ndarray):
                raise ov_error(
                    "CV_MODEL_002",
                    f"Input '{name}' must be numpy.ndarray, got {type(arr).__name__}",
                )
            if arr.size == 0:
                raise ov_error("CV_MODEL_002", f"Input '{name}' must be non-empty")
            target_dt = self._input_dtypes[name]
            if (
                check_finite
                and np.issubdtype(arr.dtype, np.floating)
                and not np.isfinite(arr).all()
            ):
                raise ov_error("CV_MODEL_002", f"Input '{name}' contains NaN or Inf values")
            try:
                feed[self._input_ov_keys[name]] = np.ascontiguousarray(arr, dtype=target_dt)
            except (TypeError, ValueError) as exc:
                raise ov_error(
                    "CV_MODEL_002",
                    f"Input '{name}' with dtype {arr.dtype} cannot cast to {target_dt}: {exc}",
                ) from exc
        return feed

    def infer(
        self, inputs: Mapping[str, np.ndarray], *, check_finite: bool = True
    ) -> dict[str, np.ndarray]:
        """Run synchronous multi-input inference via OpenVINO CPU runtime."""
        with self._lock:
            if self._permanently_closed:
                raise ov_error("CV_MODEL_002", "OpenVinoMultiTensorRunner is closed")
            if self._compiled is None or self._request is None:
                self.load()
            assert self._request is not None

            feed = self._validate_inputs(inputs, check_finite=check_finite)
            try:
                raw_out = self._request.infer(feed)
                if hasattr(self._request, "get_output_tensor"):
                    outputs: dict[str, np.ndarray] = {}
                    for idx, name in enumerate(self._output_names):
                        tensor = self._request.get_output_tensor(idx)
                        outputs[name] = np.asarray(tensor.data).copy()
                    return outputs
                if isinstance(raw_out, Mapping):
                    by_canonical: dict[str, np.ndarray] = {}
                    for k, v in raw_out.items():
                        key_raw = str(k.get_any_name()) if hasattr(k, "get_any_name") else str(k)
                        canonical = self._output_alias_to_canonical.get(key_raw, key_raw)
                        by_canonical[canonical] = np.asarray(v).copy()
                    return {name: by_canonical[name] for name in self._output_names}
                raise RuntimeError("OpenVINO infer_request returned unsupported output structure")
            except AppError:
                raise
            except Exception as exc:
                raise ov_error("CV_MODEL_002", f"OpenVINO infer failed: {exc}") from exc

    def unload(self) -> None:
        """Release OpenVINO infer request and compiled model (can be re-loaded with load())."""
        with self._lock:
            self._request = None
            self._compiled = None
            self._input_names = ()
            self._output_names = ()
            self._input_dtypes = {}
            self._input_ov_keys = {}
            self._input_alias_to_canonical = {}
            self._output_alias_to_canonical = {}
            self._meta = None

    def close(self) -> None:
        """Permanently close the runner conforming to MultiTensorRunner.close()."""
        with self._lock:
            self._permanently_closed = True
            self.unload()


__all__ = ["OpenVinoMultiTensorRunner", "PerformanceHint"]
