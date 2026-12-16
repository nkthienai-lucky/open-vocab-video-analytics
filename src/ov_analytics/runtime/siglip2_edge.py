"""Zero-Torch SigLIP 2 ONNX/TRT edge vision encoder backed by cv_edge_sdk.inference.runner."""

from __future__ import annotations

import gc
import math
import threading
from collections.abc import Sequence
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from cv_edge_sdk.inference.multi_tensor import verify_sidecar_sha256
from cv_edge_sdk.inference.runner import TensorRunner, create_tensor_runner, read_sidecar_meta
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.runtime.vram_governor import VramBudgetGovernor

from ov_analytics.adapters.protocols import BaseEmbeddingEncoder
from ov_analytics.errors import OV_ERROR_REGISTRY, ov_error
from ov_analytics.runtime.precision_gate import l2_normalize_rows

EdgeBackendName = Literal["onnx_cpu", "onnx_cuda", "trt_fp16", "trt_int8", "openvino_cpu"]


def preprocess_siglip2_crops(
    crops_bgr: Sequence[np.ndarray],
    *,
    size_hw: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Pure OpenCV/NumPy preprocessing matching SigLIP 2 [-1, 1] NCHW contract."""
    if not crops_bgr:
        return np.zeros((0, 3, size_hw[0], size_hw[1]), dtype=np.float32)

    target_h, target_w = size_hw
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"size_hw must be positive, got {size_hw!r}")

    buf = np.empty((len(crops_bgr), target_h, target_w, 3), dtype=np.uint8)
    for idx, crop in enumerate(crops_bgr):
        if (
            not isinstance(crop, np.ndarray)
            or crop.ndim != 3
            or crop.shape[0] <= 0
            or crop.shape[1] <= 0
            or crop.shape[2] != 3
        ):
            raise ov_error(
                "CV_GROUND_003",
                f"Crop[{idx}] must be non-empty 3-channel BGR, got {getattr(crop, 'shape', None)}",
            )
        if crop.dtype != np.uint8:
            raise ov_error(
                "CV_GROUND_003",
                f"Crop[{idx}] must have uint8 dtype, got {crop.dtype}",
            )
        src_h, src_w = int(crop.shape[0]), int(crop.shape[1])
        # INTER_AREA matches PIL anti-aliased downsampling; INTER_LINEAR for upsampling.
        interp = cv2.INTER_AREA if (src_h > target_h or src_w > target_w) else cv2.INTER_LINEAR
        if src_h == target_h and src_w == target_w:
            buf[idx] = crop
        else:
            cv2.resize(crop, (target_w, target_h), dst=buf[idx], interpolation=interp)

    # Single vectorized BGR->RGB swap, [-1, 1] normalization, and NHWC->NCHW transpose.
    norm = buf[..., ::-1].astype(np.float32)
    norm *= np.float32(1.0 / 127.5)
    norm -= np.float32(1.0)
    return np.ascontiguousarray(norm.transpose(0, 3, 1, 2), dtype=np.float32)


class Siglip2EdgeVisionEncoder:
    """ONNX CUDA / TensorRT 10.16 edge runner conforming to BaseEmbeddingEncoder."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        backend: EdgeBackendName = "trt_fp16",
        device: str = "cuda:0",
        require_cuda: bool = False,
        verify_sha256: bool = True,
        strict_meta: bool = False,
        dim: int = 768,
        batch_size: int = 32,
        imgsz_hw: tuple[int, int] = (224, 224),
        estimated_vram_mb: int = 1200,
        logit_scale: float = 10.0,
        logit_bias: float = -2.0,
        text_encoder: BaseEmbeddingEncoder | None = None,
        governor: VramBudgetGovernor | None = None,
        graph_l2_normalized: bool | None = None,
    ) -> None:
        if isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
        if isinstance(dim, bool) or dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim!r}")
        if isinstance(estimated_vram_mb, bool) or estimated_vram_mb < 0:
            raise ValueError(f"estimated_vram_mb must be >= 0, got {estimated_vram_mb!r}")
        if (
            not isinstance(imgsz_hw, tuple)
            or len(imgsz_hw) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in imgsz_hw)
        ):
            raise ValueError(f"imgsz_hw must be 2-tuple of strict ints > 0, got {imgsz_hw!r}")
        if (
            isinstance(logit_scale, bool)
            or not isinstance(logit_scale, (int, float))
            or not math.isfinite(float(logit_scale))
            or float(logit_scale) <= 0.0
        ):
            raise ValueError(f"logit_scale must be finite > 0, got {logit_scale!r}")
        if (
            isinstance(logit_bias, bool)
            or not isinstance(logit_bias, (int, float))
            or not math.isfinite(float(logit_bias))
        ):
            raise ValueError(f"logit_bias must be finite numeric, got {logit_bias!r}")

        self.model_path = Path(model_path)
        self.backend = backend
        self.device = device
        self.require_cuda = bool(require_cuda)
        self.verify_sha256 = bool(verify_sha256)
        self.strict_meta = bool(strict_meta)
        self._dim = int(dim)
        self.batch_size = int(batch_size)
        self.imgsz_hw = imgsz_hw
        self.estimated_vram_mb = int(estimated_vram_mb)
        self._logit_scale = float(logit_scale)
        self._logit_bias = float(logit_bias)
        if graph_l2_normalized is not None and not isinstance(graph_l2_normalized, bool):
            raise TypeError(
                "graph_l2_normalized must be bool or None, got "
                f"{type(graph_l2_normalized).__name__}"
            )
        self._text_encoder = text_encoder
        self._governor = governor
        self._graph_l2_normalized_cfg = graph_l2_normalized
        self._graph_l2_normalized = (
            bool(graph_l2_normalized) if graph_l2_normalized is not None else False
        )
        self._lock = threading.RLock()
        self._runner: TensorRunner | None = None

        if self._governor is not None:
            self._governor.register_shed_handler(
                "hot",
                self.unload,
                key=f"Siglip2EdgeVisionEncoder:{id(self)}",
            )

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_id(self) -> str | None:
        """Model id of the paired text encoder, which defines this encoder's embedding space."""
        value = getattr(self._text_encoder, "model_id", None)
        return value if isinstance(value, str) else None

    @property
    def revision(self) -> str | None:
        value = getattr(self._text_encoder, "revision", None)
        return value if isinstance(value, str) else None

    @property
    def logit_scale(self) -> float:
        if (
            self._text_encoder is not None
            and getattr(self._text_encoder, "is_loaded", True)
            and hasattr(self._text_encoder, "logit_scale")
        ):
            return float(self._text_encoder.logit_scale)
        return self._logit_scale

    @property
    def logit_bias(self) -> float:
        if (
            self._text_encoder is not None
            and getattr(self._text_encoder, "is_loaded", True)
            and hasattr(self._text_encoder, "logit_bias")
        ):
            return float(self._text_encoder.logit_bias)
        return self._logit_bias

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._runner is not None

    def _verify_sidecar_if_requested(self) -> None:
        if self.backend in ("onnx_cpu", "onnx_cuda") or (
            self.backend == "openvino_cpu" and self.model_path.suffix.lower() == ".onnx"
        ):
            sha_key = "onnx_sha256"
        elif self.backend == "openvino_cpu" and self.model_path.suffix.lower() == ".xml":
            sha_key = "xml_sha256"
        else:
            sha_key = "engine_sha256"
        verify_sidecar_sha256(
            self.model_path,
            sha_key=sha_key,
            verify_sha256=self.verify_sha256,
            strict_meta=self.strict_meta,
            registry=OV_ERROR_REGISTRY,
        )

    def _load_calibration_from_sidecar(self) -> None:
        try:
            meta = read_sidecar_meta(self.model_path)
        except (ValueError, OSError):
            return
        scale = meta.get("logit_scale")
        bias = meta.get("logit_bias")
        if (
            not isinstance(scale, bool)
            and isinstance(scale, (int, float))
            and math.isfinite(float(scale))
            and float(scale) > 0.0
        ):
            self._logit_scale = float(scale)
        if (
            not isinstance(bias, bool)
            and isinstance(bias, (int, float))
            and math.isfinite(float(bias))
        ):
            self._logit_bias = float(bias)
        if self._graph_l2_normalized_cfg is None and isinstance(meta.get("l2_normalized"), bool):
            self._graph_l2_normalized = bool(meta["l2_normalized"])

    def load(self) -> None:
        with self._lock:
            if self._runner is not None:
                return
            self._verify_sidecar_if_requested()
            self._load_calibration_from_sidecar()
            self._runner = create_tensor_runner(
                self.model_path,
                self.backend,
                device=self.device,
                require_cuda=self.require_cuda,
                verify_sha256=self.verify_sha256,
                strict_meta=self.strict_meta,
                registry=OV_ERROR_REGISTRY,
            )

    def unload(self) -> None:
        with self._lock:
            runner = self._runner
            self._runner = None
        if runner is not None:
            if hasattr(runner, "close"):
                with suppress(Exception):
                    runner.close()
            for attr in ("_context", "_engine", "_runtime", "_session"):
                if hasattr(runner, attr):
                    with suppress(Exception):
                        setattr(runner, attr, None)
            del runner
        gc.collect()

    def encode_preprocessed_nchw(self, pixel_values: np.ndarray) -> np.ndarray:
        """Run edge runner over preprocessed float32 NCHW tensor and L2-normalize outputs."""
        arr = np.asarray(pixel_values, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[1:] != (3, self.imgsz_hw[0], self.imgsz_hw[1]):
            raise ov_error(
                "CV_MODEL_002",
                f"Expected NCHW (N, 3, {self.imgsz_hw[0]}, {self.imgsz_hw[1]}), got {arr.shape}",
            )
        if arr.shape[0] == 0:
            return np.zeros((0, self._dim), dtype=np.float32)

        lease_ctx = (
            self._governor.acquire_tier("hot", self.estimated_vram_mb)
            if self._governor is not None
            else nullcontext()
        )
        chunks: list[np.ndarray] = []
        graph_l2_norm = False
        try:
            with lease_ctx, self._lock:
                self.load()
                graph_l2_norm = self._graph_l2_normalized
                assert self._runner is not None
                for start in range(0, int(arr.shape[0]), self.batch_size):
                    batch = np.ascontiguousarray(
                        arr[start : start + self.batch_size], dtype=np.float32
                    )
                    out = np.asarray(self._runner.infer(batch), dtype=np.float32)
                    exp = (int(batch.shape[0]), self._dim)
                    if out.ndim != 2 or out.shape != exp:
                        raise ov_error("CV_MODEL_002", f"Runner output {out.shape} != {exp}")
                    chunks.append(out)
        except AppError as exc:
            if exc.code_str == "CV_MODEL_003":
                if self._governor is not None:
                    self._governor.record_oom_shedding(exc)
                self.unload()
            raise
        except Exception as exc:
            raise ov_error(
                "CV_MODEL_002",
                f"Siglip2EdgeVisionEncoder inference failed ({self.backend}): {exc}",
            ) from exc

        merged = np.concatenate(chunks, axis=0)
        return merged if graph_l2_norm else l2_normalize_rows(merged)

    def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        if not crops_bgr:
            return np.zeros((0, self._dim), dtype=np.float32)
        pixel_values = preprocess_siglip2_crops(crops_bgr, size_hw=self.imgsz_hw)
        return self.encode_preprocessed_nchw(pixel_values)

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        if self._text_encoder is not None:
            return self._text_encoder.encode_text(texts)
        raise ov_error(
            "CV_MODEL_001",
            "Siglip2EdgeVisionEncoder is vision-only without a text_encoder delegate",
        )
