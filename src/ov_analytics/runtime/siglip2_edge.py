"""Zero-Torch SigLIP 2 ONNX/TRT edge vision encoder backed by cv_edge_sdk.inference.runner."""

from __future__ import annotations

import gc
from collections.abc import Sequence
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from cv_edge_sdk.inference.runner import (
    TensorRunner,
    create_tensor_runner,
    read_sidecar_meta,
    sha256_file,
)
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.adapters.protocols import BaseEmbeddingEncoder
from ov_analytics.errors import OV_ERROR_REGISTRY, ov_error
from ov_analytics.runtime.vram_governor import VramBudgetGovernor

EdgeBackendName = Literal["onnx_cpu", "onnx_cuda", "trt_fp16", "trt_int8"]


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

    batch = np.empty((len(crops_bgr), 3, target_h, target_w), dtype=np.float32)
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
        src_h, src_w = int(crop.shape[0]), int(crop.shape[1])
        # INTER_AREA matches PIL anti-aliased downsampling; INTER_LINEAR for upsampling.
        interp = cv2.INTER_AREA if (src_h > target_h or src_w > target_w) else cv2.INTER_LINEAR
        resized = (
            crop
            if (src_h == target_h and src_w == target_w)
            else cv2.resize(crop, (target_w, target_h), interpolation=interp)
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normalized = rgb.astype(np.float32) / 127.5 - 1.0
        batch[idx] = np.transpose(normalized, (2, 0, 1))
    return np.ascontiguousarray(batch, dtype=np.float32)


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return np.asarray(arr / norms, dtype=np.float32)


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
    ) -> None:
        if isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
        if isinstance(dim, bool) or dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim!r}")
        if isinstance(estimated_vram_mb, bool) or estimated_vram_mb < 0:
            raise ValueError(f"estimated_vram_mb must be >= 0, got {estimated_vram_mb!r}")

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
        self._text_encoder = text_encoder
        self._governor = governor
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
    def logit_scale(self) -> float:
        return self._logit_scale

    @property
    def logit_bias(self) -> float:
        return self._logit_bias

    @property
    def is_loaded(self) -> bool:
        return self._runner is not None

    def _verify_sidecar_if_requested(self) -> None:
        if not self.model_path.is_file():
            raise ov_error("CV_MODEL_001", f"Edge model artifact not found: {self.model_path}")
        if not self.verify_sha256 and not self.strict_meta:
            return
        meta = read_sidecar_meta(self.model_path)
        if self.strict_meta and not meta:
            raise ov_error("CV_MODEL_001", f"Missing required sidecar meta for {self.model_path}")
        if self.verify_sha256:
            sha_key = (
                "onnx_sha256" if self.backend in ("onnx_cpu", "onnx_cuda") else "engine_sha256"
            )
            expected = meta.get(sha_key)
            if expected is None:
                if self.strict_meta:
                    raise ov_error(
                        "CV_MODEL_001",
                        f"Missing '{sha_key}' in metadata for {self.model_path}",
                    )
            else:
                actual = sha256_file(self.model_path)
                if str(expected).lower() != actual.lower():
                    raise ov_error(
                        "CV_MODEL_001",
                        f"SHA-256 mismatch for {self.model_path.name}: "
                        f"expected={expected}, actual={actual}",
                    )

    def load(self) -> None:
        if self._runner is not None:
            return
        self._verify_sidecar_if_requested()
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
        runner = self._runner
        self._runner = None
        if runner is not None and hasattr(runner, "close"):
            with suppress(Exception):
                runner.close()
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
        try:
            with lease_ctx:
                self.load()
                assert self._runner is not None
                for start in range(0, int(arr.shape[0]), self.batch_size):
                    batch = np.ascontiguousarray(
                        arr[start : start + self.batch_size], dtype=np.float32
                    )
                    out = np.asarray(self._runner.infer(batch), dtype=np.float32)
                    if out.ndim != 2 or out.shape[1] != self._dim:
                        raise ov_error(
                            "CV_MODEL_002",
                            f"Edge runner output shape {out.shape} != (N, {self._dim})",
                        )
                    chunks.append(out)
        except AppError:
            raise
        except Exception as exc:
            raise ov_error(
                "CV_MODEL_002",
                f"Siglip2EdgeVisionEncoder inference failed ({self.backend}): {exc}",
            ) from exc

        return _l2_normalize_rows(np.concatenate(chunks, axis=0))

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
