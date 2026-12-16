"""Apache-2.0 SigLIP 2 ViT-B/16 embedding encoder (768-dim, BF16, calibrated)."""

from __future__ import annotations

import gc
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from cv_edge_sdk.inference.runner import build_sidecar_meta, sha256_file, write_sidecar_meta
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.errors import ov_error
from ov_analytics.runtime import VramBudgetGovernor
from ov_analytics.runtime.precision_gate import l2_normalize_rows

DEFAULT_SIGLIP2_MODEL = "google/siglip2-base-patch16-224"


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def _resolve_hub_revision(model_id: str, model: Any) -> str | None:
    """Commit hash of the loaded weights, from the model config or the hub cache layout."""
    commit = getattr(getattr(model, "config", None), "_commit_hash", None)
    if isinstance(commit, str) and commit:
        return commit
    with suppress(Exception):
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_id, "config.json")
        if isinstance(cached, str) and Path(cached).parent.parent.name == "snapshots":
            return Path(cached).parent.name
    return None


class Siglip2Encoder:
    """768-dim vision-language encoder wrapping google/siglip2-base-patch16-224 (Apache-2.0)."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_SIGLIP2_MODEL,
        device: str = "cuda:0",
        batch_size: int = 32,
        estimated_vram_mb: int = 1500,
        governor: VramBudgetGovernor | None = None,
        enable_prompt_ensembling: bool = False,
        text_cache_size: int = 256,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if isinstance(text_cache_size, bool) or text_cache_size < 0:
            raise ValueError(f"text_cache_size must be >= 0, got {text_cache_size!r}")
        self.model_id = model_id
        self.device = device
        self.batch_size = batch_size
        self.estimated_vram_mb = estimated_vram_mb
        self.enable_prompt_ensembling = bool(enable_prompt_ensembling)
        self._text_cache_size = int(text_cache_size)
        self._dim = 768
        self._revision: str | None = None
        self._logit_scale = 10.0
        self._logit_bias = -2.0
        self._governor = governor
        self._lock = threading.RLock()
        self._processor: Any = None
        self._model: Any = None
        self._text_cache: OrderedDict[tuple[bool, str], np.ndarray] = OrderedDict()
        self._last_peak_vram_mb: float | None = None

        if self._governor is not None:
            self._governor.register_shed_handler(
                "hot",
                self.unload,
                key=f"Siglip2Encoder:{id(self)}",
            )

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def revision(self) -> str | None:
        """Hub commit hash of the loaded weights; None before the first load or if unknown."""
        return self._revision

    @property
    def logit_scale(self) -> float:
        return self._logit_scale

    @property
    def logit_bias(self) -> float:
        return self._logit_bias

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None and self._processor is not None

    @property
    def last_peak_vram_mb(self) -> float | None:
        return self._last_peak_vram_mb

    def load(self) -> None:
        """Lazily load SigLIP 2 weights and extract learned logit_scale / logit_bias."""
        with self._lock:
            if self.is_loaded:
                return
            try:
                import torch
                from transformers import AutoModel, AutoProcessor

                target_device = (
                    self.device
                    if (self.device.startswith("cuda") and torch.cuda.is_available())
                    else "cpu"
                )
                self.device = target_device
                try:
                    processor = AutoProcessor.from_pretrained(self.model_id, local_files_only=True)
                    model = AutoModel.from_pretrained(self.model_id, local_files_only=True)
                except OSError:
                    processor = AutoProcessor.from_pretrained(self.model_id)
                    model = AutoModel.from_pretrained(self.model_id)
                model.to(target_device)
                model.eval()

                self._revision = _resolve_hub_revision(self.model_id, model)

                if hasattr(model, "logit_scale") and model.logit_scale is not None:
                    self._logit_scale = float(
                        model.logit_scale.exp().detach().float().reshape(()).item()
                    )
                if hasattr(model, "logit_bias") and model.logit_bias is not None:
                    self._logit_bias = float(model.logit_bias.detach().float().reshape(()).item())
                if hasattr(model, "config") and hasattr(model.config, "vision_config"):
                    hidden = getattr(model.config.vision_config, "hidden_size", None)
                    if isinstance(hidden, int) and hidden > 0:
                        self._dim = hidden

                self._processor = processor
                self._model = model
            except Exception as exc:
                if _is_cuda_oom(exc):
                    if self._governor is not None:
                        self._governor.record_oom_shedding(exc)
                    self.unload()
                    raise ov_error(
                        "CV_VRAM_002", f"CUDA OOM loading {self.model_id}: {exc}"
                    ) from exc
                raise ov_error(
                    "CV_REID_001",
                    f"Failed to load SigLIP 2 '{self.model_id}': {exc}",
                ) from exc

    def unload(self) -> None:
        """Release model weights and clear CUDA cache."""
        with self._lock:
            self._model = None
            self._processor = None
            self._text_cache.clear()
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _run_vision_pixel_batches(
        self,
        total_items: int,
        make_pixel_values: Callable[[int, int], Any],
    ) -> np.ndarray:
        lease_ctx = (
            self._governor.acquire_tier("hot", self.estimated_vram_mb)
            if self._governor is not None
            else nullcontext()
        )
        chunks: list[np.ndarray] = []
        try:
            with lease_ctx, self._lock:
                self.load()
                import torch

                use_cuda_bf16 = self.device.startswith("cuda") and torch.cuda.is_available()
                if use_cuda_bf16:
                    torch.cuda.reset_peak_memory_stats(self.device)

                with torch.inference_mode():
                    amp_ctx = (
                        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                        if use_cuda_bf16
                        else nullcontext()
                    )
                    for start in range(0, total_items, self.batch_size):
                        end = min(total_items, start + self.batch_size)
                        pixel_values = make_pixel_values(start, end)
                        with amp_ctx:
                            feats = self._model.get_image_features(pixel_values=pixel_values)
                        if not isinstance(feats, torch.Tensor):
                            feats = getattr(feats, "pooler_output", feats[0])
                        chunks.append(feats.detach().float().cpu().numpy())

                if use_cuda_bf16:
                    self._last_peak_vram_mb = float(
                        torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
                    )
        except AppError:
            raise
        except Exception as exc:
            if _is_cuda_oom(exc):
                if self._governor is not None:
                    self._governor.record_oom_shedding(exc)
                self.unload()
                raise ov_error("CV_VRAM_002", f"CUDA OOM in SigLIP 2 image encode: {exc}") from exc
            raise ov_error("CV_REID_001", f"SigLIP 2 image encode failed: {exc}") from exc

        return l2_normalize_rows(np.concatenate(chunks, axis=0))

    def encode_preprocessed_nchw(self, pixel_values: np.ndarray) -> np.ndarray:
        """Encode pre-resized NCHW float32 tensor (N, 3, H, W) into L2-normalized embeddings."""
        arr = np.asarray(pixel_values, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[1] != 3:
            raise ov_error("CV_MODEL_002", f"Expected NCHW (N, 3, H, W), got {arr.shape}")
        if arr.shape[0] == 0:
            return np.zeros((0, self._dim), dtype=np.float32)

        def _batch_tensor(start: int, end: int) -> Any:
            import torch

            batch = np.ascontiguousarray(arr[start:end], dtype=np.float32)
            return torch.from_numpy(batch).to(self.device)

        return self._run_vision_pixel_batches(int(arr.shape[0]), _batch_tensor)

    def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Encode BGR image crops into L2-normalized float32 embeddings (N, 768)."""
        if not crops_bgr:
            return np.zeros((0, self._dim), dtype=np.float32)

        for idx, crop in enumerate(crops_bgr):
            if crop.ndim != 3 or crop.shape[0] <= 0 or crop.shape[1] <= 0:
                raise ov_error(
                    "CV_GROUND_003",
                    f"Crop[{idx}] must be non-empty 3-channel BGR, got {crop.shape}",
                )

        def _batch_pil(start: int, end: int) -> Any:
            from PIL import Image

            pil_images = [
                Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                for crop in crops_bgr[start:end]
            ]
            inputs = self._processor(images=pil_images, return_tensors="pt")
            return inputs["pixel_values"].to(self.device)

        return self._run_vision_pixel_batches(len(crops_bgr), _batch_pil)

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        """Encode natural-language strings into L2-normalized float32 embeddings (M, 768)."""
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)

        cleaned: list[str] = []
        for idx, raw in enumerate(texts):
            s = raw.strip().lower()
            if not s:
                raise ov_error("CV_QUERY_001", f"texts[{idx}] must not be blank")
            cleaned.append(s)

        results: list[np.ndarray | None] = [None] * len(cleaned)
        miss_positions: list[int] = []
        miss_texts: list[str] = []
        with self._lock:
            for idx, txt in enumerate(cleaned):
                cache_key = (self.enable_prompt_ensembling, txt)
                hit = self._text_cache.get(cache_key) if self._text_cache_size > 0 else None
                if hit is not None:
                    self._text_cache.move_to_end(cache_key)
                    results[idx] = np.array(hit, copy=True)
                else:
                    miss_positions.append(idx)
                    miss_texts.append(txt)

            if not miss_texts:
                return np.stack([r for r in results if r is not None], axis=0)

        lease_ctx = (
            self._governor.acquire_tier("hot", self.estimated_vram_mb)
            if self._governor is not None
            else nullcontext()
        )
        chunks: list[np.ndarray] = []
        templates = (
            ("a photo of {}", "a surveillance camera view of {}")
            if self.enable_prompt_ensembling
            else ("{}",)
        )
        try:
            with lease_ctx, self._lock:
                self.load()
                import torch

                use_cuda_bf16 = self.device.startswith("cuda") and torch.cuda.is_available()
                if use_cuda_bf16:
                    torch.cuda.reset_peak_memory_stats(self.device)

                with torch.inference_mode():
                    amp_ctx = (
                        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                        if use_cuda_bf16
                        else nullcontext()
                    )
                    expanded = [tmpl.format(txt) for txt in miss_texts for tmpl in templates]
                    for start in range(0, len(expanded), self.batch_size):
                        batch_txt = expanded[start : start + self.batch_size]
                        inputs = self._processor(
                            text=batch_txt,
                            padding="max_length",
                            max_length=64,
                            truncation=True,
                            return_tensors="pt",
                        )
                        moved = {k: v.to(self.device) for k, v in inputs.items()}
                        with amp_ctx:
                            feats = self._model.get_text_features(**moved)
                        if not isinstance(feats, torch.Tensor):
                            feats = getattr(feats, "pooler_output", feats[0])
                        chunks.append(feats.detach().float().cpu().numpy())

                if use_cuda_bf16:
                    self._last_peak_vram_mb = float(
                        torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
                    )
                encoded = l2_normalize_rows(np.concatenate(chunks, axis=0))
                if len(templates) > 1:
                    encoded = encoded.reshape(len(miss_texts), len(templates), -1).mean(axis=1)
                    encoded = l2_normalize_rows(encoded)

                for miss_idx, pos in enumerate(miss_positions):
                    row = np.ascontiguousarray(encoded[miss_idx], dtype=np.float32)
                    results[pos] = row
                    if self._text_cache_size > 0:
                        cache_key = (self.enable_prompt_ensembling, miss_texts[miss_idx])
                        self._text_cache[cache_key] = np.array(row, copy=True)
                        self._text_cache.move_to_end(cache_key)
                        while len(self._text_cache) > self._text_cache_size:
                            self._text_cache.popitem(last=False)
        except AppError:
            raise
        except Exception as exc:
            if _is_cuda_oom(exc):
                if self._governor is not None:
                    self._governor.record_oom_shedding(exc)
                self.unload()
                raise ov_error("CV_VRAM_002", f"CUDA OOM in SigLIP 2 text encode: {exc}") from exc
            raise ov_error("CV_REID_001", f"SigLIP 2 text encode failed: {exc}") from exc

        return np.stack([r for r in results if r is not None], axis=0)


def export_siglip2_vision_onnx(
    onnx_path: Path | str,
    *,
    model_id: str = DEFAULT_SIGLIP2_MODEL,
    opset: int = 17,
    device: str = "cpu",
    imgsz_hw: tuple[int, int] = (224, 224),
) -> Path:
    """Export SigLIP 2 vision tower to single-file ONNX with sidecar SHA-256 metadata."""
    import onnx
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel

    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    try:
        model = AutoModel.from_pretrained(
            model_id,
            attn_implementation="eager",
            local_files_only=True,
        )
    except OSError:
        model = AutoModel.from_pretrained(model_id, attn_implementation="eager")

    model = model.to(target_device).float().eval()

    class _Siglip2VisionWrapper(nn.Module):  # type: ignore[misc]
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            out = self.inner.get_image_features(pixel_values=images)
            pooled = out if isinstance(out, torch.Tensor) else out.pooler_output
            if pooled is None:
                raise RuntimeError("SigLIP 2 get_image_features returned pooler_output=None")
            return F.normalize(pooled.float(), p=2, dim=-1)

    wrapper = _Siglip2VisionWrapper(model).eval()
    dummy = torch.randn(1, 3, imgsz_hw[0], imgsz_hw[1], device=target_device, dtype=torch.float32)

    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(out_path),
            input_names=["images"],
            output_names=["embeddings"],
            dynamic_axes={"images": {0: "batch"}, "embeddings": {0: "batch"}},
            opset_version=int(opset),
            do_constant_folding=True,
            dynamo=False,
        )

    # Inline any external weight shards produced by torch.onnx.export (< 2 GiB protobuf limit).
    loaded_model = onnx.load_model(str(out_path), load_external_data=True)
    onnx.save_model(loaded_model, str(out_path), save_as_external_data=False)
    for ext_file in out_path.parent.glob(f"{out_path.name}.data*"):
        ext_file.unlink(missing_ok=True)
    extra_data = out_path.with_suffix(out_path.suffix + ".data")
    if extra_data.is_file():
        extra_data.unlink()

    vision_params = (
        sum(p.numel() for p in model.vision_model.parameters())
        if hasattr(model, "vision_model")
        else sum(p.numel() for p in model.parameters())
    )
    meta = build_sidecar_meta(
        precision="fp32",
        onnx_sha256=sha256_file(out_path),
        param_count=int(vision_params),
        imgsz_hw=imgsz_hw,
        input_name="images",
        output_names=("embeddings",),
        input_shapes={
            "min": (1, 3, imgsz_hw[0], imgsz_hw[1]),
            "opt": (8, 3, imgsz_hw[0], imgsz_hw[1]),
            "max": (32, 3, imgsz_hw[0], imgsz_hw[1]),
        },
    )
    if hasattr(model, "logit_scale") and model.logit_scale is not None:
        scale_val = float(model.logit_scale.exp().detach().float().reshape(()).item())
        if math.isfinite(scale_val) and scale_val > 0.0:
            meta["logit_scale"] = scale_val
    if hasattr(model, "logit_bias") and model.logit_bias is not None:
        bias_val = float(model.logit_bias.detach().float().reshape(()).item())
        if math.isfinite(bias_val):
            meta["logit_bias"] = bias_val
    write_sidecar_meta(out_path, meta)
    return out_path
