"""Lightweight Apache-2.0 Open-Vocab Edge Detector adapter (CPU & GPU edge)."""

from __future__ import annotations

import gc
import inspect
import math
import threading
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.adapters.owlv2 import (
    _is_cuda_oom,
    _validate_nms_params,
    _validate_owlv2_bgr_frame,
    filter_and_nms_detections,
)
from ov_analytics.errors import ov_error
from ov_analytics.runtime import VramBudgetGovernor
from ov_analytics.schemas import OpenVocabDetection

DEFAULT_EDGE_GROUNDER_MODEL = "google/owlvit-base-patch32"


class EdgeOpenVocabAdapter:
    """Fast Apache-2.0 zero-shot object detector supporting CPU edge & GPU inference."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_EDGE_GROUNDER_MODEL,
        device: str = "cpu",
        estimated_vram_mb: int | None = None,
        governor: VramBudgetGovernor | None = None,
        iou_nms: float = 0.55,
        class_agnostic_nms_iou: float = 0.75,
        min_box_area_px: float = 64.0,
        max_box_area_ratio: float = 0.92,
        max_detections: int = 40,
    ) -> None:
        _validate_nms_params(
            iou_nms,
            class_agnostic_nms_iou,
            min_box_area_px,
            max_box_area_ratio,
            max_detections,
        )
        default_mb = 800 if str(device).startswith("cuda") else 0
        resolved_mb = default_mb if estimated_vram_mb is None else estimated_vram_mb
        if isinstance(resolved_mb, bool) or not isinstance(resolved_mb, int) or resolved_mb < 0:
            raise ValueError(f"estimated_vram_mb must be strict int >= 0, got {resolved_mb!r}")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-blank string")

        self.model_id = model_id.strip()
        self.device = str(device)
        self.estimated_vram_mb = int(resolved_mb)
        self._governor = governor
        self.iou_nms = float(iou_nms)
        self.class_agnostic_nms_iou = float(class_agnostic_nms_iou)
        self.min_box_area_px = float(min_box_area_px)
        self.max_box_area_ratio = float(max_box_area_ratio)
        self.max_detections = int(max_detections)

        self._lock = threading.RLock()
        self._processor: Any = None
        self._model: Any = None
        self._post_fn: Any = None
        self._post_has_text_labels = False
        self._model_dtype: Any = None

        if self._governor is not None and self.estimated_vram_mb > 0:
            self._governor.register_shed_handler(
                "hot",
                self.unload,
                key=f"EdgeOpenVocabAdapter:{id(self)}",
            )

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None and self._processor is not None

    def load(self) -> None:
        """Lazily load edge zero-shot model weights onto target device."""
        with self._lock:
            if self.is_loaded:
                return
            try:
                import torch
                from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

                has_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
                target_device = self.device if has_cuda else "cpu"
                self.device = target_device
                model_dtype = torch.bfloat16 if has_cuda else torch.float32
                self._model_dtype = model_dtype

                from_pretrained_params = inspect.signature(
                    AutoModelForZeroShotObjectDetection.from_pretrained
                ).parameters
                dtype_kw: dict[str, Any] = (
                    {"dtype": model_dtype}
                    if "dtype" in from_pretrained_params
                    else {"torch_dtype": model_dtype}
                )

                local_only = Path(self.model_id).exists()
                attempts = (True,) if local_only else (True, False)
                last_exc: Exception | None = None
                processor: Any = None
                model: Any = None
                for lfo in attempts:
                    try:
                        processor = AutoProcessor.from_pretrained(
                            self.model_id, local_files_only=lfo
                        )
                        model = AutoModelForZeroShotObjectDetection.from_pretrained(
                            self.model_id,
                            local_files_only=lfo,
                            **dtype_kw,
                        )
                        break
                    except Exception as exc:
                        last_exc = exc
                        processor = None
                        model = None
                if processor is None or model is None:
                    assert last_exc is not None
                    raise last_exc

                model = model.to(target_device)
                model.eval()
                post_fn = getattr(processor, "post_process_grounded_object_detection", None)
                if post_fn is None:
                    post_fn = getattr(processor, "post_process_object_detection", None)
                if post_fn is None:
                    raise RuntimeError("Edge grounder processor lacks post_process helper")

                self._processor = processor
                self._model = model
                self._post_fn = post_fn
                self._post_has_text_labels = "text_labels" in inspect.signature(post_fn).parameters
            except AppError:
                raise
            except Exception as exc:
                if _is_cuda_oom(exc):
                    if self._governor is not None:
                        self._governor.record_oom_shedding(exc)
                    self.unload()
                    raise ov_error(
                        "CV_VRAM_002", f"CUDA OOM loading edge grounder '{self.model_id}': {exc}"
                    ) from exc
                raise ov_error(
                    "CV_GROUND_001", f"Failed to load edge grounder '{self.model_id}': {exc}"
                ) from exc

    def unload(self) -> None:
        """Release model weights & clear cache idempotently."""
        with self._lock:
            self._model = None
            self._processor = None
            self._post_fn = None
            self._post_has_text_labels = False
            self._model_dtype = None
            gc.collect()
            if self.device.startswith("cuda"):
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        """Run open-vocab edge grounding on a single uint8 HxWx3 BGR frame."""
        _validate_owlv2_bgr_frame(frame_bgr, label="frame_bgr")
        if (
            isinstance(score_threshold, bool)
            or not isinstance(score_threshold, (int, float))
            or not math.isfinite(float(score_threshold))
            or float(score_threshold) < 0.0
            or float(score_threshold) > 1.0
        ):
            raise ov_error(
                "CV_GROUND_003",
                f"score_threshold must be finite in [0.0, 1.0], got {score_threshold!r}",
            )
        if isinstance(prompts, (str, bytes)) or not isinstance(prompts, Sequence):
            raise ov_error("CV_GROUND_003", "prompts must be a non-empty sequence of strings")
        cleaned = [p.strip() for p in prompts if isinstance(p, str) and p.strip()]
        if not cleaned or len(cleaned) != len(prompts):
            raise ov_error("CV_GROUND_003", "prompts must contain non-blank strings only")

        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        lease_ctx = (
            self._governor.acquire_tier("hot", self.estimated_vram_mb)
            if self._governor is not None and self.estimated_vram_mb > 0
            else nullcontext()
        )
        raw_dets: list[OpenVocabDetection] = []
        try:
            with lease_ctx, self._lock:
                self.load()
                import torch
                from PIL import Image

                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                inputs = self._processor(images=pil_img, text=[cleaned], return_tensors="pt")
                moved: dict[str, Any] = {}
                for k, v in dict(inputs).items():
                    if hasattr(v, "to"):
                        if torch.is_floating_point(v) and self._model_dtype is not None:
                            moved[k] = v.to(device=self.device, dtype=self._model_dtype)
                        else:
                            moved[k] = v.to(device=self.device)
                    else:
                        moved[k] = v

                with torch.inference_mode():
                    outputs = self._model(**moved)

                post_kwargs: dict[str, Any] = {
                    "outputs": outputs,
                    "threshold": float(score_threshold),
                    "target_sizes": torch.tensor([[h, w]], device=self.device),
                }
                if self._post_has_text_labels:
                    post_kwargs["text_labels"] = [cleaned]
                processed = self._post_fn(**post_kwargs)
                if processed:
                    res = processed[0]
                    boxes = res["boxes"].detach().float().cpu().numpy()
                    scores = res["scores"].detach().float().cpu().numpy()
                    raw_labels = res.get("text_labels", res.get("labels", []))
                    for idx in range(len(boxes)):
                        conf = float(scores[idx])
                        if conf < float(score_threshold):
                            continue
                        x1 = max(0.0, min(float(w), float(boxes[idx][0])))
                        y1 = max(0.0, min(float(h), float(boxes[idx][1])))
                        x2 = max(0.0, min(float(w), float(boxes[idx][2])))
                        y2 = max(0.0, min(float(h), float(boxes[idx][3])))
                        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                            continue
                        if idx >= len(raw_labels):
                            continue
                        lbl_raw = raw_labels[idx]
                        if isinstance(lbl_raw, str):
                            lbl_clean = lbl_raw.strip()
                            if lbl_clean not in cleaned:
                                continue
                            prompt_idx = cleaned.index(lbl_clean)
                            label_str = lbl_clean
                        else:
                            int_idx = int(lbl_raw)
                            if int_idx < 0 or int_idx >= len(cleaned):
                                continue
                            prompt_idx = int_idx
                            label_str = cleaned[prompt_idx]
                        raw_dets.append(
                            OpenVocabDetection(
                                xyxy=(x1, y1, x2, y2),
                                conf=min(1.0, max(0.0, conf)),
                                label=label_str,
                                prompt_index=prompt_idx,
                            )
                        )
        except AppError as exc:
            if exc.code_str == "CV_MODEL_003":
                if self._governor is not None:
                    self._governor.record_oom_shedding(exc)
                self.unload()
            raise
        except Exception as exc:
            if _is_cuda_oom(exc):
                if self._governor is not None:
                    self._governor.record_oom_shedding(exc)
                self.unload()
                raise ov_error("CV_VRAM_002", f"CUDA OOM in edge grounder: {exc}") from exc
            raise ov_error("CV_GROUND_002", f"Edge grounder inference failed: {exc}") from exc

        return filter_and_nms_detections(
            raw_dets,
            (w, h),
            iou_nms=self.iou_nms,
            class_agnostic_nms_iou=self.class_agnostic_nms_iou,
            min_box_area_px=self.min_box_area_px,
            max_box_area_ratio=self.max_box_area_ratio,
            max_detections=self.max_detections,
        )


__all__ = ["DEFAULT_EDGE_GROUNDER_MODEL", "EdgeOpenVocabAdapter"]
