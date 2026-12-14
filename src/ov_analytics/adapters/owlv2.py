"""Apache-2.0 OWLv2-Base-Patch16-Ensemble adapter with BF16 autocast and VRAM shedding."""

from __future__ import annotations

import gc
import inspect
import math
from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any

import cv2
import numpy as np
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.errors import ov_error
from ov_analytics.runtime.vram_governor import VramBudgetGovernor
from ov_analytics.schemas import OpenVocabDetection

DEFAULT_OWLV2_MODEL = "google/owlv2-base-patch16-ensemble"


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def _greedy_nms_indices(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> list[int]:
    """Return surviving indices under greedy IoU NMS for descending-score boxes."""
    n = int(boxes.shape[0])
    if n == 0:
        return []
    if iou_threshold >= 1.0:
        return list(range(n))

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores, kind="stable")

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou < iou_threshold]
    return keep


def _validate_nms_params(
    iou_nms: float,
    class_agnostic_nms_iou: float,
    min_box_area_px: float,
    max_box_area_ratio: float,
    max_detections: int,
) -> None:
    if (
        isinstance(iou_nms, bool)
        or not isinstance(iou_nms, (int, float))
        or not math.isfinite(iou_nms)
        or not (0.0 < iou_nms <= 1.0)
    ):
        raise ValueError(f"iou_nms must be finite in (0.0, 1.0], got {iou_nms!r}")
    if (
        isinstance(class_agnostic_nms_iou, bool)
        or not isinstance(class_agnostic_nms_iou, (int, float))
        or not math.isfinite(class_agnostic_nms_iou)
        or not (0.0 < class_agnostic_nms_iou <= 1.0)
    ):
        raise ValueError(
            f"class_agnostic_nms_iou must be finite in (0.0, 1.0], got {class_agnostic_nms_iou!r}"
        )
    if (
        isinstance(min_box_area_px, bool)
        or not isinstance(min_box_area_px, (int, float))
        or not math.isfinite(min_box_area_px)
        or min_box_area_px < 0.0
    ):
        raise ValueError(f"min_box_area_px must be finite and >= 0, got {min_box_area_px!r}")
    if (
        isinstance(max_box_area_ratio, bool)
        or not isinstance(max_box_area_ratio, (int, float))
        or not math.isfinite(max_box_area_ratio)
        or not (0.0 < max_box_area_ratio <= 1.0)
    ):
        raise ValueError(
            f"max_box_area_ratio must be finite in (0.0, 1.0], got {max_box_area_ratio!r}"
        )
    if (
        isinstance(max_detections, bool)
        or not isinstance(max_detections, int)
        or max_detections < 1
    ):
        raise ValueError(f"max_detections must be strict int >= 1, got {max_detections!r}")


def filter_and_nms_detections(
    detections: Sequence[OpenVocabDetection],
    frame_wh: tuple[int, int],
    *,
    iou_nms: float = 0.50,
    class_agnostic_nms_iou: float = 0.65,
    min_box_area_px: float = 64.0,
    max_box_area_ratio: float = 0.92,
    max_detections: int = 40,
) -> list[OpenVocabDetection]:
    """Filter degenerate boxes and apply per-class + class-agnostic greedy NMS."""
    _validate_nms_params(
        iou_nms,
        class_agnostic_nms_iou,
        min_box_area_px,
        max_box_area_ratio,
        max_detections,
    )
    w, h = frame_wh
    if w <= 0 or h <= 0:
        return []

    frame_area = float(w) * float(h)
    max_area = float(max_box_area_ratio) * frame_area

    filtered: list[OpenVocabDetection] = []
    for det in detections:
        x1, y1, x2, y2 = det.xyxy
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area < min_box_area_px or area > max_area:
            continue
        filtered.append(det)

    if not filtered:
        return []

    filtered.sort(key=lambda d: -d.conf)

    # 1. Per-class NMS suppresses dense overlapping proposals of the same label.
    by_label: dict[str, list[int]] = {}
    for idx, det in enumerate(filtered):
        by_label.setdefault(det.label, []).append(idx)

    per_class_keep: list[int] = []
    for label_indices in by_label.values():
        boxes = np.asarray([filtered[i].xyxy for i in label_indices], dtype=np.float64)
        scores = np.asarray([filtered[i].conf for i in label_indices], dtype=np.float64)
        kept_local = _greedy_nms_indices(boxes, scores, iou_nms)
        per_class_keep.extend(label_indices[k] for k in kept_local)

    per_class_keep.sort(key=lambda idx: -filtered[idx].conf)
    stage1 = [filtered[idx] for idx in per_class_keep]

    # 2. Class-agnostic NMS deduplicates multi-label synonyms on the same object
    #    while preserving small nested parts (e.g., helmet inside person has low IoU).
    if class_agnostic_nms_iou < 1.0 and len(stage1) > 1:
        boxes_all = np.asarray([d.xyxy for d in stage1], dtype=np.float64)
        scores_all = np.asarray([d.conf for d in stage1], dtype=np.float64)
        kept_global = _greedy_nms_indices(boxes_all, scores_all, class_agnostic_nms_iou)
        stage2 = [stage1[k] for k in kept_global]
    else:
        stage2 = stage1

    return stage2[:max_detections]


class Owlv2Adapter:
    """Open-vocab detector wrapping google/owlv2-base-patch16-ensemble (Apache-2.0)."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_OWLV2_MODEL,
        device: str = "cuda:0",
        max_prompts_per_call: int = 15,
        estimated_vram_mb: int = 800,
        governor: VramBudgetGovernor | None = None,
        iou_nms: float = 0.50,
        class_agnostic_nms_iou: float = 0.65,
        min_box_area_px: float = 64.0,
        max_box_area_ratio: float = 0.92,
        max_detections: int = 40,
    ) -> None:
        if (
            isinstance(max_prompts_per_call, bool)
            or not isinstance(max_prompts_per_call, int)
            or max_prompts_per_call < 1
        ):
            raise ValueError(
                f"max_prompts_per_call must be strict int >= 1, got {max_prompts_per_call!r}"
            )
        _validate_nms_params(
            iou_nms,
            class_agnostic_nms_iou,
            min_box_area_px,
            max_box_area_ratio,
            max_detections,
        )
        self.model_id = model_id
        self.device = device
        self.max_prompts_per_call = max_prompts_per_call
        self.estimated_vram_mb = estimated_vram_mb
        self.iou_nms = iou_nms
        self.class_agnostic_nms_iou = class_agnostic_nms_iou
        self.min_box_area_px = min_box_area_px
        self.max_box_area_ratio = max_box_area_ratio
        self.max_detections = max_detections
        self._governor = governor
        self._processor: Any = None
        self._model: Any = None
        self._last_peak_vram_mb: float | None = None

        if self._governor is not None:
            self._governor.register_shed_handler(
                "hot",
                self.unload,
                key=f"Owlv2Adapter:{id(self)}",
            )

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    @property
    def last_peak_vram_mb(self) -> float | None:
        return self._last_peak_vram_mb

    def load(self) -> None:
        """Lazily load OWLv2 weights onto target device."""
        if self.is_loaded:
            return
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            target_device = (
                self.device
                if (self.device.startswith("cuda") and torch.cuda.is_available())
                else "cpu"
            )
            self.device = target_device
            try:
                processor = AutoProcessor.from_pretrained(self.model_id, local_files_only=True)
                model = AutoModelForZeroShotObjectDetection.from_pretrained(
                    self.model_id,
                    local_files_only=True,
                )
            except OSError:
                processor = AutoProcessor.from_pretrained(self.model_id)
                model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id)
            model.to(target_device)
            model.eval()
            self._processor = processor
            self._model = model
        except Exception as exc:
            if _is_cuda_oom(exc):
                if self._governor is not None:
                    self._governor.record_oom_shedding(exc)
                self.unload()
                raise ov_error("CV_VRAM_002", f"CUDA OOM loading {self.model_id}: {exc}") from exc
            raise ov_error(
                "CV_GROUND_001",
                f"Failed to load OWLv2 '{self.model_id}': {exc}",
            ) from exc

    def unload(self) -> None:
        """Release model weights and clear CUDA cache."""
        self._model = None
        self._processor = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _validate_inputs(
        self,
        prompts: Sequence[str],
        score_threshold: float,
    ) -> list[str]:
        if (
            isinstance(score_threshold, bool)
            or not isinstance(score_threshold, (int, float))
            or not math.isfinite(score_threshold)
            or score_threshold < 0.0
            or score_threshold > 1.0
        ):
            raise ov_error(
                "CV_GROUND_003",
                f"score_threshold must be finite in [0.0, 1.0], got {score_threshold!r}",
            )
        cleaned = [p.strip() for p in prompts if isinstance(p, str) and p.strip()]
        if not cleaned:
            raise ov_error("CV_GROUND_003", "Prompts sequence must contain at least one label")
        return cleaned

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        """Run open-vocabulary detection across chunked prompt batches."""
        valid_prompts = self._validate_inputs(prompts, score_threshold)
        if frame_bgr.ndim != 3 or frame_bgr.shape[0] <= 0 or frame_bgr.shape[1] <= 0:
            raise ov_error("CV_GROUND_003", f"Invalid frame shape: {frame_bgr.shape}")

        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        detections: list[OpenVocabDetection] = []

        lease_ctx = (
            self._governor.acquire_tier("hot", self.estimated_vram_mb)
            if self._governor is not None
            else nullcontext()
        )
        try:
            with lease_ctx:
                self.load()
                import torch
                from PIL import Image

                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                use_cuda_bf16 = self.device.startswith("cuda") and torch.cuda.is_available()
                if use_cuda_bf16:
                    torch.cuda.reset_peak_memory_stats(self.device)

                post_fn = getattr(self._processor, "post_process_grounded_object_detection", None)
                if post_fn is None:
                    post_fn = self._processor.post_process_object_detection
                sig_params = inspect.signature(post_fn).parameters

                with torch.inference_mode():
                    amp_ctx = (
                        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                        if use_cuda_bf16
                        else nullcontext()
                    )
                    target_sizes = torch.tensor([[h, w]], device=self.device)
                    for chunk_start in range(0, len(valid_prompts), self.max_prompts_per_call):
                        chunk = valid_prompts[chunk_start : chunk_start + self.max_prompts_per_call]
                        inputs = self._processor(
                            text=[chunk],
                            images=pil_img,
                            return_tensors="pt",
                        )
                        moved = {k: v.to(self.device) for k, v in inputs.items()}
                        with amp_ctx:
                            outputs = self._model(**moved)

                        post_kwargs: dict[str, Any] = {
                            "threshold": float(score_threshold),
                            "target_sizes": target_sizes,
                        }
                        if "text_labels" in sig_params:
                            post_kwargs["text_labels"] = [chunk]

                        results = post_fn(outputs=outputs, **post_kwargs)
                        if not results:
                            continue
                        res0 = results[0]
                        boxes = res0["boxes"].detach().float().cpu().numpy()
                        scores = res0["scores"].detach().float().cpu().numpy()
                        raw_labels = res0.get("text_labels", res0.get("labels", []))

                        for box, score_val, raw_lbl in zip(boxes, scores, raw_labels, strict=False):
                            score = float(score_val)
                            if score < score_threshold:
                                continue
                            if isinstance(raw_lbl, int) or hasattr(raw_lbl, "item"):
                                local_idx = int(
                                    raw_lbl.item() if hasattr(raw_lbl, "item") else raw_lbl
                                )
                                if not (0 <= local_idx < len(chunk)):
                                    continue
                                canonical_label = chunk[local_idx]
                            else:
                                label_str = str(raw_lbl).strip()
                                if label_str not in chunk:
                                    continue
                                local_idx = chunk.index(label_str)
                                canonical_label = label_str

                            x1 = max(0.0, min(float(w), float(box[0])))
                            y1 = max(0.0, min(float(h), float(box[1])))
                            x2 = max(0.0, min(float(w), float(box[2])))
                            y2 = max(0.0, min(float(h), float(box[3])))
                            if x2 <= x1 or y2 <= y1:
                                continue
                            detections.append(
                                OpenVocabDetection(
                                    xyxy=(x1, y1, x2, y2),
                                    conf=min(1.0, max(0.0, score)),
                                    label=canonical_label,
                                    prompt_index=chunk_start + local_idx,
                                )
                            )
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
                raise ov_error("CV_VRAM_002", f"CUDA OOM in OWLv2: {exc}") from exc
            raise ov_error("CV_GROUND_002", f"OWLv2 inference failed: {exc}") from exc

        return filter_and_nms_detections(
            detections,
            (w, h),
            iou_nms=self.iou_nms,
            class_agnostic_nms_iou=self.class_agnostic_nms_iou,
            min_box_area_px=self.min_box_area_px,
            max_box_area_ratio=self.max_box_area_ratio,
            max_detections=self.max_detections,
        )
