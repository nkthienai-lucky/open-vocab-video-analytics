"""Apache-2.0 OWLv2-Base-Patch16-Ensemble adapter with BF16 autocast and VRAM shedding."""

from __future__ import annotations

import gc
import hashlib
import inspect
import math
import re
import threading
import warnings
from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from cv_edge_sdk.inference.runner import (
    build_sidecar_meta,
    read_sidecar_meta,
    sha256_file,
    write_sidecar_meta,
)
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.observability.logging import get_logger

from ov_analytics.adapters import vocab_competition as vc
from ov_analytics.adapters.owlv2_fast import Owlv2GraphExecutor
from ov_analytics.errors import ov_error
from ov_analytics.runtime import BaseMultiTensorRunner, VramBudgetGovernor
from ov_analytics.schemas import OpenVocabDetection

DEFAULT_OWLV2_MODEL = "google/owlv2-base-patch16-ensemble"
_OWLV2_PROMPT_TEMPLATES: tuple[str, ...] = (
    "a photo of a {}",
    "a camera view of a {}",
)
_LEADING_ARTICLE = re.compile(r"^(?:a|an|the)\s+", re.IGNORECASE)
# A margin is a difference of two logits; the bound only keeps the value storable when every
# distractor is excluded and the competitor logit is the mask value.
_MAX_MARGIN = 1000.0
_OWLV2_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_OWLV2_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def _validate_owlv2_bgr_frame(frame: Any, label: str = "frame") -> np.ndarray:
    """Validate that `frame` is a non-empty HxWx3 uint8 BGR array."""
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[0] <= 0
        or frame.shape[1] <= 0
        or frame.shape[2] != 3
    ):
        raise ov_error(
            "CV_GROUND_003",
            f"Invalid {label} shape {getattr(frame, 'shape', None)}: expected HxWx3",
        )
    if frame.dtype != np.uint8:
        raise ov_error(
            "CV_GROUND_003",
            f"Invalid {label} dtype {frame.dtype!r}: expected uint8",
        )
    return frame


def _validate_owlv2_size_hw(size_hw: tuple[int, int]) -> tuple[int, int]:
    """Validate `(height, width)` target preprocess size."""
    if not isinstance(size_hw, tuple) or len(size_hw) != 2:
        raise ov_error("CV_GROUND_003", f"size_hw must be 2-tuple of ints, got {size_hw!r}")
    th, tw = size_hw
    if (
        isinstance(th, bool)
        or isinstance(tw, bool)
        or not isinstance(th, int)
        or not isinstance(tw, int)
        or th <= 0
        or tw <= 0
    ):
        raise ov_error("CV_GROUND_003", f"size_hw dims must be strict ints > 0, got {size_hw!r}")
    return (th, tw)


def _preprocess_owlv2_bgr_to_nchw(
    frame_bgr: np.ndarray,
    size_hw: tuple[int, int] = (960, 960),
) -> np.ndarray:
    """Pad square with constant gray 128, resize, BGR->RGB & normalize to NCHW float32."""
    valid_bgr = _validate_owlv2_bgr_frame(frame_bgr, label="frame_bgr")
    th, tw = _validate_owlv2_size_hw(size_hw)
    h, w = int(valid_bgr.shape[0]), int(valid_bgr.shape[1])
    side = max(h, w)
    if h != side or w != side:
        padded = np.full((side, side, 3), 128, dtype=np.uint8)
        padded[:h, :w] = valid_bgr
    else:
        padded = valid_bgr
    interp = cv2.INTER_AREA if side > max(th, tw) else cv2.INTER_LINEAR
    resized = (
        padded
        if (side == th and side == tw)
        else cv2.resize(padded, (tw, th), interpolation=interp)
    )
    rgb = resized[:, :, ::-1].astype(np.float32)
    rgb *= np.float32(1.0 / 255.0)
    rgb -= _OWLV2_MEAN
    rgb /= _OWLV2_STD
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...], dtype=np.float32)


def _preprocess_owlv2_bgr_to_cuda_tensor(
    frame_bgr: np.ndarray,
    size_hw: tuple[int, int] = (960, 960),
    *,
    device: str,
    torch_mod: Any,
    mean_t: Any | None = None,
    std_t: Any | None = None,
) -> Any:
    """Upload uint8 BGR frame to GPU and resize-before-pad + RGB/CLIP-norm via Torch ops."""
    valid_bgr = _validate_owlv2_bgr_frame(frame_bgr, label="frame_bgr")
    th, tw = _validate_owlv2_size_hw(size_hw)
    h, w = int(valid_bgr.shape[0]), int(valid_bgr.shape[1])

    raw_gpu = torch_mod.from_numpy(np.ascontiguousarray(valid_bgr)).to(device=device)
    rgb_nchw = raw_gpu.flip(-1).permute(2, 0, 1).unsqueeze(0).to(dtype=torch_mod.float32)

    scale = min(float(th) / float(h), float(tw) / float(w))
    new_h = max(1, min(th, int(round(h * scale))))
    new_w = max(1, min(tw, int(round(w * scale))))
    if new_h != h or new_w != w:
        rgb_nchw = torch_mod.nn.functional.interpolate(
            rgb_nchw,
            size=(new_h, new_w),
            mode="bilinear",
            align_corners=False,
            antialias=(h > new_h or w > new_w),
        )
    if new_h != th or new_w != tw:
        rgb_nchw = torch_mod.nn.functional.pad(
            rgb_nchw, (0, tw - new_w, 0, th - new_h), mode="constant", value=128.0
        )
    if mean_t is None:
        mean_t = torch_mod.tensor(
            _OWLV2_MEAN.reshape(1, 3, 1, 1), device=device, dtype=torch_mod.float32
        )
    if std_t is None:
        std_t = torch_mod.tensor(
            _OWLV2_STD.reshape(1, 3, 1, 1), device=device, dtype=torch_mod.float32
        )
    rgb_nchw.mul_(1.0 / 255.0).sub_(mean_t).div_(std_t)
    return rgb_nchw.contiguous()


@dataclass(slots=True)
class _Owlv2DetectionOutputsFallback:
    pred_boxes: Any
    logits: Any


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
    same_class_nested_iomin: float = 0.85,
    same_class_nested_area_ratio: float = 0.65,
    cross_class_area_ratio_max: float = 1.8,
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
    if (
        isinstance(same_class_nested_iomin, bool)
        or not isinstance(same_class_nested_iomin, (int, float))
        or not math.isfinite(same_class_nested_iomin)
        or not (0.0 < same_class_nested_iomin <= 1.0)
    ):
        raise ValueError(
            f"same_class_nested_iomin must be finite in (0, 1], got {same_class_nested_iomin!r}"
        )
    if (
        isinstance(same_class_nested_area_ratio, bool)
        or not isinstance(same_class_nested_area_ratio, (int, float))
        or not math.isfinite(same_class_nested_area_ratio)
        or not (0.0 <= same_class_nested_area_ratio <= 1.0)
    ):
        raise ValueError(
            "same_class_nested_area_ratio must be finite in [0, 1], "
            f"got {same_class_nested_area_ratio!r}"
        )
    if (
        isinstance(cross_class_area_ratio_max, bool)
        or not isinstance(cross_class_area_ratio_max, (int, float))
        or not math.isfinite(cross_class_area_ratio_max)
        or cross_class_area_ratio_max < 1.0
    ):
        raise ValueError(
            f"cross_class_area_ratio_max must be finite >= 1.0, got {cross_class_area_ratio_max!r}"
        )


def _suppress_same_class_nested(
    boxes: np.ndarray,
    keep_indices: list[int],
    *,
    iomin_threshold: float,
    max_small_to_large_ratio: float,
) -> list[int]:
    """Suppress lower-confidence part boxes nested inside a same-class container box."""
    if max_small_to_large_ratio <= 0.0 or len(keep_indices) <= 1:
        return keep_indices

    surviving: list[int] = []
    for cand in keep_indices:
        cx1, cy1, cx2, cy2 = boxes[cand]
        c_area = max(0.0, float(cx2 - cx1)) * max(0.0, float(cy2 - cy1))
        if c_area <= 0.0:
            continue
        is_nested = False
        for kept in surviving:
            kx1, ky1, kx2, ky2 = boxes[kept]
            k_area = max(0.0, float(kx2 - kx1)) * max(0.0, float(ky2 - ky1))
            ix1 = max(float(cx1), float(kx1))
            iy1 = max(float(cy1), float(ky1))
            ix2 = min(float(cx2), float(kx2))
            iy2 = min(float(cy2), float(ky2))
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            min_area = min(c_area, k_area)
            max_area = max(c_area, k_area)
            if (
                min_area > 0.0
                and (inter / min_area) >= iomin_threshold
                and (min_area / max_area) <= max_small_to_large_ratio
            ):
                is_nested = True
                break
        if not is_nested:
            surviving.append(cand)
    return surviving


def _cross_class_nms_indices(
    boxes: np.ndarray,
    scores: np.ndarray,
    overlap_threshold: float,
    area_ratio_max: float,
) -> list[int]:
    """Cross-class greedy NMS suppressing near-equal-scale synonym duplicates by IoMin."""
    n = int(boxes.shape[0])
    if n == 0:
        return []
    if overlap_threshold >= 1.0:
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
        min_a = np.minimum(areas[i], areas[rest])
        max_a = np.maximum(areas[i], areas[rest])
        with np.errstate(divide="ignore", invalid="ignore"):
            iomin = np.where(min_a > 0.0, inter / min_a, 0.0)
            area_ratio = np.where(min_a > 0.0, max_a / min_a, float("inf"))
        suppress = (iomin >= overlap_threshold) & (area_ratio <= area_ratio_max)
        order = rest[~suppress]
    return keep


def filter_and_nms_detections(
    detections: Sequence[OpenVocabDetection],
    frame_wh: tuple[int, int],
    *,
    iou_nms: float = 0.55,
    class_agnostic_nms_iou: float = 0.75,
    min_box_area_px: float = 64.0,
    max_box_area_ratio: float = 0.92,
    max_detections: int = 40,
    same_class_nested_iomin: float = 0.85,
    same_class_nested_area_ratio: float = 0.65,
    cross_class_area_ratio_max: float = 1.8,
) -> list[OpenVocabDetection]:
    """Filter degenerate boxes and apply per-class, nested IoMin, and cross-class NMS."""
    _validate_nms_params(
        iou_nms,
        class_agnostic_nms_iou,
        min_box_area_px,
        max_box_area_ratio,
        max_detections,
        same_class_nested_iomin,
        same_class_nested_area_ratio,
        cross_class_area_ratio_max,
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

    # 1. Per-class IoU NMS + nested part-in-whole IoMin suppression.
    by_label: dict[str, list[int]] = {}
    for idx, det in enumerate(filtered):
        by_label.setdefault(det.label, []).append(idx)

    per_class_keep: list[int] = []
    for label_indices in by_label.values():
        boxes = np.asarray([filtered[i].xyxy for i in label_indices], dtype=np.float64)
        scores = np.asarray([filtered[i].conf for i in label_indices], dtype=np.float64)
        kept_local = _greedy_nms_indices(boxes, scores, iou_nms)
        kept_local = _suppress_same_class_nested(
            boxes,
            kept_local,
            iomin_threshold=same_class_nested_iomin,
            max_small_to_large_ratio=same_class_nested_area_ratio,
        )
        per_class_keep.extend(label_indices[k] for k in kept_local)

    per_class_keep.sort(key=lambda idx: -filtered[idx].conf)
    stage1 = [filtered[idx] for idx in per_class_keep]

    # 2. Cross-class NMS on near-equal-scale overlaps (preserves rider+bike / helmet+person).
    if class_agnostic_nms_iou < 1.0 and len(stage1) > 1:
        boxes_all = np.asarray([d.xyxy for d in stage1], dtype=np.float64)
        scores_all = np.asarray([d.conf for d in stage1], dtype=np.float64)
        kept_global = _cross_class_nms_indices(
            boxes_all,
            scores_all,
            class_agnostic_nms_iou,
            cross_class_area_ratio_max,
        )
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
        iou_nms: float = 0.55,
        class_agnostic_nms_iou: float = 0.75,
        min_box_area_px: float = 64.0,
        max_box_area_ratio: float = 0.92,
        max_detections: int = 40,
        same_class_nested_iomin: float = 0.85,
        same_class_nested_area_ratio: float = 0.65,
        cross_class_area_ratio_max: float = 1.8,
        vision_runner: BaseMultiTensorRunner | None = None,
        enable_prompt_ensembling: bool = True,
        use_fast_preprocess: bool = True,
        strip_leading_article: bool = False,
        compute_objectness: bool = False,
        fast_path: bool = True,
        box_precision: Literal["model", "fp32"] = "model",
        rect_margin_rows: int = 0,
        cuda_graph: bool = False,
        competition_pool: str = "full",
        competition_similarity: float = 0.90,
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
            same_class_nested_iomin,
            same_class_nested_area_ratio,
            cross_class_area_ratio_max,
        )
        if box_precision not in ("model", "fp32"):
            raise ValueError(f"box_precision must be 'model' or 'fp32', got {box_precision!r}")
        if box_precision == "fp32" and not fast_path:
            raise ValueError("box_precision='fp32' is implemented by the fast path only")
        if (
            isinstance(rect_margin_rows, bool)
            or not isinstance(rect_margin_rows, int)
            or rect_margin_rows < 0
        ):
            raise ValueError(f"rect_margin_rows must be strict int >= 0, got {rect_margin_rows!r}")
        # Only read with a variable-height engine, see `export_owlv2_rect_vision_onnx`.
        self.rect_margin_rows = rect_margin_rows
        if cuda_graph and not fast_path:
            raise ValueError("cuda_graph=True needs fast_path=True")
        self.fast_path = bool(fast_path)
        # Off by default: see the note on capture and other threads in `owlv2_fast.py`.
        self.cuda_graph = bool(cuda_graph)
        self.box_precision = box_precision
        self._fast_executor: Owlv2GraphExecutor | None = None
        self._fast_path_failed = False
        self.model_id = model_id
        self.device = device
        self.max_prompts_per_call = max_prompts_per_call
        self.estimated_vram_mb = estimated_vram_mb
        self.iou_nms = iou_nms
        self.class_agnostic_nms_iou = class_agnostic_nms_iou
        self.min_box_area_px = min_box_area_px
        self.max_box_area_ratio = max_box_area_ratio
        self.max_detections = max_detections
        self.same_class_nested_iomin = same_class_nested_iomin
        self.same_class_nested_area_ratio = same_class_nested_area_ratio
        self.cross_class_area_ratio_max = cross_class_area_ratio_max
        self._governor = governor
        self._vision_runner = vision_runner
        self.enable_prompt_ensembling = bool(enable_prompt_ensembling)
        self.use_fast_preprocess = bool(use_fast_preprocess)
        # Templates already contain an article, so "a car" is otherwise encoded as
        # "a photo of a a car". Detection labels keep the prompt exactly as given.
        self.strip_leading_article = bool(strip_leading_article)
        # The objectness head costs a forward pass and only objectness recovery reads it.
        self.compute_objectness = bool(compute_objectness)
        # Vocabulary competition: see `enable_vocab_competition`. The pool and the similarity
        # above which a distractor is dropped for being too close to a prompt are fixed for the
        # life of the adapter, so every pipeline sharing it sees the same margins.
        vc.load_pool(competition_pool)  # fail on a bad pool name here, not on the first frame
        if not 0.0 < float(competition_similarity) <= 1.0:
            raise ValueError(
                f"competition_similarity must be in (0, 1], got {competition_similarity!r}"
            )
        self.competition_pool = competition_pool
        self.competition_similarity = float(competition_similarity)
        self._competition = False
        self._distractor_embeds: Any = None
        self._distractor_unit: np.ndarray | None = None
        self._exclusion_cache = vc.ExclusionCache()
        self._joint_cache = vc.ExclusionCache()
        self._truncation_warned: set[str] = set()
        self._lock = threading.RLock()
        self._processor: Any = None
        self._model: Any = None
        self._post_fn: Any = None
        self._post_has_text_labels = False
        self._image_embedder_has_interp = False
        self._model_dtype: Any = None
        self._text_cache: OrderedDict[tuple[str, ...], tuple[Any, Any]] = OrderedDict()
        self._cuda_mean_std: tuple[Any, Any] | None = None
        self._last_peak_vram_mb: float | None = None

        if self._governor is not None:
            self._governor.register_shed_handler(
                "hot",
                self.unload,
                key=f"Owlv2Adapter:{id(self)}",
            )

    def enable_objectness(self) -> None:
        """Report each box's objectness from now on.

        Called by every pipeline that has objectness recovery enabled. There is no way to switch
        it off again, because one adapter may serve several pipelines.
        """
        self.compute_objectness = True

    def enable_vocab_competition(self) -> None:
        """Report each box's `margin` over the distractor names from now on.

        The class head then scores every box against the distractor pool in the same matmul, which
        costs about a millisecond per frame. Whether a margin drops a detection is decided by the
        pipeline (`PipelineConfig.vocab_competition`), so pipelines sharing this adapter keep their
        own setting. There is no way to switch it off again, as with `enable_objectness`.
        """
        self._competition = True

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None and self._processor is not None

    @property
    def last_peak_vram_mb(self) -> float | None:
        return self._last_peak_vram_mb

    def load(self) -> None:
        """Lazily load OWLv2 weights onto target device in optimal native dtype."""
        with self._lock:
            if self.is_loaded:
                return
            try:
                import torch
                from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

                has_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
                target_device = self.device if has_cuda else "cpu"
                self.device = target_device
                if has_cuda:
                    major, _minor = torch.cuda.get_device_capability(target_device)
                    target_dtype = torch.bfloat16 if major >= 8 else torch.float16
                else:
                    target_dtype = torch.float32

                from_pretrained_params = inspect.signature(
                    AutoModelForZeroShotObjectDetection.from_pretrained
                ).parameters
                dtype_kw: dict[str, Any] = (
                    {"dtype": target_dtype}
                    if "dtype" in from_pretrained_params
                    else {"torch_dtype": target_dtype}
                )
                try:
                    processor = AutoProcessor.from_pretrained(self.model_id, local_files_only=True)
                    model = AutoModelForZeroShotObjectDetection.from_pretrained(
                        self.model_id,
                        local_files_only=True,
                        **dtype_kw,
                    )
                except OSError:
                    processor = AutoProcessor.from_pretrained(self.model_id)
                    model = AutoModelForZeroShotObjectDetection.from_pretrained(
                        self.model_id,
                        **dtype_kw,
                    )
                model.to(target_device, dtype=target_dtype)
                model.eval()
                post_fn = getattr(processor, "post_process_grounded_object_detection", None)
                if post_fn is None:
                    post_fn = processor.post_process_object_detection
                self._post_fn = post_fn
                self._post_has_text_labels = "text_labels" in inspect.signature(post_fn).parameters
                if hasattr(model, "image_embedder"):
                    self._image_embedder_has_interp = (
                        "interpolate_pos_encoding"
                        in inspect.signature(model.image_embedder).parameters
                    )
                else:
                    self._image_embedder_has_interp = False
                self._processor = processor
                self._model = model
                self._model_dtype = target_dtype
                self._text_cache.clear()
                if (
                    self._vision_runner is not None
                    and hasattr(model, "owlv2")
                    and hasattr(model.owlv2, "get_text_features")
                    and hasattr(model, "class_predictor")
                ):
                    with suppress(Exception):
                        if hasattr(model.owlv2, "vision_model"):
                            delattr(model.owlv2, "vision_model")
                        if hasattr(model, "box_head"):
                            delattr(model, "box_head")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
            except Exception as exc:
                if _is_cuda_oom(exc):
                    if self._governor is not None:
                        self._governor.record_oom_shedding(exc)
                    self.unload()
                    raise ov_error(
                        "CV_VRAM_002", f"CUDA OOM loading {self.model_id}: {exc}"
                    ) from exc
                raise ov_error(
                    "CV_GROUND_001",
                    f"Failed to load OWLv2 '{self.model_id}': {exc}",
                ) from exc

    def unload(self) -> None:
        """Release model weights, clear cached prompt embeddings, and clear CUDA cache."""
        with self._lock:
            if self._fast_executor is not None:
                self._fast_executor.close()
                self._fast_executor = None
            self._model = None
            self._processor = None
            self._post_fn = None
            self._post_has_text_labels = False
            self._image_embedder_has_interp = False
            self._model_dtype = None
            self._text_cache.clear()
            self._distractor_embeds = None
            self._distractor_unit = None
            self._exclusion_cache.clear()
            self._joint_cache.clear()
            self._cuda_mean_std = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _texts_for_chunk(self, chunk: Sequence[str]) -> list[str]:
        """Exact strings sent to the text tower for `chunk`, templates applied."""
        if not (self.enable_prompt_ensembling and _OWLV2_PROMPT_TEMPLATES):
            return list(chunk)
        subjects = (
            [_LEADING_ARTICLE.sub("", p, count=1) for p in chunk]
            if self.strip_leading_article
            else list(chunk)
        )
        return [tmpl.format(s) for s in subjects for tmpl in _OWLV2_PROMPT_TEMPLATES]

    def _warn_if_truncated(self, texts: Sequence[str]) -> None:
        tokenizer = getattr(self._processor, "tokenizer", None)
        limit = getattr(tokenizer, "model_max_length", None)
        if tokenizer is None or not isinstance(limit, int):
            return
        for text in texts:
            if text in self._truncation_warned:
                continue
            tokens = len(tokenizer(text)["input_ids"])
            if tokens <= limit:
                continue
            if len(self._truncation_warned) < 1024:
                self._truncation_warned.add(text)
            get_logger("owlv2").warning(
                f"Prompt {text!r} is {tokens} tokens; OWLv2 reads {limit} and the rest is dropped"
            )

    def _get_cached_text_features(self, chunk: Sequence[str]) -> tuple[Any, Any]:
        texts = self._texts_for_chunk(chunk)
        # Keyed on what is actually encoded, so prompts that template identically share a row.
        key = ("ens" if self.enable_prompt_ensembling else "raw", *texts)
        cached = self._text_cache.get(key)
        if cached is not None:
            self._text_cache.move_to_end(key)
            return cached

        self._warn_if_truncated(texts)
        result = self._encode_texts(chunk, texts)
        self._text_cache[key] = result
        while len(self._text_cache) > 64:
            self._text_cache.popitem(last=False)
        return result

    def _encode_texts(self, chunk: Sequence[str], texts: list[str]) -> tuple[Any, Any]:
        """Run the text tower on `texts` (`chunk` with templates applied) and merge templates."""
        # Without truncation a prompt over the text tower's 16 positions fails every keyframe.
        text_inputs = self._processor(text=[texts], truncation=True, return_tensors="pt")
        input_ids = text_inputs["input_ids"].to(self.device)
        attn_mask = text_inputs.get("attention_mask")
        if attn_mask is not None:
            attn_mask = attn_mask.to(self.device)
        raw_embeds = self._model.owlv2.get_text_features(
            input_ids=input_ids,
            attention_mask=attn_mask,
        )
        if hasattr(raw_embeds, "pooler_output") and raw_embeds.pooler_output is not None:
            query_embeds = raw_embeds.pooler_output
        elif isinstance(raw_embeds, tuple):
            query_embeds = raw_embeds[0]
        else:
            query_embeds = raw_embeds

        num_t = len(_OWLV2_PROMPT_TEMPLATES)
        expected_expanded = len(chunk) * num_t
        if (
            self.enable_prompt_ensembling
            and num_t > 1
            and len(query_embeds.shape) >= 2
            and int(query_embeds.shape[0]) == expected_expanded
            and hasattr(query_embeds, "norm")
        ):
            hidden_dim = int(query_embeds.shape[-1])
            grouped = query_embeds.reshape(1, len(chunk), num_t, hidden_dim)
            norms = grouped.norm(dim=-1, keepdim=True)
            unit = grouped / norms.clamp(min=1e-6)
            mean_unit = unit.mean(dim=2)
            mean_unit = mean_unit / mean_unit.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            avg_norm = norms.mean(dim=2)
            query_embeds = mean_unit * avg_norm
            if int(input_ids.shape[0]) == expected_expanded:
                reshaped_ids = input_ids.reshape(1, len(chunk), num_t, input_ids.shape[-1])[:, :, 0]
            else:
                reshaped_ids = input_ids.reshape(1, len(chunk), input_ids.shape[-1])
        else:
            query_embeds = query_embeds.reshape(1, len(chunk), query_embeds.shape[-1])
            reshaped_ids = input_ids.reshape(1, len(chunk), input_ids.shape[-1])

        if self._model_dtype is not None:
            query_embeds = query_embeds.to(dtype=self._model_dtype)
        query_mask = reshaped_ids[..., 0] > 0
        return query_embeds, query_mask

    def _text_encoder_revision(self) -> str | None:
        """Identifies the text tower's weights, for the cache of encoded distractor names.

        The Hub commit hash if the config has one (it has none for a checkpoint loaded from a local
        directory, where only the weights tell revisions apart), else a digest of the parameters
        that end the text tower: a different checkpoint changes them, a change of README or config
        does not.
        """
        commit = getattr(getattr(self._model, "config", None), "_commit_hash", None)
        if commit:
            return str(commit)
        owlv2 = getattr(self._model, "owlv2", None)
        text_model = getattr(owlv2, "text_model", None)
        parts = [
            getattr(owlv2, "text_projection", None),
            getattr(text_model, "final_layer_norm", None),
            getattr(getattr(text_model, "embeddings", None), "position_embedding", None),
        ]
        encoder_layers = getattr(getattr(text_model, "encoder", None), "layers", None)
        if encoder_layers:
            parts.append(encoder_layers[-1])
        digest = hashlib.sha256()
        found = False
        for module in parts:
            if module is None:
                continue
            for name, param in module.named_parameters():
                found = True
                digest.update(name.encode())
                digest.update(param.detach().float().cpu().numpy().tobytes())
        return digest.hexdigest()[:24] if found else None

    def _ensure_distractors(self, torch_mod: Any) -> None:
        """Encode the distractor pool, or read it from the per-revision cache. Idempotent."""
        if self._distractor_embeds is not None:
            return
        pool = vc.load_pool(self.competition_pool)
        revision = self._text_encoder_revision()
        key = vc.embedding_cache_key(
            pool,
            model_id=self.model_id,
            revision=revision,
            templates=_OWLV2_PROMPT_TEMPLATES if self.enable_prompt_ensembling else (),
        )
        cached = vc.load_cached_embeddings(key) if revision else None
        if cached is not None and cached.shape[0] == len(pool):
            embeds = torch_mod.from_numpy(cached).to(self.device)
        else:
            parts = []
            step = 64
            for start in range(0, len(pool), step):
                chunk = list(pool.names[start : start + step])
                emb, _mask = self._encode_texts(chunk, self._texts_for_chunk(chunk))
                parts.append(emb.reshape(len(chunk), -1).float())
            embeds = torch_mod.cat(parts, dim=0)
            if revision:
                vc.store_cached_embeddings(key, embeds.cpu().numpy())
        unit = embeds / embeds.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        self._distractor_unit = unit.cpu().numpy().astype(np.float32)
        dtype = self._model_dtype if self._model_dtype is not None else embeds.dtype
        self._distractor_embeds = embeds.to(dtype=dtype).unsqueeze(0)

    def _distractor_inputs(self, prompts: Sequence[str], torch_mod: Any) -> tuple[Any, Any]:
        """`(embeds, mask)` of the distractors that compete with `prompts`: shape `(1, D, dim)` and
        `(1, D)`. A distractor that is a synonym, hyponym or close neighbour of a prompt is masked
        out instead of removed, so the matmul keeps one shape whatever the prompts are."""
        self._ensure_distractors(torch_mod)
        key = tuple(prompts)
        mask = self._exclusion_cache.get(key)
        if mask is None:
            pool = vc.load_pool(self.competition_pool)
            excluded = vc.excluded_by_name(pool, key)
            prompt_unit = []
            for start in range(0, len(key), self.max_prompts_per_call):
                emb, _ = self._get_cached_text_features(
                    key[start : start + self.max_prompts_per_call]
                )
                emb = emb.reshape(-1, emb.shape[-1]).float()
                prompt_unit.append((emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-6)).cpu())
            if prompt_unit and self._distractor_unit is not None:
                excluded |= vc.excluded_by_similarity(
                    self._distractor_unit,
                    torch_mod.cat(prompt_unit, dim=0).numpy().astype(np.float32),
                    self.competition_similarity,
                )
            mask = torch_mod.from_numpy(~excluded).to(self.device).unsqueeze(0)
            self._exclusion_cache.put(key, mask)
        return self._distractor_embeds, mask

    def _competitor_max(self, image_feats: Any, prompts: Sequence[str], torch_mod: Any) -> Any:
        """Best distractor logit of every patch, `(B, N)` float32."""
        embeds, mask = self._distractor_inputs(prompts, torch_mod)
        batch = int(image_feats.shape[0])
        if batch > 1:
            embeds = embeds.expand(batch, -1, -1)
            mask = mask.expand(batch, -1)
        logits, _ = self._model.class_predictor(image_feats, embeds, mask)
        return logits.float().max(dim=-1).values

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

    def _extract_target_hw(self) -> tuple[int, int]:
        img_proc = getattr(self._processor, "image_processor", None)
        sz = getattr(img_proc, "size", None)
        if isinstance(sz, dict):
            h_v = sz.get("height")
            w_v = sz.get("width")
            if (
                isinstance(h_v, int)
                and not isinstance(h_v, bool)
                and isinstance(w_v, int)
                and not isinstance(w_v, bool)
                and h_v > 0
                and w_v > 0
            ):
                return h_v, w_v
        return (960, 960)

    def _max_supported_batch_size(self) -> int:
        """Return max vision batch size supported by active backend or runner metadata."""
        if self._vision_runner is None:
            return 8
        meta = getattr(self._vision_runner, "metadata", None)
        if not isinstance(meta, dict):
            meta = getattr(self._vision_runner, "_meta", None)
        if not isinstance(meta, dict):
            eng_path = getattr(self._vision_runner, "_engine_path", None)
            if eng_path is not None:
                with suppress(Exception):
                    meta = read_sidecar_meta(eng_path)
        if isinstance(meta, dict):
            shapes = meta.get("input_shapes")
            if isinstance(shapes, dict):
                max_shape = shapes.get("max")
                if (
                    isinstance(max_shape, (list, tuple))
                    and len(max_shape) >= 1
                    and isinstance(max_shape[0], int)
                    and not isinstance(max_shape[0], bool)
                    and max_shape[0] >= 1
                ):
                    return int(max_shape[0])
        engine = getattr(self._vision_runner, "_engine", None)
        if engine is not None and hasattr(engine, "get_tensor_profile_shape"):
            with suppress(Exception):
                in_names = getattr(self._vision_runner, "input_names", None)
                t_name = str(in_names[0]) if in_names else "pixel_values"
                prof = engine.get_tensor_profile_shape(t_name, 0)
                if len(prof) >= 3 and len(prof[2]) >= 1:
                    max_b = int(prof[2][0])
                    if max_b >= 1:
                        return max_b
        return 1

    def _with_objectness(
        self,
        results: Any,
        *,
        image_feats: Any,
        logits: Any,
        score_threshold: float,
        torch_mod: Any,
        with_objectness: bool = True,
        competitor_max: Any = None,
    ) -> Any:
        """Attach each kept box's objectness probability and competition margin to the results.

        `competitor_max` is the best distractor logit of every patch, `(B, N)`; the margin is the
        box's own logit (its best prompt) minus that.
        """
        predictor = getattr(self._model, "objectness_predictor", None)
        objectness = (
            torch_mod.sigmoid(predictor(image_feats).float())
            if with_objectness and predictor is not None
            else None
        )
        if (objectness is None and competitor_max is None) or not results:
            return results
        margin = (
            None
            if competitor_max is None
            else (torch_mod.max(logits, dim=-1).values.float() - competitor_max.float()).clamp(
                -_MAX_MARGIN, _MAX_MARGIN
            )
        )
        out: list[Any] = []
        for b_idx, res in enumerate(results):
            # Same selection as the HF post-processor, which keeps boxes in index order.
            keep = torch_mod.sigmoid(torch_mod.max(logits[b_idx], dim=-1).values) > float(
                score_threshold
            )
            extra: dict[str, Any] = {}
            if objectness is not None:
                kept = objectness[b_idx].reshape(-1)[keep]
                if len(kept) == len(res["scores"]):
                    extra["objectness"] = kept
            if margin is not None:
                kept_margin = margin[b_idx].reshape(-1)[keep]
                if len(kept_margin) == len(res["scores"]):
                    extra["margin"] = kept_margin
            out.append({**res, **extra})
        return out

    def _append_post_result_detections(
        self,
        res_item: Any,
        *,
        chunk: list[str],
        chunk_start: int,
        score_threshold: float,
        frame_wh: tuple[int, int],
        out_detections: list[OpenVocabDetection],
    ) -> None:
        boxes = res_item["boxes"].detach().float().cpu().numpy()
        scores = res_item["scores"].detach().float().cpu().numpy()
        raw_labels = res_item.get("text_labels", res_item.get("labels", []))
        objectness_t = res_item.get("objectness")
        margin_t = res_item.get("margin")
        self._append_detections(
            boxes,
            scores,
            raw_labels,
            None if objectness_t is None else objectness_t.detach().float().cpu().numpy(),
            None if margin_t is None else margin_t.detach().float().cpu().numpy(),
            chunk=chunk,
            chunk_start=chunk_start,
            score_threshold=score_threshold,
            frame_wh=frame_wh,
            out_detections=out_detections,
        )

    @staticmethod
    def _append_detections(
        boxes: Any,
        scores: Any,
        raw_labels: Any,
        objectness_values: Any | None,
        margin_values: Any | None,
        *,
        chunk: list[str],
        chunk_start: int,
        score_threshold: float,
        frame_wh: tuple[int, int],
        out_detections: list[OpenVocabDetection],
    ) -> None:
        w, h = frame_wh
        objectness: list[float | None] = (
            [None] * len(scores)
            if objectness_values is None
            else [float(v) for v in objectness_values]
        )

        margins: list[float | None] = (
            [None] * len(scores) if margin_values is None else [float(v) for v in margin_values]
        )

        for box, score_val, raw_lbl, obj_val, margin_val in zip(
            boxes, scores, raw_labels, objectness, margins, strict=False
        ):
            score = float(score_val)
            if score < score_threshold:
                continue
            if isinstance(raw_lbl, int) or hasattr(raw_lbl, "item"):
                local_idx = int(raw_lbl.item() if hasattr(raw_lbl, "item") else raw_lbl)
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
            out_detections.append(
                OpenVocabDetection(
                    xyxy=(x1, y1, x2, y2),
                    conf=min(1.0, max(0.0, score)),
                    label=canonical_label,
                    prompt_index=chunk_start + local_idx,
                    objectness=None if obj_val is None else min(1.0, max(0.0, obj_val)),
                    margin=margin_val,
                )
            )

    def _run_vision_tensor_locked(
        self,
        *,
        pv_gpu_pre: Any,
        pv_np: np.ndarray | None,
        pv_tensor: Any,
        torch_mod: Any,
        expected_batch: int,
    ) -> tuple[Any, Any]:
        """Run vision_runner or PyTorch image_embedder+box_predictor on tensor batch."""
        if self._vision_runner is not None:
            out_dtype = self._model_dtype if self._model_dtype is not None else torch_mod.float32
            if hasattr(self._vision_runner, "infer_gpu_tensors"):
                if pv_gpu_pre is not None:
                    pv_gpu = pv_gpu_pre
                else:
                    pv_src = torch_mod.from_numpy(pv_np) if pv_np is not None else pv_tensor
                    pv_gpu = pv_src.to(device=self.device, dtype=torch_mod.float32)
                runner_out = self._vision_runner.infer_gpu_tensors({"pixel_values": pv_gpu})
                if "image_feats" not in runner_out or "pred_boxes" not in runner_out:
                    raise ov_error(
                        "CV_MODEL_002",
                        "OWLv2 vision_runner missing 'image_feats' or 'pred_boxes'",
                    )
                image_feats = runner_out["image_feats"].to(device=self.device, dtype=out_dtype)
                pred_boxes = runner_out["pred_boxes"].to(device=self.device, dtype=out_dtype)
            else:
                if pv_np is None:
                    src_t = pv_gpu_pre if pv_gpu_pre is not None else pv_tensor
                    pv_np = np.ascontiguousarray(
                        src_t.detach().float().cpu().numpy(),
                        dtype=np.float32,
                    )
                try:
                    runner_out = self._vision_runner.infer(
                        {"pixel_values": pv_np},
                        check_finite=False,
                    )
                except TypeError:
                    runner_out = self._vision_runner.infer({"pixel_values": pv_np})
                if "image_feats" not in runner_out or "pred_boxes" not in runner_out:
                    raise ov_error(
                        "CV_MODEL_002",
                        "OWLv2 vision_runner missing 'image_feats' or 'pred_boxes'",
                    )
                image_feats = torch_mod.from_numpy(
                    np.ascontiguousarray(runner_out["image_feats"])
                ).to(device=self.device, dtype=out_dtype)
                pred_boxes = torch_mod.from_numpy(
                    np.ascontiguousarray(runner_out["pred_boxes"])
                ).to(device=self.device, dtype=out_dtype)
        else:
            pv_src = (
                pv_gpu_pre
                if pv_gpu_pre is not None
                else (torch_mod.from_numpy(pv_np) if pv_np is not None else pv_tensor)
            )
            pixel_values = pv_src.to(
                self.device,
                dtype=self._model_dtype if self._model_dtype is not None else pv_src.dtype,
            )
            expected_sz = getattr(
                getattr(getattr(self._model, "config", None), "vision_config", None),
                "image_size",
                None,
            )
            interp_pos = isinstance(expected_sz, int) and (
                pixel_values.shape[-2] != expected_sz or pixel_values.shape[-1] != expected_sz
            )
            img_out = (
                self._model.image_embedder(
                    pixel_values=pixel_values,
                    interpolate_pos_encoding=interp_pos,
                )
                if self._image_embedder_has_interp
                else self._model.image_embedder(pixel_values=pixel_values)
            )
            feature_map = img_out[0] if isinstance(img_out, tuple) else img_out
            batch_size, nh, nw, hidden_dim = feature_map.shape
            image_feats = torch_mod.reshape(feature_map, (batch_size, nh * nw, hidden_dim))
            pred_boxes = self._model.box_predictor(image_feats, feature_map, interp_pos)

        if (
            int(image_feats.shape[0]) != expected_batch
            or int(pred_boxes.shape[0]) != expected_batch
        ):
            raise ov_error(
                "CV_MODEL_002",
                f"OWLv2 vision batch mismatch: got image_feats={tuple(image_feats.shape)}, "
                f"pred_boxes={tuple(pred_boxes.shape)} for expected B={expected_batch}",
            )
        return image_feats, pred_boxes

    def _infer_one_fast_locked(
        self,
        frame_bgr: np.ndarray,
        chunk: list[str],
        *,
        score_threshold: float,
        torch_mod: Any,
    ) -> list[OpenVocabDetection] | None:
        """One frame through `Owlv2GraphExecutor`, or `None` to use the ordinary path."""
        if (
            not self.fast_path
            or self._fast_path_failed
            or not self.use_fast_preprocess
            or getattr(self._vision_runner, "_engine", None) is None
            or not self.device.startswith("cuda")
            or not torch_mod.cuda.is_available()
            or not hasattr(self._processor, "image_processor")
        ):
            return None

        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        query_embeds, query_mask = self._get_cached_text_features(chunk)
        n_prompts = len(chunk)
        if self._competition:
            # One matmul for the prompts and the distractors: the executor splits the logits.
            joint_key = tuple(chunk)
            joint = self._joint_cache.get(joint_key)
            if joint is None:
                dis_embeds, dis_mask = self._distractor_inputs(chunk, torch_mod)
                joint = (
                    torch_mod.cat([query_embeds, dis_embeds], dim=1),
                    torch_mod.cat([query_mask, dis_mask], dim=1),
                )
                self._joint_cache.put(joint_key, joint)
            query_embeds, query_mask = joint
        if self._cuda_mean_std is None:
            self._cuda_mean_std = (
                torch_mod.tensor(
                    _OWLV2_MEAN.reshape(1, 3, 1, 1), device=self.device, dtype=torch_mod.float32
                ),
                torch_mod.tensor(
                    _OWLV2_STD.reshape(1, 3, 1, 1), device=self.device, dtype=torch_mod.float32
                ),
            )
        pixel_values = _preprocess_owlv2_bgr_to_cuda_tensor(
            frame_bgr,
            self._vision_input_hw((h, w)),
            device=self.device,
            torch_mod=torch_mod,
            mean_t=self._cuda_mean_std[0],
            std_t=self._cuda_mean_std[1],
        )
        try:
            if self._fast_executor is None:
                compute_dtype = self._model_dtype or torch_mod.float32
                self._fast_executor = Owlv2GraphExecutor(
                    torch_mod=torch_mod,
                    runner=self._vision_runner,
                    model=self._model,
                    device=self.device,
                    compute_dtype=compute_dtype,
                    box_dtype=(
                        torch_mod.float32 if self.box_precision == "fp32" else compute_dtype
                    ),
                    use_cuda_graph=self.cuda_graph,
                )
            out = self._fast_executor.run(
                pixel_values,
                query_embeds,
                query_mask,
                frame_hw=(h, w),
                score_threshold=score_threshold,
                with_objectness=self.compute_objectness
                and getattr(self._model, "objectness_predictor", None) is not None,
                n_prompts=n_prompts if self._competition else None,
            )
        except Exception as exc:
            if _is_cuda_oom(exc):
                raise
            get_logger("owlv2").warning(
                f"OWLv2 single-copy path failed ({exc}); using the ordinary TensorRT path"
            )
            self._fast_path_failed = True
            if self._fast_executor is not None:
                self._fast_executor.close()
                self._fast_executor = None
            return None

        detections: list[OpenVocabDetection] = []
        self._append_detections(
            out.boxes_xyxy,
            out.scores,
            [chunk[i] for i in out.prompt_indices],
            out.objectness,
            out.margin,
            chunk=chunk,
            chunk_start=0,
            score_threshold=score_threshold,
            frame_wh=(w, h),
            out_detections=detections,
        )
        return detections

    def _vision_input_hw(self, frame_hw: tuple[int, int]) -> tuple[int, int]:
        """Height and width of the tensor the vision backend is given for this frame."""
        meta = getattr(self._vision_runner, "_meta", None)
        rect = meta.get("owlv2_rect") if isinstance(meta, dict) else None
        if not isinstance(rect, dict):
            return self._extract_target_hw()
        rows = owlv2_rect_rows(
            frame_hw,
            margin_rows=self.rect_margin_rows,
            min_rows=int(rect["min_rows"]),
            max_rows=int(rect["max_rows"]),
        )
        return (rows * _OWLV2_PATCH_PX, _OWLV2_GRID_SIDE * _OWLV2_PATCH_PX)

    def _infer_one_locked(
        self,
        frame_bgr: np.ndarray,
        valid_prompts: list[str],
        *,
        score_threshold: float,
        supports_decoupled: bool,
        output_cls: Any,
        post_fn: Any,
        has_text_labels: bool,
        torch_mod: Any,
        pil_image_cls: Any,
    ) -> list[OpenVocabDetection]:
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        if supports_decoupled and len(valid_prompts) <= self.max_prompts_per_call:
            fast_detections = self._infer_one_fast_locked(
                frame_bgr, valid_prompts, score_threshold=score_threshold, torch_mod=torch_mod
            )
            if fast_detections is not None:
                return self._filter_and_nms(fast_detections, (w, h))

        detections: list[OpenVocabDetection] = []
        target_sizes = torch_mod.tensor([[h, w]], device=self.device)
        use_fast = (
            supports_decoupled
            and self.use_fast_preprocess
            and hasattr(self._processor, "image_processor")
        )
        pil_img: Any = None
        image_feats: Any = None
        pred_boxes: Any = None

        if supports_decoupled:
            pv_np: np.ndarray | None = None
            pv_tensor: Any = None
            pv_gpu_pre: Any = None
            cuda_pre_ok = (
                use_fast and self.device.startswith("cuda") and torch_mod.cuda.is_available()
            )
            if cuda_pre_ok:
                if self._cuda_mean_std is None:
                    self._cuda_mean_std = (
                        torch_mod.tensor(
                            _OWLV2_MEAN.reshape(1, 3, 1, 1),
                            device=self.device,
                            dtype=torch_mod.float32,
                        ),
                        torch_mod.tensor(
                            _OWLV2_STD.reshape(1, 3, 1, 1),
                            device=self.device,
                            dtype=torch_mod.float32,
                        ),
                    )
                mean_gpu, std_gpu = self._cuda_mean_std
                pv_gpu_pre = _preprocess_owlv2_bgr_to_cuda_tensor(
                    frame_bgr,
                    self._vision_input_hw((h, w)),
                    device=self.device,
                    torch_mod=torch_mod,
                    mean_t=mean_gpu,
                    std_t=std_gpu,
                )
            elif use_fast:
                pv_np = _preprocess_owlv2_bgr_to_nchw(frame_bgr, self._extract_target_hw())
            else:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_img = pil_image_cls.fromarray(rgb)
                img_inputs = self._processor(images=pil_img, return_tensors="pt")
                pv_tensor = img_inputs["pixel_values"]

            image_feats, pred_boxes = self._run_vision_tensor_locked(
                pv_gpu_pre=pv_gpu_pre,
                pv_np=pv_np,
                pv_tensor=pv_tensor,
                torch_mod=torch_mod,
                expected_batch=1,
            )

        competitor_max: Any = None
        if self._competition and supports_decoupled and image_feats is not None:
            competitor_max = self._competitor_max(image_feats, valid_prompts, torch_mod)

        for chunk_start in range(0, len(valid_prompts), self.max_prompts_per_call):
            chunk = valid_prompts[chunk_start : chunk_start + self.max_prompts_per_call]
            if supports_decoupled and image_feats is not None and pred_boxes is not None:
                query_embeds, query_mask = self._get_cached_text_features(chunk)
                pred_logits, _ = self._model.class_predictor(image_feats, query_embeds, query_mask)
                outputs: Any = output_cls(pred_boxes=pred_boxes, logits=pred_logits)
            else:
                if pil_img is None:
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    pil_img = pil_image_cls.fromarray(rgb)
                inputs = self._processor(
                    text=[chunk], images=pil_img, truncation=True, return_tensors="pt"
                )
                moved = {
                    k: (
                        v.to(self.device, dtype=self._model_dtype)
                        if self._model_dtype is not None and v.is_floating_point()
                        else v.to(self.device)
                    )
                    for k, v in inputs.items()
                }
                outputs = self._model(**moved)

            post_kwargs: dict[str, Any] = {
                "threshold": float(score_threshold),
                "target_sizes": target_sizes,
            }
            if has_text_labels:
                post_kwargs["text_labels"] = [chunk]

            results = post_fn(outputs=outputs, **post_kwargs)
            if not results:
                continue
            if (
                (self.compute_objectness or competitor_max is not None)
                and supports_decoupled
                and image_feats is not None
                and pred_boxes is not None
            ):
                results = self._with_objectness(
                    results,
                    image_feats=image_feats,
                    logits=pred_logits,
                    score_threshold=score_threshold,
                    torch_mod=torch_mod,
                    with_objectness=self.compute_objectness,
                    competitor_max=competitor_max,
                )
            self._append_post_result_detections(
                results[0],
                chunk=chunk,
                chunk_start=chunk_start,
                score_threshold=score_threshold,
                frame_wh=(w, h),
                out_detections=detections,
            )

        return self._filter_and_nms(detections, (w, h))

    def _filter_and_nms(
        self, detections: list[OpenVocabDetection], frame_wh: tuple[int, int]
    ) -> list[OpenVocabDetection]:
        return filter_and_nms_detections(
            detections,
            frame_wh,
            iou_nms=self.iou_nms,
            class_agnostic_nms_iou=self.class_agnostic_nms_iou,
            min_box_area_px=self.min_box_area_px,
            max_box_area_ratio=self.max_box_area_ratio,
            max_detections=self.max_detections,
            same_class_nested_iomin=self.same_class_nested_iomin,
            same_class_nested_area_ratio=self.same_class_nested_area_ratio,
            cross_class_area_ratio_max=self.cross_class_area_ratio_max,
        )

    def _infer_batch_locked(
        self,
        chunk_frames: Sequence[np.ndarray],
        valid_prompts: list[str],
        *,
        score_threshold: float,
        output_cls: Any,
        post_fn: Any,
        has_text_labels: bool,
        torch_mod: Any,
        pil_image_cls: Any,
    ) -> list[list[OpenVocabDetection]]:
        """Run one batched vision + class_predictor forward pass across `len(chunk_frames)`."""
        batch_sz = len(chunk_frames)
        hw_list = [(int(f.shape[0]), int(f.shape[1])) for f in chunk_frames]
        target_sizes = torch_mod.tensor([[h, w] for h, w in hw_list], device=self.device)
        use_fast = self.use_fast_preprocess and hasattr(self._processor, "image_processor")
        cuda_pre_ok = use_fast and self.device.startswith("cuda") and torch_mod.cuda.is_available()

        pv_gpu_pre: Any = None
        pv_np: np.ndarray | None = None
        pv_tensor: Any = None
        target_hw = self._extract_target_hw()

        if cuda_pre_ok:
            if self._cuda_mean_std is None:
                self._cuda_mean_std = (
                    torch_mod.tensor(
                        _OWLV2_MEAN.reshape(1, 3, 1, 1),
                        device=self.device,
                        dtype=torch_mod.float32,
                    ),
                    torch_mod.tensor(
                        _OWLV2_STD.reshape(1, 3, 1, 1),
                        device=self.device,
                        dtype=torch_mod.float32,
                    ),
                )
            mean_gpu, std_gpu = self._cuda_mean_std
            per_frame_gpu = [
                _preprocess_owlv2_bgr_to_cuda_tensor(
                    frame,
                    target_hw,
                    device=self.device,
                    torch_mod=torch_mod,
                    mean_t=mean_gpu,
                    std_t=std_gpu,
                )
                for frame in chunk_frames
            ]
            pv_gpu_pre = torch_mod.cat(per_frame_gpu, dim=0)
        elif use_fast:
            per_frame_np = [
                _preprocess_owlv2_bgr_to_nchw(frame, target_hw) for frame in chunk_frames
            ]
            pv_np = np.ascontiguousarray(np.concatenate(per_frame_np, axis=0), dtype=np.float32)
        else:
            pil_imgs = [
                pil_image_cls.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                for frame in chunk_frames
            ]
            pv_tensor = self._processor(images=pil_imgs, return_tensors="pt")["pixel_values"]

        image_feats, pred_boxes = self._run_vision_tensor_locked(
            pv_gpu_pre=pv_gpu_pre,
            pv_np=pv_np,
            pv_tensor=pv_tensor,
            torch_mod=torch_mod,
            expected_batch=batch_sz,
        )

        per_frame_dets: list[list[OpenVocabDetection]] = [[] for _ in range(batch_sz)]
        competitor_max: Any = (
            self._competitor_max(image_feats, valid_prompts, torch_mod)
            if self._competition
            else None
        )
        for chunk_start in range(0, len(valid_prompts), self.max_prompts_per_call):
            chunk = valid_prompts[chunk_start : chunk_start + self.max_prompts_per_call]
            query_embeds, query_mask = self._get_cached_text_features(chunk)
            if int(query_embeds.shape[0]) == 1 and batch_sz > 1:
                q_embeds_b = (
                    query_embeds.expand(batch_sz, -1, -1)
                    if hasattr(query_embeds, "expand")
                    else query_embeds.repeat(batch_sz, 1, 1)
                )
                q_mask_b = (
                    query_mask.expand(batch_sz, -1)
                    if hasattr(query_mask, "expand")
                    else query_mask.repeat(batch_sz, 1)
                )
            else:
                q_embeds_b = query_embeds
                q_mask_b = query_mask

            pred_logits, _ = self._model.class_predictor(image_feats, q_embeds_b, q_mask_b)
            outputs: Any = output_cls(pred_boxes=pred_boxes, logits=pred_logits)
            post_kwargs: dict[str, Any] = {
                "threshold": float(score_threshold),
                "target_sizes": target_sizes,
            }
            if has_text_labels:
                post_kwargs["text_labels"] = [chunk] * batch_sz

            results = post_fn(outputs=outputs, **post_kwargs)
            if not results:
                continue
            if self.compute_objectness or competitor_max is not None:
                results = self._with_objectness(
                    results,
                    image_feats=image_feats,
                    logits=pred_logits,
                    score_threshold=score_threshold,
                    torch_mod=torch_mod,
                    with_objectness=self.compute_objectness,
                    competitor_max=competitor_max,
                )
            for b_idx in range(min(batch_sz, len(results))):
                h_b, w_b = hw_list[b_idx]
                self._append_post_result_detections(
                    results[b_idx],
                    chunk=chunk,
                    chunk_start=chunk_start,
                    score_threshold=score_threshold,
                    frame_wh=(w_b, h_b),
                    out_detections=per_frame_dets[b_idx],
                )

        return [
            filter_and_nms_detections(
                dets,
                (hw_list[b_idx][1], hw_list[b_idx][0]),
                iou_nms=self.iou_nms,
                class_agnostic_nms_iou=self.class_agnostic_nms_iou,
                min_box_area_px=self.min_box_area_px,
                max_box_area_ratio=self.max_box_area_ratio,
                max_detections=self.max_detections,
                same_class_nested_iomin=self.same_class_nested_iomin,
                same_class_nested_area_ratio=self.same_class_nested_area_ratio,
                cross_class_area_ratio_max=self.cross_class_area_ratio_max,
            )
            for b_idx, dets in enumerate(per_frame_dets)
        ]

    def ground_batch(
        self,
        frames_bgr: Sequence[np.ndarray],
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[list[OpenVocabDetection]]:
        """Run open-vocabulary detection across multiple BGR frames under a single lease."""
        valid_prompts = self._validate_inputs(prompts, score_threshold)
        if not frames_bgr:
            return []
        for idx, frame in enumerate(frames_bgr):
            _validate_owlv2_bgr_frame(frame, label=f"frame[{idx}]")

        lease_ctx = (
            self._governor.acquire_tier("hot", self.estimated_vram_mb)
            if self._governor is not None
            else nullcontext()
        )
        all_results: list[list[OpenVocabDetection]] = []
        try:
            with lease_ctx, self._lock:
                self.load()
                import torch
                from PIL import Image

                use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
                if use_cuda:
                    torch.cuda.reset_peak_memory_stats(self.device)

                post_fn = self._post_fn
                has_text_labels = self._post_has_text_labels
                if post_fn is None:
                    post_fn = getattr(
                        self._processor, "post_process_grounded_object_detection", None
                    )
                    if post_fn is None:
                        post_fn = self._processor.post_process_object_detection
                    has_text_labels = "text_labels" in inspect.signature(post_fn).parameters
                    self._post_fn = post_fn
                    self._post_has_text_labels = has_text_labels

                has_class_head = (
                    hasattr(self._model, "owlv2")
                    and hasattr(self._model.owlv2, "get_text_features")
                    and hasattr(self._model, "class_predictor")
                )
                supports_decoupled = has_class_head and (
                    self._vision_runner is not None
                    or (
                        hasattr(self._model, "image_embedder")
                        and hasattr(self._model, "box_predictor")
                    )
                )
                output_cls: Any = None
                if supports_decoupled:
                    try:
                        from transformers.models.owlv2.modeling_owlv2 import (
                            Owlv2ObjectDetectionOutput,
                        )

                        output_cls = Owlv2ObjectDetectionOutput
                    except ImportError:
                        output_cls = _Owlv2DetectionOutputsFallback

                max_bs = self._max_supported_batch_size() if supports_decoupled else 1
                with torch.inference_mode():
                    if supports_decoupled and len(frames_bgr) > 1 and max_bs > 1:
                        for start in range(0, len(frames_bgr), max_bs):
                            chunk_frames = frames_bgr[start : start + max_bs]
                            if len(chunk_frames) == 1:
                                all_results.append(
                                    self._infer_one_locked(
                                        chunk_frames[0],
                                        valid_prompts,
                                        score_threshold=score_threshold,
                                        supports_decoupled=supports_decoupled,
                                        output_cls=output_cls,
                                        post_fn=post_fn,
                                        has_text_labels=has_text_labels,
                                        torch_mod=torch,
                                        pil_image_cls=Image,
                                    )
                                )
                            else:
                                all_results.extend(
                                    self._infer_batch_locked(
                                        chunk_frames,
                                        valid_prompts,
                                        score_threshold=score_threshold,
                                        output_cls=output_cls,
                                        post_fn=post_fn,
                                        has_text_labels=has_text_labels,
                                        torch_mod=torch,
                                        pil_image_cls=Image,
                                    )
                                )
                    else:
                        for frame in frames_bgr:
                            all_results.append(
                                self._infer_one_locked(
                                    frame,
                                    valid_prompts,
                                    score_threshold=score_threshold,
                                    supports_decoupled=supports_decoupled,
                                    output_cls=output_cls,
                                    post_fn=post_fn,
                                    has_text_labels=has_text_labels,
                                    torch_mod=torch,
                                    pil_image_cls=Image,
                                )
                            )
                if use_cuda:
                    self._last_peak_vram_mb = float(
                        torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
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
                raise ov_error("CV_VRAM_002", f"CUDA OOM in OWLv2: {exc}") from exc
            raise ov_error("CV_GROUND_002", f"OWLv2 inference failed: {exc}") from exc
        return all_results

    def score_vocabulary(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return every predicted box and its sigmoid score for every prompt, for evaluation.

        Unlike `ground()` there is no score threshold, argmax over a prompt chunk, NMS or
        detection cap, so the result does not depend on `max_prompts_per_call`. Text
        embeddings come from the per-chunk cache and are reused across images.

        Returns `(boxes_xyxy, scores)` with shapes `(P, 4)` in pixels and `(P, len(prompts))`.
        """
        valid_prompts = self._validate_inputs(prompts, 0.0)
        if len(valid_prompts) != len(prompts):
            raise ov_error("CV_GROUND_003", "prompts must contain non-blank strings only")
        _validate_owlv2_bgr_frame(frame_bgr, label="frame_bgr")
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])

        lease_ctx = (
            self._governor.acquire_tier("hot", self.estimated_vram_mb)
            if self._governor is not None
            else nullcontext()
        )
        with lease_ctx, self._lock:
            self.load()
            import torch

            use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(self.device)
            score_chunks: list[np.ndarray] = []
            with torch.inference_mode():
                pv_gpu_pre: Any = None
                pv_np: np.ndarray | None = None
                if use_cuda:
                    pv_gpu_pre = _preprocess_owlv2_bgr_to_cuda_tensor(
                        frame_bgr,
                        self._vision_input_hw((h, w)),
                        device=self.device,
                        torch_mod=torch,
                    )
                else:
                    pv_np = _preprocess_owlv2_bgr_to_nchw(frame_bgr, self._extract_target_hw())
                image_feats, pred_boxes = self._run_vision_tensor_locked(
                    pv_gpu_pre=pv_gpu_pre,
                    pv_np=pv_np,
                    pv_tensor=None,
                    torch_mod=torch,
                    expected_batch=1,
                )
                for start in range(0, len(valid_prompts), self.max_prompts_per_call):
                    chunk = valid_prompts[start : start + self.max_prompts_per_call]
                    query_embeds, query_mask = self._get_cached_text_features(chunk)
                    logits, _ = self._model.class_predictor(image_feats, query_embeds, query_mask)
                    score_chunks.append(torch.sigmoid(logits[0].float()).cpu().numpy())
                cxcywh = pred_boxes[0].float().cpu().numpy()
            if use_cuda:
                self._last_peak_vram_mb = float(
                    torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
                )

        # OWLv2 pads bottom/right to a square, so normalised boxes scale by the longer side.
        side = float(max(h, w))
        half = 0.5 * cxcywh[:, 2:]
        xyxy = np.concatenate([cxcywh[:, :2] - half, cxcywh[:, :2] + half], axis=1) * side
        xyxy[:, 0::2] = np.clip(xyxy[:, 0::2], 0.0, float(w))
        xyxy[:, 1::2] = np.clip(xyxy[:, 1::2], 0.0, float(h))
        return xyxy.astype(np.float32), np.concatenate(score_chunks, axis=1)

    def competition_text(self, vocabularies: dict[str, Sequence[str]]) -> dict[str, np.ndarray]:
        """Unit text embeddings of the distractor pool (`bank_unit`) and of each vocabulary
        (`unit_<key>`), for offline replay of vocabulary competition."""
        with self._lock:
            self.load()
            import torch

            with torch.inference_mode():
                self._ensure_distractors(torch)
                out: dict[str, np.ndarray] = {}
                assert self._distractor_unit is not None
                out["bank_unit"] = self._distractor_unit
                for key, prompts in vocabularies.items():
                    emb, _ = self._get_cached_text_features(list(prompts))
                    unit = emb.reshape(-1, emb.shape[-1]).float()
                    unit = unit / unit.norm(dim=-1, keepdim=True)
                    out[f"unit_{key}"] = unit.cpu().numpy()
            return out

    def competition_patches(
        self,
        frame_bgr: np.ndarray,
        vocabularies: dict[str, Sequence[str]],
        *,
        floor: float,
    ) -> dict[str, np.ndarray]:
        """Raw class-head output of one frame for offline replay of vocabulary competition.

        Returns the patches whose best score over any vocabulary is above `floor`: `box` (pixels,
        as the post-processor scales them), `obj`, `l_<key>` (logits for each vocabulary's
        prompts) and `ld` (logits against the whole distractor pool, none excluded). All come
        from the model's own class head over the full patch grid, in the adapter's dtype.
        """
        from transformers.models.owlv2.image_processing_owlv2 import (
            _scale_boxes,
            center_to_corners_format,
        )

        _validate_owlv2_bgr_frame(frame_bgr)
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        with self._lock:
            self.load()
            import torch

            with torch.inference_mode():
                self._ensure_distractors(torch)
                pv = _preprocess_owlv2_bgr_to_cuda_tensor(
                    frame_bgr,
                    self._vision_input_hw((h, w)),
                    device=self.device,
                    torch_mod=torch,
                )
                feats, pbox = self._run_vision_tensor_locked(
                    pv_gpu_pre=pv, pv_np=None, pv_tensor=None, torch_mod=torch, expected_batch=1
                )
                logits = {
                    key: self._model.class_predictor(
                        feats, *self._get_cached_text_features(list(prompts))
                    )[0][0].float()
                    for key, prompts in vocabularies.items()
                }
                floor_logit = float(np.log(floor / (1.0 - floor)))
                keep = torch.zeros(feats.shape[1], dtype=torch.bool, device=feats.device)
                for lg in logits.values():
                    keep |= lg.max(-1).values > floor_logit
                rows = keep.nonzero().squeeze(-1)
                everything = torch.ones(
                    self._distractor_embeds.shape[:2], dtype=torch.bool, device=feats.device
                )
                ld = self._model.class_predictor(feats, self._distractor_embeds, everything)[0][0]
                objectness = torch.sigmoid(self._model.objectness_predictor(feats).float())
                boxes = _scale_boxes(
                    center_to_corners_format(pbox),
                    torch.tensor([[h, w]], device=feats.device),
                )[0]
                out = {
                    "box": boxes[rows].float().cpu().numpy(),
                    "obj": objectness[0].reshape(-1)[rows].cpu().numpy(),
                    "ld": ld.float()[rows].cpu().numpy(),
                }
                for key, lg in logits.items():
                    out[f"l_{key}"] = lg[rows].cpu().numpy()
                return out

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        """Run open-vocabulary detection across chunked prompt batches."""
        return self.ground_batch([frame_bgr], prompts, score_threshold=score_threshold)[0]


def export_owlv2_vision_onnx(
    onnx_path: Path | str,
    *,
    model_id: str = DEFAULT_OWLV2_MODEL,
    opset: int = 17,
    device: str = "cpu",
    imgsz_hw: tuple[int, int] = (960, 960),
    max_batch_size: int = 1,
) -> Path:
    """Export OWLv2 image_embedder + box_predictor to single-file ONNX with sidecar metadata."""
    if (
        len(imgsz_hw) != 2
        or isinstance(imgsz_hw[0], bool)
        or isinstance(imgsz_hw[1], bool)
        or not isinstance(imgsz_hw[0], int)
        or not isinstance(imgsz_hw[1], int)
        or imgsz_hw[0] <= 0
        or imgsz_hw[1] <= 0
    ):
        raise ValueError(f"imgsz_hw must be positive int (H, W), got {imgsz_hw!r}")
    if isinstance(opset, bool) or not isinstance(opset, int) or opset < 11:
        raise ValueError(f"opset must be integer >= 11, got {opset!r}")
    if (
        isinstance(max_batch_size, bool)
        or not isinstance(max_batch_size, int)
        or max_batch_size < 1
    ):
        raise ValueError(f"max_batch_size must be strict int >= 1, got {max_batch_size!r}")

    import onnx
    import torch
    import torch.nn as nn
    from transformers import AutoModelForZeroShotObjectDetection

    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"

    try:
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, local_files_only=True)
    except OSError:
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
    model = model.to(target_device).float().eval()

    has_interp = (
        hasattr(model, "image_embedder")
        and "interpolate_pos_encoding" in inspect.signature(model.image_embedder).parameters
    )
    expected_sz = getattr(
        getattr(getattr(model, "config", None), "vision_config", None),
        "image_size",
        None,
    )
    use_interp = isinstance(expected_sz, int) and (
        imgsz_hw[0] != expected_sz or imgsz_hw[1] != expected_sz
    )

    class _Owlv2VisionBoxWrapper(nn.Module):  # type: ignore[misc]
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            img_out = (
                self.inner.image_embedder(
                    pixel_values=pixel_values,
                    interpolate_pos_encoding=use_interp,
                )
                if has_interp
                else self.inner.image_embedder(pixel_values=pixel_values)
            )
            feature_map = img_out[0] if isinstance(img_out, tuple) else img_out
            batch_size, nh, nw, hidden_dim = feature_map.shape
            image_feats = torch.reshape(feature_map, (batch_size, nh * nw, hidden_dim))
            pred_boxes = self.inner.box_predictor(image_feats, feature_map, use_interp)
            return image_feats, pred_boxes

    wrapper = _Owlv2VisionBoxWrapper(model).eval()
    try:
        dummy = torch.randn(
            1, 3, imgsz_hw[0], imgsz_hw[1], device=target_device, dtype=torch.float32
        )

        dynamic_axes: dict[str, dict[int, str]] | None = None
        if max_batch_size > 1:
            dynamic_axes = {
                "pixel_values": {0: "batch"},
                "image_feats": {0: "batch"},
                "pred_boxes": {0: "batch"},
            }

        with torch.inference_mode():
            torch.onnx.export(
                wrapper,
                (dummy,),
                str(out_path),
                input_names=["pixel_values"],
                output_names=["image_feats", "pred_boxes"],
                dynamic_axes=dynamic_axes,
                opset_version=int(opset),
                do_constant_folding=True,
                dynamo=False,
            )

        loaded_model = onnx.load_model(str(out_path), load_external_data=True)
        onnx.save_model(loaded_model, str(out_path), save_as_external_data=False)
        for ext_file in out_path.parent.glob(f"{out_path.name}.data*"):
            ext_file.unlink(missing_ok=True)
        extra_data = out_path.with_suffix(out_path.suffix + ".data")
        if extra_data.is_file():
            extra_data.unlink()

        vision_params = (
            sum(p.numel() for p in model.owlv2.vision_model.parameters())
            if hasattr(model, "owlv2") and hasattr(model.owlv2, "vision_model")
            else sum(p.numel() for p in model.parameters())
        )
    finally:
        del wrapper, model
        gc.collect()
        if target_device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = build_sidecar_meta(
        precision="fp32",
        onnx_sha256=sha256_file(out_path),
        param_count=int(vision_params),
        imgsz_hw=imgsz_hw,
        input_name="pixel_values",
        output_names=("image_feats", "pred_boxes"),
        input_shapes={
            "min": (1, 3, imgsz_hw[0], imgsz_hw[1]),
            "opt": (min(4, max_batch_size), 3, imgsz_hw[0], imgsz_hw[1]),
            "max": (max_batch_size, 3, imgsz_hw[0], imgsz_hw[1]),
        },
    )
    write_sidecar_meta(out_path, meta)
    return out_path


def build_owlv2_trt_engine(
    onnx_path: Path | str,
    engine_path: Path | str,
    *,
    max_batch_size: int = 4,
    imgsz_hw: tuple[int, int] = (960, 960),
    workspace_mb: int = 2048,
    fp16: bool = True,
) -> Path:
    """Compile dynamic B=1..max_batch_size TensorRT engine from exported OWLv2 ONNX."""
    if (
        len(imgsz_hw) != 2
        or isinstance(imgsz_hw[0], bool)
        or isinstance(imgsz_hw[1], bool)
        or not isinstance(imgsz_hw[0], int)
        or not isinstance(imgsz_hw[1], int)
        or imgsz_hw[0] <= 0
        or imgsz_hw[1] <= 0
    ):
        raise ValueError(f"imgsz_hw must be positive int (H, W), got {imgsz_hw!r}")
    if (
        isinstance(max_batch_size, bool)
        or not isinstance(max_batch_size, int)
        or max_batch_size < 1
    ):
        raise ValueError(f"max_batch_size must be strict int >= 1, got {max_batch_size!r}")
    if isinstance(workspace_mb, bool) or not isinstance(workspace_mb, int) or workspace_mb < 1:
        raise ValueError(f"workspace_mb must be strict int >= 1, got {workspace_mb!r}")
    src_onnx = Path(onnx_path)
    dst_engine = Path(engine_path)
    if not src_onnx.is_file():
        raise ov_error("CV_MODEL_001", f"Missing OWLv2 ONNX file: {src_onnx}")

    import tensorrt as trt
    import torch

    try:
        from cv_edge_sdk.inference.trt import get_trt_logger

        logger = get_trt_logger()
    except ImportError:
        logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(src_onnx)):
        msgs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise ov_error("CV_MODEL_002", f"TRT ONNX parse failed for {src_onnx}: {msgs}")

    h, w = int(imgsz_hw[0]), int(imgsz_hw[1])
    if network.num_inputs < 1:
        raise ov_error("CV_MODEL_002", f"TRT network parsed from {src_onnx} has 0 inputs")
    in0 = network.get_input(0)
    in0_shape = tuple(int(d) for d in in0.shape)
    if len(in0_shape) != 4 or in0_shape[2] not in (-1, h) or in0_shape[3] not in (-1, w):
        raise ov_error(
            "CV_MODEL_002",
            f"ONNX input shape {in0_shape} incompatible with imgsz_hw=({h}, {w})",
        )
    if max_batch_size > 1 and in0_shape[0] != -1:
        raise ov_error(
            "CV_MODEL_002",
            f"max_batch_size={max_batch_size} > 1 requires dynamic batch ONNX input "
            f"(dim0 == -1), got {in0_shape}",
        )

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_mb) * 1024 * 1024)
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    opt_b = min(4, max_batch_size)
    profile = builder.create_optimization_profile()
    profile.set_shape(str(in0.name), (1, 3, h, w), (opt_b, 3, h, w), (max_batch_size, 3, h, w))
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise ov_error("CV_MODEL_002", f"TensorRT build failed for {src_onnx}")

    dst_engine.parent.mkdir(parents=True, exist_ok=True)
    dst_engine.write_bytes(bytes(serialized))

    cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    param_count = 89_599_492
    with suppress(Exception):
        onnx_meta = read_sidecar_meta(src_onnx)
        if isinstance(onnx_meta, dict) and onnx_meta.get("param_count"):
            param_count = int(onnx_meta["param_count"])

    meta = build_sidecar_meta(
        precision="fp16" if (fp16 and builder.platform_has_fast_fp16) else "fp32",
        engine_sha256=sha256_file(dst_engine),
        onnx_sha256=sha256_file(src_onnx),
        param_count=param_count,
        imgsz_hw=(h, w),
        input_name=str(in0.name),
        output_names=("image_feats", "pred_boxes"),
        input_shapes={
            "min": (1, 3, h, w),
            "opt": (opt_b, 3, h, w),
            "max": (max_batch_size, 3, h, w),
        },
        sm_capability=f"sm_{cc[0]}{cc[1]}",
        trt_version=str(trt.__version__),
    )
    write_sidecar_meta(dst_engine, meta)
    return dst_engine


class CudaProbe:
    """Device timing helpers for the benchmarks in `eval/`, which may not import torch."""

    def __init__(self, device: str = "cuda:0") -> None:
        import torch

        self._torch = torch
        self.device = device
        self.device_name = str(torch.cuda.get_device_name(device))
        self.torch_version = str(torch.__version__)

    def synchronize(self) -> None:
        self._torch.cuda.synchronize(self.device)

    def reset_peak_memory(self) -> None:
        self._torch.cuda.reset_peak_memory_stats(self.device)

    def peak_memory_mb(self) -> float:
        return float(self._torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0))

    def used_device_memory_mb(self) -> float:
        """Device-wide memory in use, which includes TensorRT allocations torch cannot see."""
        free, total = self._torch.cuda.mem_get_info(self.device)
        return float((total - free) / (1024.0 * 1024.0))

    def with_open_capture(self, fn: Callable[[], Any]) -> dict[str, Any]:
        """Run `fn` while another thread holds a `thread_local` CUDA-graph capture open.

        Reports whether that thread's capture completed and replayed correctly, and what either
        side raised. A broken capture can leave torch unusable, so call this once per process.
        """
        torch = self._torch
        opened, release = threading.Event(), threading.Event()
        report: dict[str, Any] = {
            "other_thread_capture_survived": False,
            "other_thread_error": None,
            "calling_thread_error": None,
        }

        def capture() -> None:
            try:
                stream = torch.cuda.Stream(device=self.device)
                ones = torch.ones((256, 256), device=self.device)
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        _ = ones @ ones
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                    product = ones @ ones
                    opened.set()
                    release.wait(timeout=120.0)
                    product = product + 1.0
                graph.replay()
                stream.synchronize()
                report["other_thread_capture_survived"] = bool((product == 257.0).all().item())
            except Exception as exc:
                report["other_thread_error"] = repr(exc)[:400]
            finally:
                opened.set()

        thread = threading.Thread(target=capture)
        thread.start()
        opened.wait(timeout=120.0)
        try:
            fn()
        except Exception as exc:
            report["calling_thread_error"] = repr(exc)[:400]
        finally:
            release.set()
            thread.join()
        return report

    def upload(self, array: np.ndarray) -> None:
        self._torch.from_numpy(array).to(self.device)

    def implicit_sync_count(self, fn: Callable[[], Any]) -> int:
        """Number of torch operations in `fn` that block the host on the device."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self._torch.cuda.set_sync_debug_mode("warn")
            try:
                fn()
            finally:
                self._torch.cuda.set_sync_debug_mode("default")
        return sum("synchroniz" in str(w.message).lower() for w in caught)

    def engine_execute_ms(
        self,
        runner: Any,
        input_shape: tuple[int, ...],
        *,
        iters: int = 100,
        warmup: int = 10,
    ) -> list[float]:
        """GPU time of `execute_async_v3` alone on a random input, from CUDA events."""
        torch = self._torch
        with runner._lock:
            stream = torch.cuda.Stream(device=self.device)
            ctx = runner._context
            name_in = runner.input_names[0]
            pixels = torch.randn(*input_shape, device=self.device)
            ctx.set_input_shape(name_in, input_shape)
            ctx.set_tensor_address(name_in, pixels.data_ptr())
            outputs = {
                name: torch.empty(
                    tuple(ctx.get_tensor_shape(name)),
                    dtype=runner._output_dtypes[name],
                    device=self.device,
                )
                for name in runner.output_names
            }
            for name, tensor in outputs.items():
                ctx.set_tensor_address(name, tensor.data_ptr())
            torch.cuda.synchronize(self.device)
            times: list[float] = []
            for i in range(iters + warmup):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(stream):
                    start.record()
                    ctx.execute_async_v3(stream.cuda_stream)
                    end.record()
                stream.synchronize()
                if i >= warmup:
                    times.append(float(start.elapsed_time(end)))
            runner._last_input_shapes.clear()
        return times


def open_owlv2_vision_runner(engine_path: Path | str) -> BaseMultiTensorRunner:
    """Open a TensorRT vision engine for `Owlv2Adapter(vision_runner=...)`."""
    from ov_analytics.runtime import TrtMultiTensorRunner

    return TrtMultiTensorRunner(Path(engine_path), backend_name="trt_fp16", strict_meta=True)


_OWLV2_PATCH_PX = 16
_OWLV2_GRID_SIDE = 60


def owlv2_rect_rows(
    frame_hw: tuple[int, int],
    *,
    margin_rows: int,
    min_rows: int,
    max_rows: int = _OWLV2_GRID_SIDE,
) -> int:
    """Patch rows a frame needs on a variable-height engine.

    OWLv2 pads the bottom of a landscape frame with gray up to a square. This is the number of
    patch rows that hold image pixels, plus `margin_rows` rows of that padding.
    """
    h, w = frame_hw
    if h >= w:
        return max_rows
    side_px = _OWLV2_GRID_SIDE * _OWLV2_PATCH_PX
    content_px = max(1, int(round(h * side_px / w)))
    rows = -(-content_px // _OWLV2_PATCH_PX) + int(margin_rows)
    return max(min_rows, min(max_rows, rows))


def export_owlv2_rect_vision_onnx(
    onnx_path: Path | str,
    *,
    model_id: str = DEFAULT_OWLV2_MODEL,
    opset: int = 17,
    device: str = "cpu",
    min_rows: int = 16,
) -> Path:
    """Export OWLv2 vision + box head with a variable number of patch rows.

    Input is `(1, 3, 16 * rows, 960)`. Position embeddings and box biases are the first `rows`
    rows of the 60x60 grid the checkpoint was trained on, so box outputs stay normalised to the
    full square and need no other post-processing. At 60 rows this is the square model.
    """
    if not 1 <= min_rows <= _OWLV2_GRID_SIDE:
        raise ValueError(f"min_rows must be in [1, {_OWLV2_GRID_SIDE}], got {min_rows!r}")

    import onnx
    import torch
    import torch.nn as nn
    from transformers import AutoModelForZeroShotObjectDetection

    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    try:
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, local_files_only=True)
    except OSError:
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
    model = model.to(target_device).float().eval()

    class _Owlv2RectVisionBoxWrapper(nn.Module):  # type: ignore[misc]
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, pixel_values: Any) -> tuple[Any, Any]:
            vision = self.inner.owlv2.vision_model
            emb = vision.embeddings
            patches = emb.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
            tokens = patches.shape[1]
            cls = emb.class_embedding.expand(patches.shape[0], 1, -1)
            hidden = torch.cat([cls, patches], dim=1)
            hidden = hidden + emb.position_embedding.weight[: tokens + 1].unsqueeze(0)
            encoded = vision.encoder(inputs_embeds=vision.pre_layernorm(hidden))[0]
            embeds = vision.post_layernorm(encoded)
            feats = self.inner.layer_norm(embeds[:, 1:, :] * embeds[:, :1, :])
            boxes = torch.sigmoid(self.inner.box_head(feats) + self.inner.box_bias[:tokens])
            return feats, boxes

    wrapper = _Owlv2RectVisionBoxWrapper(model).eval()
    side_px = _OWLV2_GRID_SIDE * _OWLV2_PATCH_PX
    try:
        dummy = torch.randn(1, 3, 34 * _OWLV2_PATCH_PX, side_px, device=target_device)
        with torch.inference_mode():
            torch.onnx.export(
                wrapper,
                (dummy,),
                str(out_path),
                input_names=["pixel_values"],
                output_names=["image_feats", "pred_boxes"],
                dynamic_axes={
                    "pixel_values": {2: "height"},
                    "image_feats": {1: "tokens"},
                    "pred_boxes": {1: "tokens"},
                },
                opset_version=int(opset),
                do_constant_folding=True,
                dynamo=False,
            )
        loaded_model = onnx.load_model(str(out_path), load_external_data=True)
        onnx.save_model(loaded_model, str(out_path), save_as_external_data=False)
        for ext_file in out_path.parent.glob(f"{out_path.name}.data*"):
            ext_file.unlink(missing_ok=True)
        vision_params = sum(p.numel() for p in model.owlv2.vision_model.parameters())
    finally:
        del wrapper, model
        gc.collect()
        if target_device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = build_sidecar_meta(
        precision="fp32",
        onnx_sha256=sha256_file(out_path),
        param_count=int(vision_params),
        imgsz_hw=(side_px, side_px),
        input_name="pixel_values",
        output_names=("image_feats", "pred_boxes"),
        input_shapes={
            "min": (1, 3, min_rows * _OWLV2_PATCH_PX, side_px),
            "opt": (1, 3, 34 * _OWLV2_PATCH_PX, side_px),
            "max": (1, 3, side_px, side_px),
        },
    )
    meta["owlv2_rect"] = {"min_rows": int(min_rows), "max_rows": _OWLV2_GRID_SIDE}
    write_sidecar_meta(out_path, meta)
    return out_path


def build_owlv2_rect_trt_engine(
    onnx_path: Path | str,
    engine_path: Path | str,
    *,
    opt_rows: int = 34,
    workspace_mb: int = 2048,
    quantization: Literal["none", "int8", "fp8"] = "none",
) -> Path:
    """Compile a variable-height engine from `export_owlv2_rect_vision_onnx` output.

    FP16, plus INT8 or FP8 kernels where the graph has Q/DQ nodes for them when `quantization`
    matches what `quantize_owlv2_mlp_onnx` was called with.
    """
    src_onnx = Path(onnx_path)
    dst_engine = Path(engine_path)
    if not src_onnx.is_file():
        raise ov_error("CV_MODEL_001", f"Missing OWLv2 ONNX file: {src_onnx}")
    onnx_meta = read_sidecar_meta(src_onnx)
    rect = onnx_meta.get("owlv2_rect") if isinstance(onnx_meta, dict) else None
    if not isinstance(rect, dict):
        raise ov_error("CV_MODEL_002", f"{src_onnx} is not a variable-height OWLv2 export")
    min_rows, max_rows = int(rect["min_rows"]), int(rect["max_rows"])
    if not min_rows <= opt_rows <= max_rows:
        raise ValueError(f"opt_rows must be in [{min_rows}, {max_rows}], got {opt_rows!r}")

    import tensorrt as trt
    import torch
    from cv_edge_sdk.inference.trt import get_trt_logger

    logger = get_trt_logger()
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(src_onnx)):
        msgs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise ov_error("CV_MODEL_002", f"TRT ONNX parse failed for {src_onnx}: {msgs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_mb) * 1024 * 1024)
    config.set_flag(trt.BuilderFlag.FP16)
    if quantization == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
    elif quantization == "fp8":
        config.set_flag(trt.BuilderFlag.FP8)
    side_px = _OWLV2_GRID_SIDE * _OWLV2_PATCH_PX
    shapes = [(1, 3, rows * _OWLV2_PATCH_PX, side_px) for rows in (min_rows, opt_rows, max_rows)]
    profile = builder.create_optimization_profile()
    profile.set_shape("pixel_values", *shapes)
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise ov_error("CV_MODEL_002", f"TensorRT build failed for {src_onnx}")
    dst_engine.parent.mkdir(parents=True, exist_ok=True)
    dst_engine.write_bytes(bytes(serialized))

    cc = torch.cuda.get_device_capability(0)
    meta = build_sidecar_meta(
        precision="fp16" if quantization == "none" else quantization,
        engine_sha256=sha256_file(dst_engine),
        onnx_sha256=sha256_file(src_onnx),
        param_count=int(onnx_meta.get("param_count") or 0),
        imgsz_hw=(side_px, side_px),
        input_name="pixel_values",
        output_names=("image_feats", "pred_boxes"),
        input_shapes={"min": shapes[0], "opt": shapes[1], "max": shapes[2]},
        sm_capability=f"sm_{cc[0]}{cc[1]}",
        trt_version=str(trt.__version__),
    )
    meta["owlv2_rect"] = {"min_rows": min_rows, "max_rows": max_rows}
    write_sidecar_meta(dst_engine, meta)
    return dst_engine


def quantize_owlv2_mlp_onnx(
    src_onnx: Path | str,
    dst_onnx: Path | str,
    *,
    precision: Literal["int8", "fp8"],
    calibration_frames_bgr: Sequence[np.ndarray],
) -> Path:
    """Insert Q/DQ nodes around the 24 MLP matmuls of a variable-height OWLv2 export.

    Activations are quantised per tensor with the largest 99.99th percentile of their magnitude
    over the calibration frames. Weights are quantised per output channel for INT8 and per tensor
    for FP8. Attention, the patch embedding and the box head stay in floating point.
    """
    if precision not in ("int8", "fp8"):
        raise ValueError(f"precision must be 'int8' or 'fp8', got {precision!r}")
    if not calibration_frames_bgr:
        raise ValueError("calibration_frames_bgr must not be empty")

    import onnx
    import onnxruntime as ort
    import torch
    from onnx import TensorProto, helper, numpy_helper

    meta = dict(read_sidecar_meta(Path(src_onnx)))
    model = onnx.load_model(str(src_onnx))
    graph = model.graph
    weights = {init.name: init for init in graph.initializer}
    targets = [
        node
        for node in graph.node
        if node.op_type == "MatMul"
        and node.input[1] in weights
        and tuple(weights[node.input[1]].dims) in {(768, 3072), (3072, 768)}
    ]
    if not targets:
        raise ov_error("CV_MODEL_002", f"No OWLv2 MLP matmuls found in {src_onnx}")

    activations = sorted({node.input[0] for node in targets})
    probe = onnx.load_model(str(src_onnx))
    probe.graph.output.extend(
        helper.make_tensor_value_info(name, TensorProto.FLOAT, None) for name in activations
    )
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level = 3
    session = ort.InferenceSession(
        probe.SerializeToString(),
        options,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    amax = dict.fromkeys(activations, 0.0)
    for frame in calibration_frames_bgr:
        rows = owlv2_rect_rows(frame.shape[:2], margin_rows=0, min_rows=16)
        pixels = _preprocess_owlv2_bgr_to_cuda_tensor(
            frame, (rows * _OWLV2_PATCH_PX, 960), device="cpu", torch_mod=torch
        ).numpy()
        values = session.run(activations, {"pixel_values": pixels})
        for name, value in zip(activations, values, strict=True):
            amax[name] = max(amax[name], float(np.percentile(np.abs(value), 99.99)))
    del session, probe

    int8 = precision == "int8"
    qmax = 127.0 if int8 else 448.0
    zero_type = TensorProto.INT8 if int8 else TensorProto.FLOAT8E4M3FN
    pending: dict[str, Any] = {}

    def qdq(source: str, scale: np.ndarray, tag: str, axis: int | None = None) -> str:
        shape, count = list(scale.shape), int(scale.size)
        flat = scale.reshape(-1).astype(np.float32).tolist()
        zeros = (
            helper.make_tensor(f"{tag}_zero", zero_type, shape, [0] * count)
            if int8
            else helper.make_tensor(f"{tag}_zero", zero_type, shape, bytes(count), raw=True)
        )
        graph.initializer.extend(
            [helper.make_tensor(f"{tag}_scale", TensorProto.FLOAT, shape, flat), zeros]
        )
        extra: dict[str, Any] = {} if axis is None else {"axis": axis}
        params = [f"{tag}_scale", f"{tag}_zero"]
        quant = helper.make_node("QuantizeLinear", [source, *params], [f"{tag}_q"], **extra)
        dequant = helper.make_node(
            "DequantizeLinear", [f"{tag}_q", *params], [f"{tag}_dq"], **extra
        )
        pending[f"{tag}_q"] = quant
        pending[f"{tag}_dq"] = dequant
        return f"{tag}_dq"

    for idx, node in enumerate(targets):
        weight = numpy_helper.to_array(weights[node.input[1]])
        act_scale = np.asarray(amax[node.input[0]] / qmax)
        node.input[0] = qdq(node.input[0], act_scale, f"mlp{idx}_act")
        node.input[1] = (
            qdq(node.input[1], np.abs(weight).max(axis=0) / qmax, f"mlp{idx}_weight", axis=1)
            if int8
            else qdq(node.input[1], np.asarray(np.abs(weight).max() / qmax), f"mlp{idx}_weight")
        )

    ordered: list[Any] = []

    def emit(tensor: str) -> None:
        node = pending.pop(tensor, None)
        if node is None:
            return
        for source in node.input:
            emit(source)
        ordered.append(node)

    for node in list(graph.node):
        for source in node.input:
            emit(source)
        ordered.append(node)
    del graph.node[:]
    graph.node.extend(ordered)
    if not int8:
        for opset in model.opset_import:
            if opset.domain in ("", "ai.onnx"):
                opset.version = 19
        model.ir_version = max(model.ir_version, 9)

    out_path = Path(dst_onnx)
    onnx.save_model(model, str(out_path))
    meta["precision"] = precision
    meta["onnx_sha256"] = sha256_file(out_path)
    write_sidecar_meta(out_path, meta)
    return out_path
