"""Apache-2.0 SAM 2.1 Hiera-Tiny streaming video mask tracker with BoundedMemoryBankPolicy."""

from __future__ import annotations

import gc
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.adapters.protocols import BaseOpenVocabGrounder
from ov_analytics.errors import ov_error
from ov_analytics.masks.memory_policy import BoundedMemoryBankPolicy
from ov_analytics.masks.rle import encode_mask_rle
from ov_analytics.runtime.vram_governor import VramBudgetGovernor
from ov_analytics.schemas import (
    BoxPromptSpec,
    PointPromptSpec,
    PromptSpec,
    TextPromptSpec,
    TrackMaskRecord,
)

DEFAULT_SAM2_MODEL = "facebook/sam2.1-hiera-tiny"
_logger = logging.getLogger(__name__)


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def _validate_non_bool_int(val: Any, name: str, *, non_negative: bool = False) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ov_error("CV_MASK_001", f"{name} must be int (not bool), got {type(val).__name__}")
    if non_negative and val < 0:
        raise ov_error("CV_MASK_001", f"{name} must be >= 0, got {val}")
    return val


def _validate_frame_bgr(frame_bgr: np.ndarray) -> tuple[int, int]:
    if (
        frame_bgr.ndim != 3
        or frame_bgr.shape[0] <= 0
        or frame_bgr.shape[1] <= 0
        or frame_bgr.shape[2] != 3
        or frame_bgr.dtype != np.uint8
    ):
        raise ov_error(
            "CV_MASK_001",
            f"Invalid frame_bgr (expected HxWx3 uint8): "
            f"shape={frame_bgr.shape}, dtype={frame_bgr.dtype}",
        )
    return int(frame_bgr.shape[0]), int(frame_bgr.shape[1])


def _tight_bbox_from_mask(mask_u8: np.ndarray) -> tuple[float, float, float, float] | None:
    ys, xs = np.nonzero(mask_u8)
    if ys.size == 0 or xs.size == 0:
        return None
    x1 = float(int(xs.min()))
    y1 = float(int(ys.min()))
    x2 = float(int(xs.max()) + 1)
    y2 = float(int(ys.max()) + 1)
    return (x1, y1, x2, y2)


def _evict_session_frames(
    session: Any,
    evicted_frames: tuple[int, ...],
    *,
    pinned_seeds: frozenset[int],
) -> None:
    """Explicitly purge evicted frame tensors and memory bank entries from Sam2VideoSession."""
    if not evicted_frames:
        return

    processed_frames = getattr(session, "processed_frames", None)
    output_dict_per_obj = getattr(session, "output_dict_per_obj", None)
    frames_tracked_per_obj = getattr(session, "frames_tracked_per_obj", None)
    point_inputs_per_obj = getattr(session, "point_inputs_per_obj", None)
    mask_inputs_per_obj = getattr(session, "mask_inputs_per_obj", None)

    for evict_idx in evicted_frames:
        if isinstance(processed_frames, dict):
            processed_frames.pop(evict_idx, None)
        if isinstance(output_dict_per_obj, dict):
            for obj_dict in output_dict_per_obj.values():
                if isinstance(obj_dict, dict):
                    non_cond = obj_dict.get("non_cond_frame_outputs")
                    if isinstance(non_cond, dict):
                        non_cond.pop(evict_idx, None)
                    if evict_idx not in pinned_seeds:
                        cond = obj_dict.get("cond_frame_outputs")
                        if isinstance(cond, dict):
                            cond.pop(evict_idx, None)
        for per_obj_map in (frames_tracked_per_obj, point_inputs_per_obj, mask_inputs_per_obj):
            if isinstance(per_obj_map, dict):
                for obj_frames in per_obj_map.values():
                    if isinstance(obj_frames, dict):
                        obj_frames.pop(evict_idx, None)


@dataclass(slots=True)
class _SessionState:
    session: Any
    policy: BoundedMemoryBankPolicy
    obj_ids: tuple[int, ...]
    labels: dict[int, str]
    last_frame_idx: int
    frame_hw: tuple[int, int]
    eviction_count: int = 0


class Sam2VideoTrackerAdapter:
    """Streaming video mask tracker wrapping facebook/sam2.1-hiera-tiny (Apache-2.0)."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_SAM2_MODEL,
        device: str = "cuda:0",
        estimated_vram_mb: int = 1600,
        max_pinned_seed_frames: int = 1,
        max_recent_frames: int = 6,
        max_total_entries: int = 8,
        pin_first_seed: bool = True,
        grounder: BaseOpenVocabGrounder | None = None,
        governor: VramBudgetGovernor | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.estimated_vram_mb = estimated_vram_mb
        self._max_pinned_seed_frames = max_pinned_seed_frames
        self._max_recent_frames = max_recent_frames
        self._max_total_entries = max_total_entries
        self._pin_first_seed = pin_first_seed
        # Eagerly validate BoundedMemoryBankPolicy configuration before any VRAM lease.
        BoundedMemoryBankPolicy(
            max_pinned_seed_frames=max_pinned_seed_frames,
            max_recent_frames=max_recent_frames,
            max_total_entries=max_total_entries,
            pin_first_seed=pin_first_seed,
        )
        self._grounder = grounder
        self._governor = governor

        self._processor: Any = None
        self._model: Any = None
        self._torch_dtype: Any = None
        self._last_peak_vram_mb: float | None = None
        self._sessions: dict[str, _SessionState] = {}

        if self._governor is not None:
            self._governor.register_shed_handler(
                "mask",
                self.unload,
                key=f"Sam2VideoTrackerAdapter:{id(self)}",
            )

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    @property
    def last_peak_vram_mb(self) -> float | None:
        return self._last_peak_vram_mb

    @property
    def active_session_ids(self) -> tuple[str, ...]:
        return tuple(self._sessions.keys())

    def session_memory_len(self, session_id: str) -> int:
        state = self._sessions.get(session_id)
        if state is None:
            return 0
        return len(state.policy)

    def load(self) -> None:
        """Lazily load SAM 2.1 weights and cast to BF16 on CUDA (FP32 on CPU)."""
        if self.is_loaded:
            return
        try:
            import torch
            from transformers import Sam2VideoModel, Sam2VideoProcessor

            use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
            target_device = self.device if use_cuda else "cpu"
            target_dtype = torch.bfloat16 if use_cuda else torch.float32
            self.device = target_device
            self._torch_dtype = target_dtype

            try:
                processor = Sam2VideoProcessor.from_pretrained(self.model_id, local_files_only=True)
                model = Sam2VideoModel.from_pretrained(self.model_id, local_files_only=True)
            except OSError:
                processor = Sam2VideoProcessor.from_pretrained(self.model_id)
                model = Sam2VideoModel.from_pretrained(self.model_id)

            model.to(device=target_device, dtype=target_dtype)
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
                "CV_MASK_001", f"Failed to load SAM 2.1 '{self.model_id}': {exc}"
            ) from exc

    def unload(self) -> None:
        """Clear active sessions, model weights, and CUDA cache.

        Note: If VramBudgetGovernor sheds tier "mask" while tracking is active,
        all active SAM 2.1 sessions are cleared. Calling ``propagate_frame`` next
        raises ``CV_MASK_001``, whereas ``track_mask`` will re-seed a fresh session
        on the next incoming frame using the caller's prompt.
        """
        cleared = len(self._sessions)
        if cleared:
            _logger.warning(
                "Sam2VideoTrackerAdapter.unload cleared %d active session(s)",
                cleared,
            )
        self._sessions.clear()
        self._model = None
        self._processor = None
        self._torch_dtype = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _resolve_prompts_before_mask_lease(
        self,
        frame_bgr: np.ndarray,
        prompts: Mapping[int, PromptSpec],
    ) -> tuple[dict[int, BoxPromptSpec | PointPromptSpec], dict[int, str]]:
        """Resolve TextPromptSpec via hot grounder BEFORE acquiring mask lease."""
        resolved: dict[int, BoxPromptSpec | PointPromptSpec] = {}
        labels: dict[int, str] = {}

        for obj_id, prompt in prompts.items():
            clean_id = _validate_non_bool_int(obj_id, "obj_id")
            if isinstance(prompt, TextPromptSpec):
                if self._grounder is None:
                    raise ov_error(
                        "CV_MASK_001",
                        "TextPromptSpec requires a grounder on Sam2VideoTrackerAdapter",
                    )
                dets = self._grounder.ground(frame_bgr, [prompt.text])
                if not dets:
                    raise ov_error(
                        "CV_MASK_001",
                        f"Grounder returned zero boxes for text prompt '{prompt.text}'",
                    )
                best = max(dets, key=lambda d: d.conf)
                resolved[clean_id] = BoxPromptSpec(xyxy=best.xyxy, label=prompt.text)
                labels[clean_id] = prompt.text
            elif isinstance(prompt, BoxPromptSpec):
                resolved[clean_id] = prompt
                labels[clean_id] = (
                    prompt.label.strip() if prompt.label and prompt.label.strip() else "object"
                )
            elif isinstance(prompt, PointPromptSpec):
                resolved[clean_id] = prompt
                labels[clean_id] = "object"
            else:
                raise ov_error("CV_MASK_001", f"Unsupported PromptSpec: {type(prompt).__name__}")
        return resolved, labels

    def _masks_to_records(
        self,
        logits: Any,
        *,
        obj_ids: tuple[int, ...],
        labels: Mapping[int, str],
        frame_idx: int,
        ts_ms: int,
        frame_hw: tuple[int, int],
    ) -> dict[int, TrackMaskRecord]:
        """Convert (num_objs, 1, H, W) mask logits to non-overlapping TrackMaskRecords."""
        h, w = frame_hw
        logits_np = np.asarray(logits.detach().float().cpu().numpy(), dtype=np.float32)
        if logits_np.ndim == 4:
            scores = logits_np[:, 0, :, :]
        elif logits_np.ndim == 3:
            scores = logits_np
        else:
            raise ov_error("CV_MASK_001", f"Unexpected SAM 2.1 mask shape: {logits_np.shape}")

        if scores.shape[0] != len(obj_ids):
            raise ov_error(
                "CV_MASK_001",
                f"Object count mismatch: logits={scores.shape[0]} vs obj_ids={len(obj_ids)}",
            )

        n_objs = len(obj_ids)
        if n_objs == 1:
            binary_masks = [(scores[0] > 0.0).astype(np.uint8)]
        else:
            # Resolve multi-object overlaps via argmax over positive logits (> 0.0).
            best_obj = np.argmax(scores, axis=0)
            best_val = np.max(scores, axis=0)
            valid_fg = best_val > 0.0
            binary_masks = [((best_obj == i) & valid_fg).astype(np.uint8) for i in range(n_objs)]

        records: dict[int, TrackMaskRecord] = {}
        for oid, mask_u8 in zip(obj_ids, binary_masks, strict=True):
            if mask_u8.shape != (h, w):
                raise ov_error("CV_MASK_002", f"Decoded mask shape {mask_u8.shape} != {(h, w)}")
            rle = encode_mask_rle(mask_u8)
            bbox = _tight_bbox_from_mask(mask_u8)
            records[oid] = TrackMaskRecord(
                track_id=oid,
                frame_idx=frame_idx,
                ts_ms=ts_ms,
                class_label=labels.get(oid, "object"),
                bbox_xyxy=bbox,
                mask_rle=rle,
            )
        return records

    def start_session(
        self,
        session_id: str,
        frame_bgr: np.ndarray,
        prompts: Mapping[int, PromptSpec],
        *,
        frame_idx: int = 0,
        ts_ms: int = 0,
    ) -> dict[int, TrackMaskRecord]:
        """Initialize a bounded streaming SAM 2.1 session on frame_idx."""
        if not session_id or not session_id.strip():
            raise ov_error("CV_MASK_001", "session_id must not be blank")
        if not prompts:
            raise ov_error("CV_MASK_001", "At least one object prompt is required")
        clean_fidx = _validate_non_bool_int(frame_idx, "frame_idx", non_negative=True)
        clean_ts = _validate_non_bool_int(ts_ms, "ts_ms", non_negative=True)
        h, w = _validate_frame_bgr(frame_bgr)

        resolved_prompts, labels = self._resolve_prompts_before_mask_lease(frame_bgr, prompts)

        from contextlib import nullcontext

        lease_ctx = (
            self._governor.acquire_tier("mask", self.estimated_vram_mb)
            if self._governor is not None
            else nullcontext()
        )
        try:
            with lease_ctx:
                self.load()
                import torch
                from PIL import Image

                use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
                if use_cuda:
                    torch.cuda.reset_peak_memory_stats(self.device)

                session = self._processor.init_video_session(
                    video=None,
                    inference_device=self.device,
                    inference_state_device=self.device,
                    video_storage_device=self.device,
                    max_vision_features_cache_size=1,
                    dtype=self._torch_dtype,
                )

                obj_ids = tuple(resolved_prompts.keys())
                box_ids = [
                    oid for oid in obj_ids if isinstance(resolved_prompts[oid], BoxPromptSpec)
                ]
                pt_ids = [
                    oid for oid in obj_ids if isinstance(resolved_prompts[oid], PointPromptSpec)
                ]
                if box_ids:
                    boxes_payload = [
                        [
                            [
                                resolved_prompts[oid].xyxy[0],  # type: ignore[union-attr]
                                resolved_prompts[oid].xyxy[1],  # type: ignore[union-attr]
                                resolved_prompts[oid].xyxy[2],  # type: ignore[union-attr]
                                resolved_prompts[oid].xyxy[3],  # type: ignore[union-attr]
                            ]
                            for oid in box_ids
                        ]
                    ]
                    self._processor.add_inputs_to_inference_session(
                        inference_session=session,
                        frame_idx=clean_fidx,
                        obj_ids=box_ids,
                        input_boxes=boxes_payload,
                        original_size=(h, w),
                    )
                if pt_ids:
                    pts_payload = [
                        [
                            [
                                [
                                    resolved_prompts[oid].xy[0],  # type: ignore[union-attr]
                                    resolved_prompts[oid].xy[1],  # type: ignore[union-attr]
                                ]
                            ]
                            for oid in pt_ids
                        ]
                    ]
                    lbls_payload = [
                        [
                            [1 if resolved_prompts[oid].is_positive else 0]  # type: ignore[union-attr]
                            for oid in pt_ids
                        ]
                    ]
                    self._processor.add_inputs_to_inference_session(
                        inference_session=session,
                        frame_idx=clean_fidx,
                        obj_ids=pt_ids,
                        input_points=pts_payload,
                        input_labels=lbls_payload,
                        original_size=(h, w),
                    )
                # Match canonical object order to session registration order (boxes before points).
                session_obj_ids = getattr(session, "obj_ids", None)
                ordered_obj_ids: tuple[int, ...] = (
                    tuple(int(oid) for oid in session_obj_ids)
                    if session_obj_ids
                    else (tuple(box_ids) + tuple(pt_ids))
                )
                # Ensure all prompted objects stay in obj_with_new_inputs when mixing boxes+points.
                session.obj_with_new_inputs = list(ordered_obj_ids)

                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                pixel_values = self._processor(images=pil_img, return_tensors="pt")["pixel_values"]

                with torch.inference_mode():
                    outputs = self._model(
                        inference_session=session,
                        frame=pixel_values,
                        frame_idx=clean_fidx,
                    )
                    logits = self._processor.post_process_masks(
                        [outputs.pred_masks.float()],
                        original_sizes=[[h, w]],
                        binarize=False,
                    )[0]

                if use_cuda:
                    self._last_peak_vram_mb = float(
                        torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
                    )

                policy = BoundedMemoryBankPolicy(
                    max_pinned_seed_frames=self._max_pinned_seed_frames,
                    max_recent_frames=self._max_recent_frames,
                    max_total_entries=self._max_total_entries,
                    pin_first_seed=self._pin_first_seed,
                )
                adm = policy.record_frame(clean_fidx, is_seed=True)
                _evict_session_frames(
                    session,
                    adm.evicted_frames,
                    pinned_seeds=frozenset(policy.seed_frames),
                )
                self._sessions[session_id] = _SessionState(
                    session=session,
                    policy=policy,
                    obj_ids=ordered_obj_ids,
                    labels=labels,
                    last_frame_idx=clean_fidx,
                    frame_hw=(h, w),
                    eviction_count=len(adm.evicted_frames),
                )
                return self._masks_to_records(
                    logits,
                    obj_ids=ordered_obj_ids,
                    labels=labels,
                    frame_idx=clean_fidx,
                    ts_ms=clean_ts,
                    frame_hw=(h, w),
                )
        except AppError:
            raise
        except Exception as exc:
            if _is_cuda_oom(exc):
                if self._governor is not None:
                    self._governor.record_oom_shedding(exc)
                self.unload()
                raise ov_error("CV_VRAM_002", f"CUDA OOM in SAM 2.1 start_session: {exc}") from exc
            raise ov_error("CV_MASK_001", f"SAM 2.1 start_session failed: {exc}") from exc

    def propagate_frame(
        self,
        session_id: str,
        frame_bgr: np.ndarray,
        *,
        frame_idx: int,
        ts_ms: int,
    ) -> dict[int, TrackMaskRecord]:
        """Propagate an active SAM 2.1 streaming session to the next frame_idx."""
        state = self._sessions.get(session_id)
        if state is None:
            raise ov_error("CV_MASK_001", f"Unknown SAM 2.1 session '{session_id}'")
        clean_fidx = _validate_non_bool_int(frame_idx, "frame_idx", non_negative=True)
        clean_ts = _validate_non_bool_int(ts_ms, "ts_ms", non_negative=True)
        if clean_fidx <= state.last_frame_idx:
            raise ov_error(
                "CV_MASK_001",
                f"frame_idx ({clean_fidx}) must be > last_frame_idx ({state.last_frame_idx})",
            )
        h, w = _validate_frame_bgr(frame_bgr)
        if (h, w) != state.frame_hw:
            raise ov_error(
                "CV_MASK_002",
                f"Frame dimensions {(h, w)} do not match session {state.frame_hw}",
            )

        from contextlib import nullcontext

        lease_ctx = (
            self._governor.acquire_tier("mask", self.estimated_vram_mb)
            if self._governor is not None
            else nullcontext()
        )
        try:
            with lease_ctx:
                self.load()
                import torch
                from PIL import Image

                use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
                if use_cuda:
                    torch.cuda.reset_peak_memory_stats(self.device)

                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                pixel_values = self._processor(images=pil_img, return_tensors="pt")["pixel_values"]

                with torch.inference_mode():
                    outputs = self._model(
                        inference_session=state.session,
                        frame=pixel_values,
                        frame_idx=clean_fidx,
                    )
                    logits = self._processor.post_process_masks(
                        [outputs.pred_masks.float()],
                        original_sizes=[[h, w]],
                        binarize=False,
                    )[0]

                if use_cuda:
                    self._last_peak_vram_mb = float(
                        torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
                    )

                adm = state.policy.record_frame(clean_fidx, is_seed=False)
                _evict_session_frames(
                    state.session,
                    adm.evicted_frames,
                    pinned_seeds=frozenset(state.policy.seed_frames),
                )
                state.last_frame_idx = clean_fidx
                state.eviction_count += len(adm.evicted_frames)

                return self._masks_to_records(
                    logits,
                    obj_ids=state.obj_ids,
                    labels=state.labels,
                    frame_idx=clean_fidx,
                    ts_ms=clean_ts,
                    frame_hw=(h, w),
                )
        except AppError:
            raise
        except Exception as exc:
            if _is_cuda_oom(exc):
                if self._governor is not None:
                    self._governor.record_oom_shedding(exc)
                self.unload()
                raise ov_error(
                    "CV_VRAM_002", f"CUDA OOM in SAM 2.1 propagate_frame: {exc}"
                ) from exc
            raise ov_error("CV_MASK_001", f"SAM 2.1 propagate_frame failed: {exc}") from exc

    def end_session(self, session_id: str) -> None:
        """Close and release a streaming SAM 2.1 session."""
        self._sessions.pop(session_id, None)

    def track_mask(
        self,
        frame_bgr: np.ndarray,
        prompt: PromptSpec,
        *,
        frame_idx: int,
        ts_ms: int,
        track_id: int,
    ) -> TrackMaskRecord:
        """BaseVideoMaskTracker entrypoint: start or propagate a single-track session.

        If Tier 3 shedding cleared active sessions via ``unload()``, the next call
        automatically re-seeds ``track:<track_id>`` on the provided frame/prompt.
        """
        clean_tid = _validate_non_bool_int(track_id, "track_id")
        sid = f"track:{clean_tid}"
        if sid not in self._sessions:
            records = self.start_session(
                sid,
                frame_bgr,
                {clean_tid: prompt},
                frame_idx=frame_idx,
                ts_ms=ts_ms,
            )
            return records[clean_tid]
        records = self.propagate_frame(sid, frame_bgr, frame_idx=frame_idx, ts_ms=ts_ms)
        return records[clean_tid]
