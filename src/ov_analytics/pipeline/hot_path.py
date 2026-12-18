"""Tier 1 HotPathPipeline integrating cv-edge-sdk MotionGate, UnifiedTracker, and Index."""

from __future__ import annotations

import math
import threading
from collections import deque
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any, Literal

import cv2
import numpy as np
from cv_edge_sdk.ingest.motion_gate import MotionGate
from cv_edge_sdk.ingest.protocol import VideoFrame, VideoSourceProtocol
from cv_edge_sdk.observability.logging import StructuredLogger, get_logger
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from cv_edge_sdk.tracking.cmc import SparseFlowCMC
from cv_edge_sdk.tracking.tracker import UnifiedTracker
from cv_edge_sdk.tracking.types import RawDetection, TrackOutput
from scipy.optimize import linear_sum_assignment

from ov_analytics.adapters.protocols import BaseEmbeddingEncoder, BaseOpenVocabGrounder
from ov_analytics.errors import OV_ERROR_REGISTRY, ov_error
from ov_analytics.index.semantic_store import (
    ObservationBatchItem,
    SemanticVideoIndex,
    encoder_identity,
)
from ov_analytics.pipeline.async_embedder import AsyncEmbedIndexWorker, EmbedIndexJob
from ov_analytics.pipeline.async_grounder import AsyncGroundResult, AsyncKeyframeGrounder
from ov_analytics.pipeline.object_motion import compensate_object_motion
from ov_analytics.pipeline.objectness_recovery import AdmittedDetection, admit_detections
from ov_analytics.pipeline.reid_recovery import AppearanceReIdLinker
from ov_analytics.pipeline.vocab_competition import apply_vocab_competition
from ov_analytics.runtime import VramBudgetGovernor
from ov_analytics.schemas import PipelineConfig


class DynamicLabelRegistry:
    """Deterministic bidirectional mapping between open-vocab labels and integer class_ids."""

    def __init__(self) -> None:
        self._label_to_id: dict[str, int] = {}
        self._id_to_label: dict[int, str] = {}

    def get_or_register(self, label: str) -> int:
        existing = self._label_to_id.get(label)
        if existing is not None:
            return existing
        cid = len(self._label_to_id)
        self._label_to_id[label] = cid
        self._id_to_label[cid] = label
        return cid

    def label_for(self, class_id: int) -> str:
        return self._id_to_label.get(class_id, f"class_{class_id}")


@dataclass(frozen=True, slots=True)
class HotPathFrameResult:
    """Result produced for a single video frame processed by HotPathPipeline."""

    frame_idx: int
    ts_ms: int
    ran_grounder: bool
    gate_reason: str
    tracks: tuple[TrackOutput, ...]
    indexed_count: int
    # Frame whose grounder detections were applied on this frame. Equal to `frame_idx` for
    # synchronous grounding, older for an async result, None when no detections were applied.
    detection_frame_idx: int | None = None
    # Ids in `tracks` whose latest detection needed objectness recovery to be used.
    recovered_track_ids: frozenset[int] = frozenset()


@dataclass(frozen=True, slots=True)
class HotPathSummary:
    """Aggregate execution statistics over a VideoSourceProtocol run."""

    frames_read: int
    keyframe_ground_calls: int
    motion_skips: int
    tracks_emitted: int
    embeddings_indexed: int


_Box = tuple[float, float, float, float]

_THUMBNAIL_MAX_SIDE_PX = 320


def _encode_thumbnail(crop_bgr: np.ndarray) -> bytes | None:
    h, w = crop_bgr.shape[:2]
    scale = _THUMBNAIL_MAX_SIDE_PX / float(max(h, w))
    if scale < 1.0:
        size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        crop_bgr = cv2.resize(crop_bgr, size, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else None


def _match_tracks_to_detections(
    tracks: Sequence[TrackOutput],
    fed: Sequence[tuple[_Box, float]],
) -> dict[int, int]:
    """Map each track updated this step to the index in `fed` of the detection that updated it.

    `fed` holds `(box, conf)` as given to the tracker. A matched track carries the confidence of
    its detection, so confidence gates the pairing and overlap with the box breaks ties. Tracks
    without a confident pairing are left out.
    """
    updated = [trk for trk in tracks if trk.time_since_update == 0]
    if not updated or not fed:
        return {}
    invalid = 1e6
    cost = np.full((len(updated), len(fed)), invalid, dtype=np.float64)
    for r, trk in enumerate(updated):
        tx1, ty1, tx2, ty2 = trk.xyxy
        for c, ((dx1, dy1, dx2, dy2), conf) in enumerate(fed):
            if abs(float(trk.conf) - conf) > 1e-4:
                continue
            iw = max(0.0, min(tx2, dx2) - max(tx1, dx1))
            ih = max(0.0, min(ty2, dy2) - max(ty1, dy1))
            inter = iw * ih
            union = (tx2 - tx1) * (ty2 - ty1) + (dx2 - dx1) * (dy2 - dy1) - inter
            iou = inter / union if union > 0.0 else 0.0
            dist = math.hypot(0.5 * (tx1 + tx2 - dx1 - dx2), 0.5 * (ty1 + ty2 - dy1 - dy2))
            cost[r, c] = (1.0 - iou) + 1e-6 * dist
    return {
        int(updated[r].track_id): int(c)
        for r, c in zip(*linear_sum_assignment(cost), strict=True)
        if cost[r, c] < invalid
    }


def _match_tracks_to_source_boxes(
    tracks: Sequence[TrackOutput],
    projected: Sequence[tuple[int, _Box, float]],
    detections: Sequence[Any],
) -> dict[int, _Box]:
    """Map each track updated this step to the source-frame box of the detection that updated it.

    `projected` holds `(source_index, warped_box, conf)` for the detections fed to the tracker.
    """
    matched: dict[int, _Box] = {}
    pairs = _match_tracks_to_detections(tracks, [(box, conf) for _src, box, conf in projected])
    for track_id, c in pairs.items():
        x1, y1, x2, y2 = (float(v) for v in detections[projected[c][0]].xyxy)
        matched[track_id] = (x1, y1, x2, y2)
    return matched


_CMC_MOTION_FALLBACKS = frozenset(
    {
        "insufficient_inliers",
        "flow_failed",
        "insufficient_tracked_points",
        "translation_out_of_bounds",
        "scale_out_of_bounds",
    }
)


class HotPathPipeline:
    """Tier 1 Hot Path connecting cv-edge-sdk primitives with open-vocab indexing."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        grounder: BaseOpenVocabGrounder,
        encoder: BaseEmbeddingEncoder,
        index: SemanticVideoIndex,
        governor: VramBudgetGovernor | None = None,
        live_hub: LiveFrameHub | None = None,
        logger: StructuredLogger | None = None,
        tracker_backend: Literal["auto", "rust", "python"] = "auto",
        publish_jpeg: bool = True,
        always_publish_jpeg: bool = False,
        crop_context_margin: float | None = None,
    ) -> None:
        if encoder.dim != config.embedding_dim or index.dim != config.embedding_dim:
            raise ov_error(
                "CV_QUERY_002",
                (
                    f"Embedding dimension mismatch: config={config.embedding_dim}, "
                    f"encoder={encoder.dim}, index={index.dim}"
                ),
            )
        resolved_margin = (
            config.crop_context_margin if crop_context_margin is None else crop_context_margin
        )
        if (
            isinstance(resolved_margin, bool)
            or not isinstance(resolved_margin, (int, float))
            or not math.isfinite(resolved_margin)
            or not (0.0 <= float(resolved_margin) <= 0.5)
        ):
            raise ValueError(f"crop_context_margin must be in [0.0, 0.5], got {resolved_margin!r}")
        self.config = config
        self._grounder = grounder
        if config.objectness_recovery.enabled:
            enable_objectness = getattr(grounder, "enable_objectness", None)
            if callable(enable_objectness):
                enable_objectness()
        if config.vocab_competition.enabled:
            enable_competition = getattr(grounder, "enable_vocab_competition", None)
            if callable(enable_competition):
                enable_competition()
        self._encoder = encoder
        self._index = index
        cal_scale = getattr(encoder, "logit_scale", None)
        cal_bias = getattr(encoder, "logit_bias", None)
        if (
            not isinstance(cal_scale, bool)
            and isinstance(cal_scale, (int, float))
            and math.isfinite(float(cal_scale))
            and float(cal_scale) > 0.0
            and not isinstance(cal_bias, bool)
            and isinstance(cal_bias, (int, float))
            and math.isfinite(float(cal_bias))
        ):
            self._index.set_calibration(float(cal_scale), float(cal_bias))
        else:
            self._index.set_calibration(
                float(config.siglip_logit_scale), float(config.siglip_logit_bias)
            )
        self._governor = (
            governor if governor is not None else VramBudgetGovernor(config.vram_budget)
        )
        self._live_hub = live_hub if live_hub is not None else LiveFrameHub()
        self._logger = (
            logger if logger is not None else get_logger("hot_path", edge_node_id=config.cam_id)
        )
        if config.objectness_recovery.enabled and not callable(
            getattr(grounder, "enable_objectness", None)
        ):
            self._logger.warning(
                f"objectness_recovery is enabled but {type(grounder).__name__} has no "
                "enable_objectness(); unless it reports objectness by itself, recovery will "
                "admit nothing. A wrapper around Owlv2Adapter must forward enable_objectness()."
            )
        if config.vocab_competition.enabled and not callable(
            getattr(grounder, "enable_vocab_competition", None)
        ):
            self._logger.info(
                f"vocab_competition is enabled but {type(grounder).__name__} has no "
                "enable_vocab_competition(); its detections are not filtered unless it reports "
                "margins by itself. A wrapper around Owlv2Adapter must forward it."
            )
        self._publish_jpeg = bool(publish_jpeg)
        self._always_publish_jpeg = bool(always_publish_jpeg)
        self._crop_context_margin = float(resolved_margin)
        self._tracker_backend: Literal["auto", "rust", "python"] = tracker_backend
        self._lock = threading.RLock()
        self._reid_lock = threading.RLock()
        self._track_id_offset = 0
        self._max_emitted_track_id = 0
        self._live_raw_ids: dict[int, int] = {}
        self._last_indexed_frame: dict[int, int] = {}
        # Raw tracker id -> (class score of the detection that last updated it, was it recovered).
        # Only used with objectness recovery, where the tracker is fed promoted scores.
        self._track_scores: dict[int, tuple[float, bool]] = {}

        self._motion_gate = MotionGate(config.motion_gate)
        if config.enable_cmc:
            cmc_cfg = (
                config.cmc.model_copy(update={"downscale": 1.0})
                if config.cmc_max_width > 0
                else config.cmc
            )
            self._cmc: SparseFlowCMC | None = SparseFlowCMC(cmc_cfg)
        else:
            self._cmc = None
        self._reid = (
            AppearanceReIdLinker(
                cos_threshold=config.reid_cos_threshold,
                max_gap_frames=config.reid_max_gap_frames,
                max_center_dist_ratio=config.reid_max_center_dist_ratio,
                ema_alpha=config.reid_ema_alpha,
            )
            if config.enable_reid_recovery
            else None
        )
        self._last_foreground_boxes: list[tuple[float, float, float, float]] = []
        self._frames_since_ground = config.keyframe_interval
        self._ground_step = 0
        self._async_epoch_min_frame = 0
        self._last_async_prompts: tuple[str, ...] | None = None
        self._cmc_warp_history: deque[tuple[int, np.ndarray | None]] = deque(maxlen=64)
        self._async_grounder: AsyncKeyframeGrounder | None = None
        self._async_embedder: AsyncEmbedIndexWorker | None = None
        self._last_async_embed_stats: dict[str, Any] | None = None
        self._embed_epoch = 0
        self._closed = False
        # Own lock: health is read by /readyz while `_lock` is held for a whole grounding call.
        self._grounder_health_lock = threading.Lock()
        self._grounder_consecutive_failures = 0
        self._indexing_consecutive_failures = 0
        self._keyframe_consecutive_failures = 0
        tracker_config = config.tracker
        if config.class_aware_tracks:
            tracker_config = tracker_config.model_copy(update={"cross_class_matching": False})
        self._tracker = UnifiedTracker(
            tracker_config,
            backend=self._tracker_backend,
            registry=OV_ERROR_REGISTRY,
        )
        self._labels = DynamicLabelRegistry()

    @property
    def grounder_consecutive_failures(self) -> int:
        """Grounding attempts (sync or async) that failed since the last one that succeeded."""
        with self._grounder_health_lock:
            return self._grounder_consecutive_failures

    def _record_grounding_outcome(self, succeeded: bool) -> None:
        with self._grounder_health_lock:
            self._grounder_consecutive_failures = (
                0 if succeeded else self._grounder_consecutive_failures + 1
            )

    @property
    def indexing_consecutive_failures(self) -> int:
        """Embed/index attempts (sync or async) that failed since the last one that wrote crops."""
        with self._grounder_health_lock:
            return self._indexing_consecutive_failures

    def _record_indexing_outcome(self, succeeded: bool) -> None:
        with self._grounder_health_lock:
            self._indexing_consecutive_failures = (
                0 if succeeded else self._indexing_consecutive_failures + 1
            )

    @property
    def keyframe_consecutive_failures(self) -> int:
        """Frames that raised while applying a grounding step, since the last one that didn't.

        Frames without a grounding step neither add to this nor reset it.
        """
        with self._grounder_health_lock:
            return self._keyframe_consecutive_failures

    def _record_keyframe_outcome(self, succeeded: bool) -> None:
        with self._grounder_health_lock:
            self._keyframe_consecutive_failures = (
                0 if succeeded else self._keyframe_consecutive_failures + 1
            )

    def close(self) -> None:
        """Stop background async grounder & embed workers (if enabled) idempotently."""
        with self._lock:
            with self._reid_lock:
                self._closed = True
                self._embed_epoch += 1
            ag = self._async_grounder
            ae = self._async_embedder
            self._async_grounder = None
        if ag is not None:
            ag.stop()
        if ae is not None:
            unpopped = ae.pop_last_error()
            if unpopped is not None:
                self._logger.warning(
                    f"AsyncEmbedIndexWorker had pending error during close(): {unpopped}",
                    cam_id=self.config.cam_id,
                )
            ae.stop()
            snap = ae.stats()
            snap["running"] = False
            with self._lock:
                self._last_async_embed_stats = snap
                if self._async_embedder is ae:
                    self._async_embedder = None

    def drain_async(self, timeout_sec: float = 5.0) -> bool:
        """Drain background AsyncEmbedIndexWorker queue (if active) before EOF close."""
        if (
            isinstance(timeout_sec, bool)
            or not isinstance(timeout_sec, (int, float))
            or not math.isfinite(float(timeout_sec))
            or float(timeout_sec) <= 0.0
        ):
            raise ValueError(f"timeout_sec must be finite > 0.0, got {timeout_sec!r}")
        with self._lock:
            ae = self._async_embedder
        if ae is None:
            return True
        return ae.drain(timeout_sec=float(timeout_sec))

    def async_embed_stats(self) -> dict[str, Any]:
        """Return snapshot stats from the background embedding/indexing worker (if active)."""
        with self._lock:
            ae = self._async_embedder
            snap = dict(self._last_async_embed_stats) if self._last_async_embed_stats else None
        if ae is not None:
            return ae.stats()
        if snap is not None:
            return snap
        return {"running": False, "indexed_total": 0}

    def __enter__(self) -> HotPathPipeline:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def reset_tracking(self) -> None:
        """Atomically reset MotionGate, CMC, Re-ID linker, tracker, and labels."""
        with self._lock:
            self._motion_gate.reset()
            if self._cmc is not None:
                self._cmc.reset()
            if self._async_grounder is not None:
                self._async_grounder.reset_pending()
            if self._async_embedder is not None:
                self._async_embedder.reset_pending()
            with self._reid_lock:
                self._embed_epoch += 1
                if self._reid is not None:
                    self._reid.reset()
                self._last_indexed_frame.clear()
            self._cmc_warp_history.clear()
            self._last_async_prompts = None
            self._async_epoch_min_frame = -1
            self._last_foreground_boxes = []
            self._frames_since_ground = self.config.keyframe_interval
            self._ground_step = 0
            self._live_raw_ids.clear()
            self._track_scores.clear()
            self._tracker.reset()
            self._labels = DynamicLabelRegistry()
            self._track_id_offset = self._max_emitted_track_id

    @property
    def active_track_count(self) -> int:
        with self._lock:
            return int(self._tracker.alive_track_count)

    @property
    def live_hub(self) -> LiveFrameHub:
        return self._live_hub

    @property
    def index(self) -> SemanticVideoIndex:
        return self._index

    @property
    def tracker_backend_name(self) -> str:
        with self._lock:
            return self._tracker.backend_name

    def _validate_prompts(self, prompts: Sequence[str]) -> list[str]:
        cleaned = [p.strip() for p in prompts if p and p.strip()]
        if not cleaned:
            raise ov_error(
                "CV_GROUND_003",
                "At least one non-empty prompt is required for grounding",
            )
        return cleaned

    def _tier_ctx(self, component: Any) -> Any:
        est = getattr(component, "estimated_vram_mb", None)
        if not isinstance(est, bool) and isinstance(est, int):
            if est == 0:
                return nullcontext()
            if est > 0:
                return self._governor.acquire_tier("hot", est)
        return self._governor.acquire_tier("hot")

    def _estimate_cmc_capped(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_idx: int,
        ts_ms: int,
    ) -> np.ndarray | None:
        if self._cmc is None:
            return None
        h, w = frame_bgr.shape[:2]
        max_w = self.config.cmc_max_width
        if max_w <= 0:
            return self._cmc.estimate(
                frame_bgr,
                mask_boxes=self._last_foreground_boxes,
                frame_id=frame_idx,
                ts_ms=ts_ms,
            )
        scale = min(float(self.config.cmc.downscale), float(max_w) / float(max(w, h)))
        if scale >= 1.0 - 1e-6:
            return self._cmc.estimate(
                frame_bgr,
                mask_boxes=self._last_foreground_boxes,
                frame_id=frame_idx,
                ts_ms=ts_ms,
            )
        sw = max(16, int(round(w * scale)))
        sh = max(16, int(round(h * scale)))
        sx = float(sw) / float(w)
        sy = float(sh) / float(h)
        small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_LINEAR)
        scaled_masks = [
            (bx1 * sx, by1 * sy, bx2 * sx, by2 * sy)
            for bx1, by1, bx2, by2 in self._last_foreground_boxes
        ]
        warp = self._cmc.estimate(
            small,
            mask_boxes=scaled_masks,
            frame_id=frame_idx,
            ts_ms=ts_ms,
        )
        full = np.array(warp, dtype=np.float32, copy=True)
        full[0, 1] *= float(sy / sx)
        full[0, 2] /= float(sx)
        full[1, 0] *= float(sx / sy)
        full[1, 2] /= float(sy)
        return full

    def _record_track_scores(
        self,
        tracks: Sequence[TrackOutput],
        fed: Sequence[tuple[_Box, AdmittedDetection]],
    ) -> None:
        pairs = _match_tracks_to_detections(tracks, [(box, adm.tracker_conf) for box, adm in fed])
        for track_id, i in pairs.items():
            adm = fed[i][1]
            self._track_scores[track_id] = (adm.detection.conf, adm.recovered)

    def _thumbnails_for(self, crops: Sequence[np.ndarray]) -> list[bytes | None]:
        if not self.config.store_thumbnails:
            return [None] * len(crops)
        return [_encode_thumbnail(crop) for crop in crops]

    def _upsert_observations(self, items: Sequence[ObservationBatchItem]) -> int:
        # Bound at write time: lazily loaded encoders only know their revision after encoding.
        identity = encoder_identity(self._encoder) if items else None
        if identity is not None:
            self._index.bind_encoder(*identity)
        return len(self._index.upsert_observations_batch(items))

    def _on_async_embed_complete(self, job: EmbedIndexJob, embeddings: np.ndarray) -> int:
        with self._reid_lock:
            if self._closed or job.pipeline_epoch != self._embed_epoch:
                return 0
            selected_tracks = list(job.selected_tracks)
            if self._reid is not None:
                selected_tracks = self._reid.resolve_and_update(
                    selected_tracks,
                    embeddings,
                    frame_idx=job.frame_idx,
                    frame_wh=job.frame_wh,
                    live_raw_ids=job.live_offset_ids,
                    unencoded_active_tracks=job.unencoded_active,
                )
            if not selected_tracks:
                return 0
            for trk in selected_tracks:
                self._last_indexed_frame[int(trk.track_id)] = job.frame_idx
        batch_items = [
            ObservationBatchItem(
                track_id=trk.track_id,
                cam_id=self.config.cam_id,
                class_label=lbl,
                frame_idx=job.frame_idx if job.obs_frame_idx is None else job.obs_frame_idx,
                ts_ms=job.ts_ms if job.obs_ts_ms is None else job.obs_ts_ms,
                bbox_xyxy=box,
                conf=trk.conf,
                embedding=emb,
                thumbnail_jpeg=thumb,
                recovered=recovered,
            )
            for trk, box, lbl, emb, thumb, recovered in zip(
                selected_tracks,
                job.obs_boxes or [t.xyxy for t in selected_tracks],
                job.class_labels,
                embeddings,
                self._thumbnails_for(job.selected_crops),
                job.obs_recovered or [False] * len(selected_tracks),
                strict=True,
            )
        ]
        return self._upsert_observations(batch_items)

    def _crop_box_for_xyxy(
        self, xyxy: _Box, frame_hw: tuple[int, int]
    ) -> tuple[int, int, int, int] | None:
        h, w = frame_hw
        min_px = self.config.min_crop_size_px
        x1_f, y1_f, x2_f, y2_f = (float(v) for v in xyxy)
        bw = max(0.0, x2_f - x1_f)
        bh = max(0.0, y2_f - y1_f)
        if self._crop_context_margin > 0.0 and bw > 0.0 and bh > 0.0:
            pad_x = 0.5 * self._crop_context_margin * bw
            pad_y = 0.5 * self._crop_context_margin * bh
            x1_f -= pad_x
            y1_f -= pad_y
            x2_f += pad_x
            y2_f += pad_y
        x1 = max(0, min(w, int(round(x1_f))))
        y1 = max(0, min(h, int(round(y1_f))))
        x2 = max(0, min(w, int(round(x2_f))))
        y2 = max(0, min(h, int(round(y2_f))))
        if (x2 - x1) < min_px or (y2 - y1) < min_px:
            return None
        return (x1, y1, x2, y2)

    def _slice_if_sharp(
        self, frame_bgr: np.ndarray, box: tuple[int, int, int, int]
    ) -> np.ndarray | None:
        x1, y1, x2, y2 = box
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        min_blur = self.config.min_crop_blur_var
        if min_blur > 0.0:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if float(cv2.Laplacian(gray, cv2.CV_32F).var()) < min_blur:
                return None
        return crop

    def _extract_valid_crops(
        self,
        frame_bgr: np.ndarray,
        tracks: Sequence[TrackOutput],
    ) -> tuple[list[TrackOutput], list[np.ndarray]]:
        h, w = frame_bgr.shape[:2]
        valid_tracks: list[TrackOutput] = []
        crops: list[np.ndarray] = []
        for trk in tracks:
            if trk.time_since_update > 0:
                continue
            box = self._crop_box_for_xyxy(trk.xyxy, (h, w))
            if box is None:
                continue
            crop = self._slice_if_sharp(frame_bgr, box)
            if crop is None:
                continue
            valid_tracks.append(trk)
            crops.append(crop)
        return valid_tracks, crops

    def _select_and_extract_crops(
        self,
        frame_bgr: np.ndarray,
        tracks: Sequence[TrackOutput],
        frame_idx: int,
        source_boxes: dict[int, _Box] | None = None,
    ) -> tuple[list[TrackOutput], list[np.ndarray], list[TrackOutput]]:
        """Rank cooldown-eligible tracks BEFORE slicing & running CV_32F Laplacian blur checks.

        When `source_boxes` is given, `frame_bgr` is the earlier frame the detections came from
        and each track is cropped at its box in that frame; tracks without one are not encoded.
        """
        h, w = frame_bgr.shape[:2]
        cooldown = self.config.reindex_cooldown_frames
        crop_cap = self.config.max_crops_per_keyframe

        eligible: list[tuple[TrackOutput, tuple[int, int, int, int], bool]] = []
        unencoded_active: list[TrackOutput] = []

        for trk in tracks:
            if trk.time_since_update > 0:
                continue
            if source_boxes is None:
                box = self._crop_box_for_xyxy(trk.xyxy, (h, w))
            else:
                src_xyxy = source_boxes.get(int(trk.track_id))
                if src_xyxy is None:
                    unencoded_active.append(trk)
                    continue
                box = self._crop_box_for_xyxy(src_xyxy, (h, w))
            if box is None:
                continue

            with self._reid_lock:
                is_unknown = self._reid is not None and not self._reid.has_mapping(trk.track_id)
                cid = (
                    self._reid.canonical_id_for(trk.track_id)
                    if self._reid is not None
                    else trk.track_id
                )
            due_refresh = (
                cooldown <= 0
                or is_unknown
                or (frame_idx - self._last_indexed_frame.get(cid, -(10**9))) >= cooldown
            )
            if due_refresh:
                eligible.append((trk, box, is_unknown))
            else:
                unencoded_active.append(trk)

        if crop_cap > 0 and len(eligible) > crop_cap:

            def _priority(
                item: tuple[TrackOutput, tuple[int, int, int, int], bool],
            ) -> tuple[int, float]:
                trk, (bx1, by1, bx2, by2), unk = item
                area = max(1.0, float((bx2 - bx1) * (by2 - by1)))
                return (1 if unk else 0, float(trk.conf) * math.sqrt(area))

            eligible.sort(key=_priority, reverse=True)

        selected_tracks: list[TrackOutput] = []
        selected_crops: list[np.ndarray] = []
        for idx_i, (trk, box, _unk) in enumerate(eligible):
            if crop_cap > 0 and len(selected_tracks) >= crop_cap:
                for rem_trk, _rem_box, _rem_unk in eligible[idx_i:]:
                    unencoded_active.append(rem_trk)
                break
            crop = self._slice_if_sharp(frame_bgr, box)
            if crop is None:
                continue
            selected_tracks.append(trk)
            selected_crops.append(crop)

        return selected_tracks, selected_crops, unencoded_active

    def process_frame(
        self,
        frame: VideoFrame,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> HotPathFrameResult:
        """Process one VideoFrame sequentially through MotionGate, Grounder, Tracker, and Index."""
        keyframe_started: list[bool] = []
        try:
            result = self._process_frame(frame, prompts, score_threshold, keyframe_started)
        except Exception:
            if keyframe_started:
                self._record_keyframe_outcome(False)
            raise
        if result.ran_grounder:
            self._record_keyframe_outcome(True)
        return result

    def _process_frame(
        self,
        frame: VideoFrame,
        prompts: Sequence[str],
        score_threshold: float,
        keyframe_started: list[bool],
    ) -> HotPathFrameResult:
        valid_prompts = self._validate_prompts(prompts)
        h, w = frame.frame_bgr.shape[:2]

        with self._lock:
            if self._closed:
                raise ov_error("CV_GROUND_002", "HotPathPipeline has been closed")
            if self._async_embedder is not None:
                embed_err = self._async_embedder.pop_last_error()
                if embed_err is not None:
                    raise embed_err
            gate_decision = self._motion_gate.evaluate(frame.frame_bgr)
            affine_warp: np.ndarray | None = None
            if self._cmc is not None and gate_decision.reason != "static_skip":
                affine_warp = self._estimate_cmc_capped(
                    frame.frame_bgr,
                    frame_idx=frame.frame_idx,
                    ts_ms=frame.ts_ms,
                )
            if self._reid is not None and affine_warp is not None:
                with self._reid_lock:
                    self._reid.warp_lost_boxes(affine_warp)

            effective_stride = self.config.keyframe_interval
            if self.config.adaptive_keyframe_stride:
                shift_px = (
                    math.hypot(float(affine_warp[0, 2]), float(affine_warp[1, 2]))
                    if affine_warp is not None
                    else 0.0
                )
                cmc_fallback = (
                    self._cmc is not None
                    and self._cmc.last_fallback_reason in _CMC_MOTION_FALLBACKS
                )
                if shift_px > 0.02 * float(max(w, h)) or cmc_fallback:
                    effective_stride = min(
                        self.config.keyframe_interval,
                        self.config.adaptive_min_stride,
                    )

            is_keyframe = (self._frames_since_ground + 1) >= effective_stride
            should_ground = gate_decision.reason in ("warmup", "periodic_refresh") or (
                gate_decision.should_run_detector and is_keyframe
            )

            ran_grounder = False
            indexed_count = 0
            raw_tracks: list[TrackOutput]
            # Where crops and observations come from: the current frame, unless an async
            # grounding result arrives, in which case the (older) frame it was computed on.
            crop_frame_bgr = frame.frame_bgr
            obs_frame_idx = frame.frame_idx
            obs_ts_ms = frame.ts_ms
            raw_source_boxes: dict[int, _Box] | None = None

            if self._async_epoch_min_frame < 0:
                self._async_epoch_min_frame = frame.frame_idx
            if self.config.async_grounding:
                self._cmc_warp_history.append((frame.frame_idx, affine_warp))

            ground_threshold = min(float(score_threshold), float(self.config.tracker.conf_low))
            recovery = self.config.objectness_recovery
            competition = self.config.vocab_competition
            if recovery.enabled:
                ground_threshold = min(ground_threshold, recovery.score_floor)

            if self.config.async_grounding and self._ground_step > 0:
                if self._async_grounder is None:
                    self._async_grounder = AsyncKeyframeGrounder(
                        self._grounder,
                        governor=self._governor,
                        on_outcome=self._record_grounding_outcome,
                    )
                    self._async_grounder.start()
                prompts_tuple = tuple(valid_prompts)
                if (
                    self._last_async_prompts is not None
                    and prompts_tuple != self._last_async_prompts
                ):
                    self._async_grounder.reset_pending()
                self._last_async_prompts = prompts_tuple

                worker_err = self._async_grounder.pop_last_error()
                if worker_err is not None:
                    raise worker_err
                if self._async_embedder is not None:
                    embed_err = self._async_embedder.pop_last_error()
                    if embed_err is not None:
                        raise embed_err

                async_res: AsyncGroundResult | None = self._async_grounder.poll_result()
                if async_res is not None and async_res.frame_idx >= self._async_epoch_min_frame:
                    lag_frames = frame.frame_idx - async_res.frame_idx
                    if lag_frames > self.config.max_async_lag_frames:
                        self._logger.warning(
                            "Dropping stale async detection batch exceeding max_async_lag_frames",
                            cam_id=self.config.cam_id,
                            frame_id=frame.frame_idx,
                        )
                        async_res = None
                if async_res is not None and async_res.frame_idx >= self._async_epoch_min_frame:
                    admitted: list[AdmittedDetection] | None = None
                    if competition.enabled:
                        async_res = replace(
                            async_res,
                            detections=apply_vocab_competition(async_res.detections, competition),
                        )
                    if recovery.enabled:
                        admitted = admit_detections(
                            async_res.detections, recovery, self.config.tracker
                        )
                        async_res = replace(
                            async_res,
                            detections=[
                                adm.detection.model_copy(update={"conf": adm.tracker_conf})
                                for adm in admitted
                            ],
                        )
                    ran_grounder = True
                    keyframe_started.append(True)
                    self._ground_step += 1
                    warped_dets = self._project_detections_since(
                        async_res.detections,
                        source_frame_idx=async_res.frame_idx,
                        frame_wh=(w, h),
                    )
                    if self.config.async_object_motion and async_res.frame_bgr is not None:
                        warped_dets = compensate_object_motion(
                            async_res.frame_bgr,
                            frame.frame_bgr,
                            async_res.detections,
                            warped_dets,
                            self._camera_affine_since(async_res.frame_idx),
                        )
                    raw_dets = [
                        RawDetection(
                            xyxy=det_box,
                            conf=det_conf,
                            class_id=self._labels.get_or_register(det_label),
                        )
                        for _src, det_box, det_conf, det_label in warped_dets
                    ]
                    raw_tracks = self._tracker.update(
                        raw_dets,
                        frame.frame_idx,
                        frame.ts_ms,
                        frame_wh=(w, h),
                        affine_warp=affine_warp,
                    )
                    if admitted is not None:
                        self._record_track_scores(
                            raw_tracks,
                            [(box, admitted[src]) for src, box, _conf, _lbl in warped_dets],
                        )
                    obs_frame_idx = async_res.frame_idx
                    obs_ts_ms = async_res.ts_ms
                    if async_res.frame_bgr is None:
                        raw_source_boxes = {}
                    else:
                        crop_frame_bgr = async_res.frame_bgr
                        raw_source_boxes = _match_tracks_to_source_boxes(
                            raw_tracks,
                            [(src, box, conf) for src, box, conf, _lbl in warped_dets],
                            async_res.detections,
                        )
                else:
                    raw_tracks = self._tracker.predict_only(
                        frame.frame_idx,
                        frame.ts_ms,
                        frame_wh=(w, h),
                        is_stride_skip=True,
                        affine_warp=affine_warp,
                    )

                if should_ground:
                    self._frames_since_ground = 0
                    self._async_grounder.submit(
                        frame.frame_idx,
                        frame.frame_bgr,
                        valid_prompts,
                        score_threshold=ground_threshold,
                        ts_ms=frame.ts_ms,
                    )
                else:
                    self._frames_since_ground += 1
            elif not should_ground:
                self._frames_since_ground += 1
                raw_tracks = self._tracker.predict_only(
                    frame.frame_idx,
                    frame.ts_ms,
                    frame_wh=(w, h),
                    is_stride_skip=True,
                    affine_warp=affine_warp,
                )
            else:
                ran_grounder = True
                keyframe_started.append(True)
                self._frames_since_ground = 0
                self._ground_step += 1
                self._last_async_prompts = tuple(valid_prompts)
                try:
                    with self._tier_ctx(self._grounder):
                        detections = self._grounder.ground(
                            frame.frame_bgr,
                            valid_prompts,
                            score_threshold=ground_threshold,
                        )
                except Exception:
                    self._record_grounding_outcome(False)
                    raise
                self._record_grounding_outcome(True)
                detections = apply_vocab_competition(detections, competition)
                admitted = None
                if recovery.enabled:
                    admitted = admit_detections(detections, recovery, self.config.tracker)
                    detections = [
                        adm.detection.model_copy(update={"conf": adm.tracker_conf})
                        for adm in admitted
                    ]
                raw_dets = [
                    RawDetection(
                        xyxy=det.xyxy,
                        conf=det.conf,
                        class_id=self._labels.get_or_register(det.label),
                    )
                    for det in detections
                ]
                raw_tracks = self._tracker.update(
                    raw_dets,
                    frame.frame_idx,
                    frame.ts_ms,
                    frame_wh=(w, h),
                    affine_warp=affine_warp,
                )
                if admitted is not None:
                    self._record_track_scores(
                        raw_tracks, [(adm.detection.xyxy, adm) for adm in admitted]
                    )

            # From here on tracks carry the detector's class score, not the score the tracker was
            # fed: Re-ID, crop selection, the index and the caller all read `conf`.
            recovered_flags = [False] * len(raw_tracks)
            if recovery.enabled:
                scores = [self._track_scores.get(int(trk.track_id)) for trk in raw_tracks]
                raw_tracks = [
                    trk if score is None else replace(trk, conf=score[0])
                    for trk, score in zip(raw_tracks, scores, strict=True)
                ]
                recovered_flags = [score is not None and score[1] for score in scores]
                if len(self._track_scores) > 4096:
                    alive = {int(trk.track_id) for trk in raw_tracks}
                    self._track_scores = {
                        tid: s for tid, s in self._track_scores.items() if tid in alive
                    }

            self._last_foreground_boxes = [
                trk.xyxy for trk in raw_tracks if trk.time_since_update <= 2
            ]
            for trk in raw_tracks:
                if trk.time_since_update == 0:
                    self._live_raw_ids[int(trk.track_id)] = self._ground_step
            for closed in self._tracker.pop_closed_tracks():
                self._live_raw_ids.pop(int(closed.track_id), None)
                self._track_scores.pop(int(closed.track_id), None)
            max_step_cutoff = max(self.config.tracker.effective_lost_buffer, 1) + 2
            for stale_rid in [
                rid
                for rid, last_step in self._live_raw_ids.items()
                if (self._ground_step - last_step) > max_step_cutoff
            ]:
                self._live_raw_ids.pop(stale_rid, None)

            tracks = (
                [
                    replace(trk, track_id=int(trk.track_id) + self._track_id_offset)
                    for trk in raw_tracks
                ]
                if self._track_id_offset > 0
                else list(raw_tracks)
            )

            if ran_grounder:
                source_boxes = (
                    None
                    if raw_source_boxes is None
                    else {rid + self._track_id_offset: box for rid, box in raw_source_boxes.items()}
                )
                selected_tracks, selected_crops, unencoded_active = self._select_and_extract_crops(
                    crop_frame_bgr, tracks, frame.frame_idx, source_boxes
                )
                # Boxes in the coordinates of the frame the crops were cut from, aligned with
                # `selected_tracks` (Re-ID remaps IDs but preserves order).
                obs_boxes = [
                    trk.xyxy if source_boxes is None else source_boxes[int(trk.track_id)]
                    for trk in selected_tracks
                ]
                recovered_by_id = {
                    int(trk.track_id): flag
                    for trk, flag in zip(tracks, recovered_flags, strict=True)
                }
                obs_recovered = [recovered_by_id[int(trk.track_id)] for trk in selected_tracks]
                cooldown = self.config.reindex_cooldown_frames

                active_now_raw_ids = {
                    int(t.track_id) + self._track_id_offset
                    for t in raw_tracks
                    if t.time_since_update == 0
                }
                encoded_or_unencoded_ids = {int(t.track_id) for t in selected_tracks} | {
                    int(t.track_id) for t in unencoded_active
                }
                live_offset_ids = [
                    rid + self._track_id_offset
                    for rid in self._live_raw_ids
                    if (rid + self._track_id_offset) in active_now_raw_ids
                    and (rid + self._track_id_offset) not in encoded_or_unencoded_ids
                ]
                if self.config.async_embedding and (selected_crops or self._reid is not None):
                    if self._async_embedder is None:
                        self._async_embedder = AsyncEmbedIndexWorker(
                            self._encoder,
                            self._on_async_embed_complete,
                            governor=self._governor,
                            on_outcome=self._record_indexing_outcome,
                        )
                        self._async_embedder.start()
                    class_labels = tuple(
                        self._labels.label_for(trk.class_id) for trk in selected_tracks
                    )
                    with self._reid_lock:
                        pipeline_epoch = self._embed_epoch
                        accepted = self._async_embedder.submit(
                            frame_idx=frame.frame_idx,
                            ts_ms=frame.ts_ms,
                            frame_wh=(w, h),
                            selected_tracks=selected_tracks,
                            selected_crops=selected_crops,
                            unencoded_active=unencoded_active,
                            live_offset_ids=live_offset_ids,
                            class_labels=class_labels,
                            pipeline_epoch=pipeline_epoch,
                            obs_frame_idx=obs_frame_idx,
                            obs_ts_ms=obs_ts_ms,
                            obs_boxes=obs_boxes,
                            obs_recovered=obs_recovered,
                        )
                        if accepted:
                            for trk in selected_tracks:
                                cid = (
                                    self._reid.canonical_id_for(trk.track_id)
                                    if self._reid is not None
                                    else trk.track_id
                                )
                                self._last_indexed_frame[int(cid)] = frame.frame_idx
                        if self._reid is not None:
                            tracks = self._reid.remap_tracks(tracks)
                    if len(self._last_indexed_frame) > 4096:
                        with self._reid_lock:
                            prune_before = frame.frame_idx - max(cooldown * 4, 500)
                            for k in [
                                cid
                                for cid, lf in self._last_indexed_frame.items()
                                if lf < prune_before
                            ]:
                                self._last_indexed_frame.pop(k, None)
                elif selected_crops:
                    # Only keyframes with crops report: an empty one says nothing about
                    # whether encoding and writing work.
                    try:
                        with self._tier_ctx(self._encoder):
                            embeddings = self._encoder.encode_crops(selected_crops)
                        if self._reid is not None:
                            with self._reid_lock:
                                selected_tracks = self._reid.resolve_and_update(
                                    selected_tracks,
                                    embeddings,
                                    frame_idx=frame.frame_idx,
                                    frame_wh=(w, h),
                                    live_raw_ids=live_offset_ids,
                                    unencoded_active_tracks=unencoded_active,
                                )
                                tracks = self._reid.remap_tracks(tracks)
                        batch_items = [
                            ObservationBatchItem(
                                track_id=trk.track_id,
                                cam_id=self.config.cam_id,
                                class_label=self._labels.label_for(trk.class_id),
                                frame_idx=obs_frame_idx,
                                ts_ms=obs_ts_ms,
                                bbox_xyxy=box,
                                conf=trk.conf,
                                embedding=emb,
                                thumbnail_jpeg=thumb,
                                recovered=recovered,
                            )
                            for trk, box, emb, thumb, recovered in zip(
                                selected_tracks,
                                obs_boxes,
                                embeddings,
                                self._thumbnails_for(selected_crops),
                                obs_recovered,
                                strict=True,
                            )
                        ]
                        indexed_count = self._upsert_observations(batch_items)
                    except Exception:
                        self._record_indexing_outcome(False)
                        raise
                    if batch_items:
                        self._record_indexing_outcome(True)
                    with self._reid_lock:
                        for trk in selected_tracks:
                            self._last_indexed_frame[int(trk.track_id)] = frame.frame_idx
                        if len(self._last_indexed_frame) > 4096:
                            prune_before = frame.frame_idx - max(cooldown * 4, 500)
                            for k in [
                                cid
                                for cid, lf in self._last_indexed_frame.items()
                                if lf < prune_before
                            ]:
                                self._last_indexed_frame.pop(k, None)
                elif self._reid is not None:
                    with self._reid_lock:
                        self._reid.resolve_and_update(
                            [],
                            np.empty((0, self.config.embedding_dim), dtype=np.float32),
                            frame_idx=frame.frame_idx,
                            frame_wh=(w, h),
                            live_raw_ids=live_offset_ids,
                            unencoded_active_tracks=unencoded_active,
                        )
                        tracks = self._reid.remap_tracks(tracks)
            elif self._reid is not None:
                with self._reid_lock:
                    tracks = self._reid.remap_tracks(tracks)

            if tracks:
                self._max_emitted_track_id = max(
                    self._max_emitted_track_id,
                    *(int(trk.track_id) for trk in tracks),
                )

        # Encode MJPEG only when subscribers exist (or always_publish_jpeg=True).
        jpeg_bytes: bytes | None = None
        if self._publish_jpeg and (self._always_publish_jpeg or self._live_hub.has_subscribers):
            ok, buf = cv2.imencode(".jpg", frame.frame_bgr)
            if ok:
                jpeg_bytes = buf.tobytes()

        self._live_hub.publish(
            {
                "cam_id": self.config.cam_id,
                "frame_idx": frame.frame_idx,
                "ts_ms": frame.ts_ms,
                "track_count": len(tracks),
                "gate_reason": gate_decision.reason,
            },
            jpeg_bytes=jpeg_bytes,
        )

        return HotPathFrameResult(
            frame_idx=frame.frame_idx,
            ts_ms=frame.ts_ms,
            ran_grounder=ran_grounder,
            gate_reason=gate_decision.reason,
            tracks=tuple(tracks),
            indexed_count=indexed_count,
            detection_frame_idx=obs_frame_idx if ran_grounder else None,
            # Re-ID remaps ids but preserves order, so the flags still line up with `tracks`.
            recovered_track_ids=frozenset(
                int(trk.track_id) for trk, flag in zip(tracks, recovered_flags, strict=True) if flag
            ),
        )

    def _warp_detections_since(
        self,
        detections: Sequence[Any],
        *,
        source_frame_idx: int,
        frame_wh: tuple[int, int],
    ) -> list[tuple[tuple[float, float, float, float], float, str]]:
        """Project async detections forward from `source_frame_idx` via accumulated CMC warps."""
        return [
            (box, conf, label)
            for _src, box, conf, label in self._project_detections_since(
                detections, source_frame_idx=source_frame_idx, frame_wh=frame_wh
            )
        ]

    def _camera_affine_since(self, source_frame_idx: int) -> np.ndarray:
        """Accumulated 2x3 CMC warp from `source_frame_idx` to the newest frame in history."""
        mat = np.eye(3, dtype=np.float64)
        for fidx, warp in self._cmc_warp_history:
            if fidx <= source_frame_idx or warp is None:
                continue
            w_arr = np.asarray(warp, dtype=np.float64)
            if w_arr.shape != (2, 3) or not np.isfinite(w_arr).all():
                continue
            step = np.vstack([w_arr, np.array([[0.0, 0.0, 1.0]], dtype=np.float64)])
            mat = step @ mat
        return mat[:2, :]

    def _project_detections_since(
        self,
        detections: Sequence[Any],
        *,
        source_frame_idx: int,
        frame_wh: tuple[int, int],
    ) -> list[tuple[int, _Box, float, str]]:
        """Like `_warp_detections_since`, keeping each survivor's index into `detections`."""
        if (
            len(self._cmc_warp_history) == self._cmc_warp_history.maxlen
            and self._cmc_warp_history
            and self._cmc_warp_history[0][0] > source_frame_idx + 1
        ):
            self._logger.warning(
                "CMC warp history truncated before async detection arrived; "
                "compensation may be partial",
                cam_id=self.config.cam_id,
                frame_id=source_frame_idx,
            )
        affine = self._camera_affine_since(source_frame_idx)
        has_transform = not np.allclose(affine, np.eye(2, 3, dtype=np.float64), atol=1e-6)
        w, h = float(frame_wh[0]), float(frame_wh[1])
        projected: list[tuple[int, _Box, float, str]] = []
        for src_idx, det in enumerate(detections):
            x1, y1, x2, y2 = (float(v) for v in det.xyxy)
            if has_transform:
                pts = np.array(
                    [[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]],
                    dtype=np.float64,
                )
                warped = pts @ affine.T
                x1 = float(np.min(warped[:, 0]))
                y1 = float(np.min(warped[:, 1]))
                x2 = float(np.max(warped[:, 0]))
                y2 = float(np.max(warped[:, 1]))
            x1_c = max(0.0, min(w - 1.0, x1))
            y1_c = max(0.0, min(h - 1.0, y1))
            x2_c = max(0.0, min(w, x2))
            y2_c = max(0.0, min(h, y2))
            if x2_c - x1_c >= 1.0 and y2_c - y1_c >= 1.0:
                projected.append(
                    (src_idx, (x1_c, y1_c, x2_c, y2_c), float(det.conf), str(det.label))
                )
        return projected

    def run_source(
        self,
        source: VideoSourceProtocol,
        prompts: Sequence[str],
        *,
        max_frames: int | None = None,
        score_threshold: float = 0.25,
    ) -> HotPathSummary:
        """Consume frames from a VideoSourceProtocol and return aggregate statistics."""
        self._validate_prompts(prompts)
        frames_read = 0
        keyframe_ground_calls = 0
        motion_skips = 0
        tracks_emitted = 0
        embeddings_indexed = 0
        async_start_indexed = int(self.async_embed_stats().get("indexed_total", 0))

        for frame in source:
            if max_frames is not None and frames_read >= max_frames:
                break
            res = self.process_frame(frame, prompts, score_threshold=score_threshold)
            frames_read += 1
            if res.ran_grounder:
                keyframe_ground_calls += 1
            if res.gate_reason == "static_skip":
                motion_skips += 1
            tracks_emitted += len(res.tracks)
            embeddings_indexed += res.indexed_count

        with self._lock:
            ae = self._async_embedder
        if ae is not None:
            ae.drain(timeout_sec=5.0)
            embed_err = ae.pop_last_error()
            if embed_err is not None:
                raise embed_err
            async_end_indexed = int(ae.stats().get("indexed_total", 0))
            embeddings_indexed += max(0, async_end_indexed - async_start_indexed)

        return HotPathSummary(
            frames_read=frames_read,
            keyframe_ground_calls=keyframe_ground_calls,
            motion_skips=motion_skips,
            tracks_emitted=tracks_emitted,
            embeddings_indexed=embeddings_indexed,
        )
