"""Tier 1 HotPathPipeline integrating cv-edge-sdk MotionGate, UnifiedTracker, and Index."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import cv2
import numpy as np
from cv_edge_sdk.ingest.motion_gate import MotionGate
from cv_edge_sdk.ingest.protocol import VideoFrame, VideoSourceProtocol
from cv_edge_sdk.observability.logging import StructuredLogger, get_logger
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from cv_edge_sdk.tracking.tracker import UnifiedTracker
from cv_edge_sdk.tracking.types import RawDetection, TrackOutput

from ov_analytics.adapters.protocols import BaseEmbeddingEncoder, BaseOpenVocabGrounder
from ov_analytics.errors import OV_ERROR_REGISTRY, ov_error
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.runtime.vram_governor import VramBudgetGovernor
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


@dataclass(frozen=True, slots=True)
class HotPathSummary:
    """Aggregate execution statistics over a VideoSourceProtocol run."""

    frames_read: int
    keyframe_ground_calls: int
    motion_skips: int
    tracks_emitted: int
    embeddings_indexed: int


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
    ) -> None:
        if encoder.dim != config.embedding_dim or index.dim != config.embedding_dim:
            raise ov_error(
                "CV_QUERY_002",
                (
                    f"Embedding dimension mismatch: config={config.embedding_dim}, "
                    f"encoder={encoder.dim}, index={index.dim}"
                ),
            )
        self.config = config
        self._grounder = grounder
        self._encoder = encoder
        self._index = index
        self._governor = (
            governor if governor is not None else VramBudgetGovernor(config.vram_budget)
        )
        self._live_hub = live_hub if live_hub is not None else LiveFrameHub()
        self._logger = (
            logger if logger is not None else get_logger("hot_path", edge_node_id=config.cam_id)
        )
        self._publish_jpeg = bool(publish_jpeg)
        self._tracker_backend: Literal["auto", "rust", "python"] = tracker_backend
        self._lock = threading.RLock()
        self._track_id_offset = 0
        self._max_raw_track_id = 0

        self._motion_gate = MotionGate(config.motion_gate)
        self._tracker = UnifiedTracker(
            config.tracker,
            backend=self._tracker_backend,
            registry=OV_ERROR_REGISTRY,
        )
        self._labels = DynamicLabelRegistry()

    def reset_tracking(self) -> None:
        """Atomically reset MotionGate, UnifiedTracker, and label registry across scene cuts."""
        with self._lock:
            self._motion_gate.reset()
            self._tracker.reset()
            self._labels = DynamicLabelRegistry()
            self._track_id_offset += self._max_raw_track_id
            self._max_raw_track_id = 0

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
            x1 = max(0, min(w, int(round(trk.xyxy[0]))))
            y1 = max(0, min(h, int(round(trk.xyxy[1]))))
            x2 = max(0, min(w, int(round(trk.xyxy[2]))))
            y2 = max(0, min(h, int(round(trk.xyxy[3]))))
            if (x2 - x1) < 1 or (y2 - y1) < 1:
                continue
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            valid_tracks.append(trk)
            crops.append(crop)
        return valid_tracks, crops

    def process_frame(
        self,
        frame: VideoFrame,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> HotPathFrameResult:
        """Process a single VideoFrame through MotionGate, Grounder, Tracker, and Index."""
        valid_prompts = self._validate_prompts(prompts)
        h, w = frame.frame_bgr.shape[:2]

        with self._lock:
            gate_decision = self._motion_gate.evaluate(frame.frame_bgr)
            is_keyframe = (frame.frame_idx % self.config.keyframe_interval) == 0
            should_ground = gate_decision.reason in ("warmup", "periodic_refresh") or (
                gate_decision.should_run_detector and is_keyframe
            )

            ran_grounder = False
            indexed_count = 0
            raw_tracks: list[TrackOutput]

            if not should_ground:
                raw_tracks = self._tracker.predict_only(
                    frame.frame_idx,
                    frame.ts_ms,
                    frame_wh=(w, h),
                    is_stride_skip=True,
                )
            else:
                ran_grounder = True
                with self._governor.acquire_tier("hot"):
                    detections = self._grounder.ground(
                        frame.frame_bgr,
                        valid_prompts,
                        score_threshold=score_threshold,
                    )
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
                )

            if raw_tracks:
                self._max_raw_track_id = max(
                    self._max_raw_track_id,
                    *(int(trk.track_id) for trk in raw_tracks),
                )
            tracks = (
                [
                    replace(trk, track_id=int(trk.track_id) + self._track_id_offset)
                    for trk in raw_tracks
                ]
                if self._track_id_offset > 0
                else list(raw_tracks)
            )

            if ran_grounder:
                valid_tracks, crops = self._extract_valid_crops(frame.frame_bgr, tracks)
                if crops:
                    with self._governor.acquire_tier("hot"):
                        embeddings = self._encoder.encode_crops(crops)
                    for trk, emb in zip(valid_tracks, embeddings, strict=True):
                        self._index.upsert_observation(
                            track_id=trk.track_id,
                            cam_id=self.config.cam_id,
                            class_label=self._labels.label_for(trk.class_id),
                            frame_idx=frame.frame_idx,
                            ts_ms=frame.ts_ms,
                            bbox_xyxy=trk.xyxy,
                            conf=trk.conf,
                            embedding=emb,
                        )
                        indexed_count += 1

            jpeg_bytes: bytes | None = None
            if self._publish_jpeg:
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
            )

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

        return HotPathSummary(
            frames_read=frames_read,
            keyframe_ground_calls=keyframe_ground_calls,
            motion_skips=motion_skips,
            tracks_emitted=tracks_emitted,
            embeddings_indexed=embeddings_indexed,
        )
