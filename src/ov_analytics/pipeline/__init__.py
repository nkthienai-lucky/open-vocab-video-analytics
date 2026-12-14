"""Video processing pipelines for Hot Path, Mask Tracking, and Async VLM."""

from __future__ import annotations

from ov_analytics.pipeline.async_embedder import AsyncEmbedIndexWorker, EmbedIndexJob
from ov_analytics.pipeline.async_grounder import AsyncGroundResult, AsyncKeyframeGrounder
from ov_analytics.pipeline.async_vlm_worker import AsyncVlmWorker
from ov_analytics.pipeline.distillation import (
    DistillationSample,
    DistillationTrainer,
    DistilledEventStudent,
    EventEvalMetrics,
    compute_event_metrics,
    extract_clip_features,
    teacher_output_to_soft_prob,
)
from ov_analytics.pipeline.hot_path import (
    DynamicLabelRegistry,
    HotPathFrameResult,
    HotPathPipeline,
    HotPathSummary,
)
from ov_analytics.pipeline.multi_stream import BatchedGrounderProxy, MultiStreamEdgePool
from ov_analytics.pipeline.reid_recovery import (
    AppearanceReIdLinker,
    TrackAppearanceEntry,
)

__all__ = [
    "AppearanceReIdLinker",
    "AsyncEmbedIndexWorker",
    "AsyncGroundResult",
    "AsyncKeyframeGrounder",
    "AsyncVlmWorker",
    "BatchedGrounderProxy",
    "DistillationSample",
    "DistillationTrainer",
    "DistilledEventStudent",
    "DynamicLabelRegistry",
    "EmbedIndexJob",
    "EventEvalMetrics",
    "HotPathFrameResult",
    "HotPathPipeline",
    "HotPathSummary",
    "MultiStreamEdgePool",
    "TrackAppearanceEntry",
    "compute_event_metrics",
    "extract_clip_features",
    "teacher_output_to_soft_prob",
]
