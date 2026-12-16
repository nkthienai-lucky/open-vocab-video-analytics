"""FastAPI Query/Stream/LiveFrameHub service for open-vocab-video-analytics."""

from __future__ import annotations

import asyncio
import base64
import math
import signal
import threading
import time
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import Future
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, field
from types import FrameType
from typing import Any, Literal

import cv2
from cv_edge_sdk.observability import PrometheusMetricsBuilder
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ov_analytics.adapters.protocols import BaseEmbeddingEncoder
from ov_analytics.api.stream_worker import (
    RtspStreamManager,
    validate_score_threshold,
    validate_stream_prompts,
)
from ov_analytics.errors import OV_ERROR_REGISTRY, ov_error, scrub_ov_secrets
from ov_analytics.index.semantic_store import SemanticVideoIndex, encoder_identity
from ov_analytics.pipeline.async_vlm_worker import AsyncVlmWorker
from ov_analytics.pipeline.multi_stream import MultiStreamEdgePool
from ov_analytics.runtime import GpuMemoryProbe, VramBudgetGovernor
from ov_analytics.schemas import NaturalLanguageQuery, QueryMatch, VlmVerificationOutput


class _StrictApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class HealthResponse(_StrictApiModel):
    status: Literal["ok"] = "ok"
    cam_id: str
    observations: int
    tracks: int
    vlm_verifications: int
    vram_used_mb: int | None
    hard_ceiling_mb: int | None
    stream_running: bool


class QueryResponse(_StrictApiModel):
    query_text: str
    matches: list[QueryMatch]


class LiveSnapshotResponse(_StrictApiModel):
    seq: int
    payload: dict[str, Any] | None


class PromptUpdateRequest(_StrictApiModel):
    prompts: list[str] = Field(min_length=1, max_length=64)
    score_threshold: float | None = None

    @field_validator("score_threshold", mode="before")
    @classmethod
    def _reject_bool_or_nan(cls, value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("score_threshold must be numeric")
        f_val = float(value)
        if not math.isfinite(f_val) or f_val < 0.0 or f_val > 1.0:
            raise ValueError("score_threshold must be in [0.0, 1.0]")
        return f_val


class StreamStatusResponse(_StrictApiModel):
    attached: bool
    running: bool
    source_uri: str | None = None
    prompts: list[str] = Field(default_factory=list)
    score_threshold: float | None = None
    frames_processed: int = 0
    keyframe_ground_calls: int = 0
    motion_skips: int = 0
    embeddings_indexed: int = 0
    last_frame_idx: int | None = None
    last_ts_ms: int | None = None
    last_frame_age_sec: float | None = None
    frame_in_flight_sec: float | None = None
    uptime_sec: float = 0.0
    buffered_frames: int = 0
    consecutive_errors: int = 0
    grounder_consecutive_failures: int = 0
    keyframe_consecutive_failures: int = 0
    indexing_consecutive_failures: int = 0
    reconnect_count: int = 0
    reconnecting: bool = False
    error_counts: dict[str, int] = Field(default_factory=dict)
    last_error: str | None = None
    stream_wall_fps: float = 0.0
    pipeline_compute_fps: float = 0.0
    mean_compute_ms: float = 0.0
    p95_compute_ms: float = 0.0
    p99_compute_ms: float = 0.0
    capture_dropped_frames: int = 0


class BatcherStatusResponse(_StrictApiModel):
    running: bool = False
    total_requests: int = 0
    batches_dispatched: int = 0
    mean_batch_size: float = 0.0
    max_batch_size: int = 1
    max_batch_wait_ms: float = 0.0


class MultiStreamStatusResponse(_StrictApiModel):
    total_streams: int = 0
    running_streams: int = 0
    aggregate_compute_fps: float = 0.0
    aggregate_wall_fps: float = 0.0
    total_frames_processed: int = 0
    total_capture_dropped_frames: int = 0
    batcher: BatcherStatusResponse | None = None
    streams: dict[str, StreamStatusResponse] = Field(default_factory=dict)


class ReadinessResponse(_StrictApiModel):
    status: Literal["ready", "not_ready"]
    reasons: list[str]
    stream_running: bool
    vlm_running: bool | None
    vlm_queue_pending: int
    vlm_dropped: int
    vram_used_mb: int | None
    safe_vram_ceiling_mb: int | None


class EventVerifyRequest(_StrictApiModel):
    event_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=512)
    max_frames: int = Field(default=4, ge=1, le=32)

    @field_validator("event_id", "question")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank")
        return cleaned


class EventVerifyQueuedResponse(_StrictApiModel):
    event_id: str
    status: Literal["queued"] = "queued"


class VlmVerificationStatusResponse(_StrictApiModel):
    event_id: str
    status: Literal["completed", "pending"]
    result: VlmVerificationOutput | None = None


@dataclass
class ServiceState:
    """Shared dependency container wired into FastAPI app.state."""

    cam_id: str
    index: SemanticVideoIndex
    text_encoder: BaseEmbeddingEncoder
    live_hub: LiveFrameHub
    stream_manager: RtspStreamManager | None = None
    stream_pool: MultiStreamEdgePool | None = None
    vlm_worker: AsyncVlmWorker | None = None
    governor: VramBudgetGovernor | None = None
    probe: GpuMemoryProbe | None = None
    manage_lifecycle: bool = True
    # /readyz reports `grounder_failing` once this many grounding attempts in a row have failed,
    # `stream_frames_failing` once this many keyframes in a row have raised, and
    # `indexing_failing` once this many async embed/index jobs in a row have failed.
    grounder_failure_threshold: int = 3
    # /readyz reports `stream_stalled:<cam>` when a running stream has not completed a frame for
    # `stream_stall_after_sec`, or has no first frame `stream_startup_grace_sec` after start. A
    # frame that is being processed gets `stream_slow_frame_sec` instead: the first frame to need
    # a lazily loaded model includes the load.
    stream_stall_after_sec: float = 10.0
    stream_startup_grace_sec: float = 60.0
    stream_slow_frame_sec: float = 60.0
    _event_lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _event_futures: dict[str, Future[VlmVerificationOutput]] = field(
        default_factory=dict, init=False, repr=False
    )
    _shutdown_event: threading.Event = field(
        default_factory=threading.Event, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if (
            isinstance(self.grounder_failure_threshold, bool)
            or not isinstance(self.grounder_failure_threshold, int)
            or self.grounder_failure_threshold < 1
        ):
            raise ValueError(
                "grounder_failure_threshold must be int >= 1, got "
                f"{self.grounder_failure_threshold!r}"
            )
        for name in (
            "stream_stall_after_sec",
            "stream_startup_grace_sec",
            "stream_slow_frame_sec",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f"{name} must be finite > 0.0, got {value!r}")
        if self.text_encoder.dim != self.index.dim:
            raise ov_error(
                "CV_QUERY_002",
                f"text_encoder dim ({self.text_encoder.dim}) != index dim ({self.index.dim})",
            )
        if self.stream_manager is not None:
            if self.stream_manager.pipeline.live_hub is not self.live_hub:
                raise ov_error(
                    "CV_QUERY_002",
                    "stream_manager.pipeline.live_hub must match ServiceState.live_hub",
                )
            if self.stream_manager.pipeline.index is not self.index:
                raise ov_error(
                    "CV_QUERY_002",
                    "stream_manager.pipeline.index must match ServiceState.index",
                )
        if self.vlm_worker is not None and self.vlm_worker.index is not self.index:
            raise ov_error(
                "CV_QUERY_002",
                "vlm_worker.index must match ServiceState.index",
            )
        if (
            self.stream_pool is not None
            and self.stream_pool.index is not None
            and self.stream_pool.index is not self.index
        ):
            raise ov_error(
                "CV_QUERY_002",
                "stream_pool.index must match ServiceState.index",
            )


def _is_stalled(state: ServiceState, stream_status: dict[str, Any]) -> bool:
    if not stream_status.get("running", False):
        return False
    in_flight = stream_status.get("frame_in_flight_sec")
    if in_flight is not None:
        return float(in_flight) > state.stream_slow_frame_sec
    age = stream_status.get("last_frame_age_sec")
    if age is not None:
        return float(age) > state.stream_stall_after_sec
    return float(stream_status.get("uptime_sec", 0.0)) > state.stream_startup_grace_sec


def _error_status_code(code_str: str) -> int:
    meta = OV_ERROR_REGISTRY.get(code_str)
    if meta is not None and meta.http_status is not None:
        return int(meta.http_status)
    return 500


def _error_payload(
    code: str, message: str, details: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "error_code": code,
        "message": str(scrub_ov_secrets(message)),
        "details": scrub_ov_secrets(details) if details is not None else {},
    }


def _execute_query(state: ServiceState, query: NaturalLanguageQuery) -> QueryResponse:
    q_embs = state.text_encoder.encode_text([query.query_text])
    if q_embs.ndim != 2 or q_embs.shape[0] < 1:
        raise ov_error("CV_QUERY_002", f"Unexpected text embedding shape: {q_embs.shape}")
    identity = encoder_identity(state.text_encoder)
    if identity is not None:
        state.index.bind_encoder(*identity)
    scale = getattr(state.text_encoder, "logit_scale", None)
    bias = getattr(state.text_encoder, "logit_bias", None)
    if (
        isinstance(scale, (int, float))
        and not isinstance(scale, bool)
        and isinstance(bias, (int, float))
        and not isinstance(bias, bool)
    ):
        target_cal = (float(scale), float(bias))
        if getattr(state.index, "calibration", None) != target_cal:
            state.index.set_calibration(*target_cal)
    matches = state.index.query(query, q_embs[0])
    return QueryResponse(query_text=query.query_text, matches=matches)


@contextmanager
def _set_on_exit_signal(loop: asyncio.AbstractEventLoop, event: threading.Event) -> Iterator[None]:
    """Set `event` when SIGINT/SIGTERM arrives, then run the handler that was already installed.

    uvicorn waits for in-flight responses to finish before it runs lifespan shutdown, so a
    streaming response that only ends on lifespan shutdown would block the exit forever.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    installed: list[tuple[signal.Signals, Any, Any]] = []
    for signum in (signal.SIGINT, signal.SIGTERM):
        previous = signal.getsignal(signum)
        if not callable(previous):
            continue

        def _handler(received: int, frame: FrameType | None, previous: Any = previous) -> None:
            # Not set inline: Event.set() takes a lock the interrupted code may be holding.
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(event.set)
            previous(received, frame)

        signal.signal(signum, _handler)
        installed.append((signum, _handler, previous))
    try:
        yield
    finally:
        for signum, handler, previous in installed:
            if signal.getsignal(signum) is handler:
                signal.signal(signum, previous)


def create_app(state: ServiceState) -> FastAPI:
    """Build configured FastAPI application bound to ServiceState."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        state._shutdown_event.clear()
        try:
            with _set_on_exit_signal(asyncio.get_running_loop(), state._shutdown_event):
                yield
        finally:
            state._shutdown_event.set()
            if state.manage_lifecycle:
                try:
                    try:
                        try:
                            if state.stream_pool is not None:
                                await run_in_threadpool(state.stream_pool.stop_all)
                        finally:
                            if state.stream_manager is not None:
                                await run_in_threadpool(state.stream_manager.stop)
                    finally:
                        if state.vlm_worker is not None:
                            await run_in_threadpool(state.vlm_worker.stop)
                finally:
                    await run_in_threadpool(state.index.close)

    app = FastAPI(
        title="Open-Vocab Video Analytics API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.service = state

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        status_code = _error_status_code(exc.code_str)
        raw_details = dict(exc.details) if exc.details is not None else {}
        return JSONResponse(
            status_code=status_code,
            content=_error_payload(exc.code_str, exc.message, raw_details),
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        path = request.url.path
        err_code = (
            "CV_GROUND_003"
            if (path.endswith("/stream/prompts") or path.endswith("/events/verify"))
            else "CV_QUERY_001"
        )
        return JSONResponse(
            status_code=400,
            content=_error_payload(
                err_code,
                f"Invalid request payload for {path}",
                {"errors": [str(err.get("msg", err)) for err in exc.errors()]},
            ),
        )

    @app.get("/healthz", response_model=HealthResponse)
    def healthz() -> HealthResponse:
        vram_used = state.probe.used_vram_mb() if state.probe is not None else None
        hard_ceiling = state.governor.config.hard_ceiling_mb if state.governor is not None else None
        pool_running = (
            bool(state.stream_pool.status().get("running_streams", 0) > 0)
            if state.stream_pool is not None
            else False
        )
        single_running = (
            state.stream_manager.is_running if state.stream_manager is not None else False
        )
        return HealthResponse(
            cam_id=state.cam_id,
            observations=state.index.observation_count(),
            tracks=state.index.track_count(),
            vlm_verifications=state.index.vlm_verification_count(),
            vram_used_mb=vram_used,
            hard_ceiling_mb=hard_ceiling,
            stream_running=single_running or pool_running,
        )

    @app.get("/readyz", response_model=ReadinessResponse)
    def readyz() -> ReadinessResponse:
        reasons: list[str] = []
        if state._shutdown_event.is_set():
            reasons.append("service_shutting_down")

        stream_running = False
        if state.stream_manager is not None:
            st = state.stream_manager.status()
            stream_running = bool(st.get("running", False))
            if not stream_running:
                reasons.append("stream_not_running")
            if bool(st.get("reconnecting", False)):
                reasons.append("stream_reconnecting")
            if int(st.get("consecutive_errors", 0)) > 0:
                reasons.append("stream_consecutive_errors")
            if int(st.get("grounder_consecutive_failures", 0)) >= state.grounder_failure_threshold:
                reasons.append("grounder_failing")
            elif int(st.get("keyframe_consecutive_failures", 0)) >= (
                state.grounder_failure_threshold
            ):
                reasons.append("stream_frames_failing")
            if int(st.get("indexing_consecutive_failures", 0)) >= state.grounder_failure_threshold:
                reasons.append("indexing_failing")
            if _is_stalled(state, st):
                reasons.append(f"stream_stalled:{state.stream_manager.pipeline.config.cam_id}")

        if state.stream_pool is not None:
            pst = state.stream_pool.status()
            pool_running_count = int(pst.get("running_streams", 0))
            if pool_running_count > 0:
                stream_running = True
            if int(pst.get("total_streams", 0)) == 0:
                reasons.append("pool_empty")
            elif pool_running_count == 0:
                reasons.append("pool_streams_not_running")
            for cid, sub_st in dict(pst.get("streams") or {}).items():
                if not bool(sub_st.get("running", False)):
                    reasons.append(f"stream_not_running:{cid}")
                if bool(sub_st.get("reconnecting", False)):
                    reasons.append(f"stream_reconnecting:{cid}")
                if int(sub_st.get("consecutive_errors", 0)) > 0:
                    reasons.append(f"stream_consecutive_errors:{cid}")
                grounder_failures = int(sub_st.get("grounder_consecutive_failures", 0))
                if grounder_failures >= state.grounder_failure_threshold:
                    reasons.append(f"grounder_failing:{cid}")
                elif int(sub_st.get("keyframe_consecutive_failures", 0)) >= (
                    state.grounder_failure_threshold
                ):
                    reasons.append(f"stream_frames_failing:{cid}")
                indexing_failures = int(sub_st.get("indexing_consecutive_failures", 0))
                if indexing_failures >= state.grounder_failure_threshold:
                    reasons.append(f"indexing_failing:{cid}")
                if _is_stalled(state, sub_st):
                    reasons.append(f"stream_stalled:{cid}")

        vlm_running: bool | None = None
        vlm_queue_pending = 0
        vlm_dropped = 0
        if state.vlm_worker is not None:
            v_stats = state.vlm_worker.stats()
            vlm_running = bool(v_stats["running"])
            vlm_queue_pending = int(v_stats["pending"])
            vlm_dropped = int(v_stats["dropped"])
            if not vlm_running:
                reasons.append("vlm_worker_not_running")

        vram_used = state.probe.used_vram_mb() if state.probe is not None else None
        safe_ceiling = (
            state.governor.config.physical_vram_mb - state.governor.config.driver_safety_margin_mb
            if state.governor is not None
            else None
        )
        if vram_used is not None and safe_ceiling is not None and vram_used > safe_ceiling:
            reasons.append(f"vram_exceeded:{vram_used}>{safe_ceiling}")

        payload = ReadinessResponse(
            status="ready" if not reasons else "not_ready",
            reasons=reasons,
            stream_running=stream_running,
            vlm_running=vlm_running,
            vlm_queue_pending=vlm_queue_pending,
            vlm_dropped=vlm_dropped,
            vram_used_mb=vram_used,
            safe_vram_ceiling_mb=safe_ceiling,
        )
        if reasons:
            return JSONResponse(  # type: ignore[return-value]
                status_code=503,
                content=payload.model_dump(),
            )
        return payload

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> PlainTextResponse:
        labels = {"cam_id": state.cam_id}
        mb = PrometheusMetricsBuilder()
        mb.add_gauge("ov_index_tracks", state.index.track_count(), labels=labels)
        mb.add_gauge("ov_index_observations", state.index.observation_count(), labels=labels)
        mb.add_gauge(
            "ov_index_vlm_verifications", state.index.vlm_verification_count(), labels=labels
        )

        if state.stream_manager is not None:
            st = state.stream_manager.status()
            mb.add_gauge("ov_stream_running", 1 if st.get("running") else 0, labels=labels)
            mb.add_gauge(
                "ov_stream_reconnecting", 1 if st.get("reconnecting") else 0, labels=labels
            )
            mb.add_counter(
                "ov_stream_frames_processed_total",
                int(st.get("frames_processed", 0)),
                labels=labels,
            )
            mb.add_counter(
                "ov_stream_keyframe_ground_calls_total",
                int(st.get("keyframe_ground_calls", 0)),
                labels=labels,
            )
            mb.add_counter(
                "ov_stream_motion_skips_total", int(st.get("motion_skips", 0)), labels=labels
            )
            mb.add_counter(
                "ov_stream_reconnects_total", int(st.get("reconnect_count", 0)), labels=labels
            )
            mb.add_gauge(
                "ov_stream_consecutive_errors", int(st.get("consecutive_errors", 0)), labels=labels
            )
            mb.add_gauge(
                "ov_stream_grounder_consecutive_failures",
                int(st.get("grounder_consecutive_failures", 0)),
                labels=labels,
            )
            mb.add_gauge(
                "ov_stream_pipeline_compute_fps",
                float(st.get("pipeline_compute_fps", 0.0)),
                labels=labels,
            )
            mb.add_gauge("ov_stream_wall_fps", float(st.get("stream_wall_fps", 0.0)), labels=labels)
            mb.add_gauge(
                "ov_stream_mean_compute_ms", float(st.get("mean_compute_ms", 0.0)), labels=labels
            )
            mb.add_gauge(
                "ov_stream_p95_compute_ms", float(st.get("p95_compute_ms", 0.0)), labels=labels
            )
            mb.add_gauge(
                "ov_stream_p99_compute_ms", float(st.get("p99_compute_ms", 0.0)), labels=labels
            )
            mb.add_counter(
                "ov_stream_capture_dropped_total",
                int(st.get("capture_dropped_frames", 0)),
                labels=labels,
            )

        if state.stream_pool is not None:
            pst = state.stream_pool.status()
            mb.add_gauge(
                "ov_pool_streams_running", int(pst.get("running_streams", 0)), labels=labels
            )
            mb.add_gauge(
                "ov_pool_aggregate_compute_fps",
                float(pst.get("aggregate_compute_fps", 0.0)),
                labels=labels,
            )
            batcher_st = pst.get("batcher")
            if isinstance(batcher_st, dict):
                mb.add_gauge(
                    "ov_pool_batcher_mean_batch_size",
                    float(batcher_st.get("mean_batch_size", 0.0)),
                    labels=labels,
                )

        if state.vlm_worker is not None:
            vst = state.vlm_worker.stats()
            mb.add_gauge("ov_vlm_running", 1 if vst.get("running") else 0, labels=labels)
            mb.add_gauge("ov_vlm_queue_pending", int(vst.get("pending", 0)), labels=labels)
            mb.add_counter("ov_vlm_submitted_total", int(vst.get("submitted", 0)), labels=labels)
            mb.add_counter("ov_vlm_completed_total", int(vst.get("completed", 0)), labels=labels)
            mb.add_counter("ov_vlm_failed_total", int(vst.get("failed", 0)), labels=labels)
            mb.add_counter("ov_vlm_dropped_total", int(vst.get("dropped", 0)), labels=labels)
            mb.add_gauge(
                "ov_vlm_mean_latency_ms", float(vst.get("mean_latency_ms", 0.0)), labels=labels
            )
            mb.add_gauge(
                "ov_vlm_mean_infer_latency_ms",
                float(vst.get("mean_infer_latency_ms", 0.0)),
                labels=labels,
            )
            mb.add_gauge("ov_vlm_last_load_ms", float(vst.get("last_load_ms", 0.0)), labels=labels)

        if state.probe is not None:
            mb.add_gauge("ov_vram_used_mb", int(state.probe.used_vram_mb()), labels=labels)
        if state.governor is not None:
            mb.add_gauge(
                "ov_vram_hard_ceiling_mb",
                int(state.governor.config.hard_ceiling_mb),
                labels=labels,
            )
            mb.add_gauge(
                "ov_vram_resident_hot_mb",
                int(state.governor.resident_mb_for("hot")),
                labels=labels,
            )
            mb.add_gauge(
                "ov_vram_resident_mask_mb",
                int(state.governor.resident_mb_for("mask")),
                labels=labels,
            )
            mb.add_gauge(
                "ov_vram_resident_vlm_mb",
                int(state.governor.resident_mb_for("vlm")),
                labels=labels,
            )

        return PlainTextResponse(
            content=mb.render(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get(
        "/api/v1/observations/thumbnail",
        response_class=Response,
        responses={200: {"content": {"image/jpeg": {}}}, 404: {}},
    )
    async def observation_thumbnail(uid: str) -> Response:
        jpeg = await run_in_threadpool(state.index.get_thumbnail, uid)
        if jpeg is None:
            raise HTTPException(status_code=404, detail="No thumbnail stored for this observation")
        return Response(content=jpeg, media_type="image/jpeg")

    @app.post("/api/v1/query", response_model=QueryResponse)
    async def query_index(payload: NaturalLanguageQuery) -> QueryResponse:
        return await run_in_threadpool(_execute_query, state, payload)

    @app.get("/api/v1/live/snapshot", response_model=LiveSnapshotResponse)
    def live_snapshot(include_frame: bool = Query(default=True)) -> LiveSnapshotResponse:
        seq, snap = state.live_hub.snapshot(include_frame=include_frame)
        if (
            include_frame
            and snap is not None
            and "jpeg_b64" not in snap
            and state.stream_manager is not None
        ):
            latest_frames = state.stream_manager.latest_clip_frames(max_frames=1)
            if latest_frames:
                ok, buf = cv2.imencode(".jpg", latest_frames[-1])
                if ok:
                    snap["jpeg_b64"] = base64.b64encode(buf.tobytes()).decode("ascii")
        return LiveSnapshotResponse(seq=seq, payload=snap)

    @app.get("/api/v1/live/mjpeg")
    async def live_mjpeg(
        request: Request,
        max_frames: int | None = Query(default=None, ge=1, le=10000),
        timeout_sec: float = Query(default=1.0, gt=0.0, le=10.0),
    ) -> StreamingResponse:
        async def _frame_stream() -> AsyncIterator[bytes]:
            last_seq = 0
            emitted = 0
            idle_since = time.monotonic()
            slice_timeout = min(float(timeout_sec), 0.5)

            with state.live_hub.subscribe():
                while not state._shutdown_event.is_set():
                    if await request.is_disconnected():
                        break
                    new_seq, jpeg_bytes = await run_in_threadpool(
                        state.live_hub.wait_for_jpeg,
                        last_seq,
                        slice_timeout,
                    )
                    if new_seq > last_seq:
                        # Advance sequence even when jpeg_bytes is None so MJPEG never busy-spins.
                        last_seq = new_seq
                        if jpeg_bytes is not None:
                            idle_since = time.monotonic()
                            emitted += 1
                            yield (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpeg_bytes)}\r\n\r\n".encode("ascii")
                                + jpeg_bytes
                                + b"\r\n"
                            )
                            if max_frames is not None and emitted >= max_frames:
                                break
                            continue
                        if max_frames is None or (time.monotonic() - idle_since) < float(
                            timeout_sec
                        ):
                            continue

                    if max_frames is not None and (time.monotonic() - idle_since) >= float(
                        timeout_sec
                    ):
                        break

        return StreamingResponse(
            _frame_stream(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/api/v1/stream/status", response_model=StreamStatusResponse)
    def stream_status() -> StreamStatusResponse:
        if state.stream_manager is None:
            return StreamStatusResponse(attached=False, running=False)
        return StreamStatusResponse(**state.stream_manager.status())

    @app.get("/api/v1/streams/status", response_model=MultiStreamStatusResponse)
    def multi_stream_status() -> MultiStreamStatusResponse:
        if state.stream_pool is not None:
            pst = state.stream_pool.status()
            return MultiStreamStatusResponse(
                total_streams=int(pst["total_streams"]),
                running_streams=int(pst["running_streams"]),
                aggregate_compute_fps=float(pst["aggregate_compute_fps"]),
                aggregate_wall_fps=float(pst["aggregate_wall_fps"]),
                total_frames_processed=int(pst["total_frames_processed"]),
                total_capture_dropped_frames=int(pst["total_capture_dropped_frames"]),
                batcher=(
                    BatcherStatusResponse(**pst["batcher"])
                    if isinstance(pst.get("batcher"), dict)
                    else None
                ),
                streams={
                    cid: StreamStatusResponse(**sub_st) for cid, sub_st in pst["streams"].items()
                },
            )
        if state.stream_manager is not None:
            st = state.stream_manager.status()
            return MultiStreamStatusResponse(
                total_streams=1,
                running_streams=1 if bool(st.get("running", False)) else 0,
                aggregate_compute_fps=float(st.get("pipeline_compute_fps", 0.0)),
                aggregate_wall_fps=float(st.get("stream_wall_fps", 0.0)),
                total_frames_processed=int(st.get("frames_processed", 0)),
                total_capture_dropped_frames=int(st.get("capture_dropped_frames", 0)),
                batcher=None,
                streams={state.cam_id: StreamStatusResponse(**st)},
            )
        return MultiStreamStatusResponse()

    @app.post("/api/v1/stream/prompts", response_model=StreamStatusResponse)
    def update_prompts(payload: PromptUpdateRequest) -> StreamStatusResponse:
        cleaned = validate_stream_prompts(payload.prompts)
        threshold = (
            validate_score_threshold(payload.score_threshold)
            if payload.score_threshold is not None
            else None
        )
        if state.stream_manager is None:
            return JSONResponse(  # type: ignore[return-value]
                status_code=503,
                content=_error_payload("CV_INGEST_001", "No active stream manager attached"),
            )
        updated = state.stream_manager.update_prompts(cleaned, score_threshold=threshold)
        return StreamStatusResponse(**updated)

    @app.post("/api/v1/events/verify", status_code=202, response_model=EventVerifyQueuedResponse)
    def verify_event(payload: EventVerifyRequest) -> EventVerifyQueuedResponse:
        if state.vlm_worker is None:
            raise ov_error("CV_VLM_002", "AsyncVlmWorker is not configured for verification")
        if state.stream_manager is None:
            raise ov_error("CV_GROUND_003", "No stream manager attached for frame buffering")

        frames = state.stream_manager.latest_clip_frames(max_frames=payload.max_frames)
        if not frames:
            raise ov_error(
                "CV_GROUND_003",
                "Stream buffer is currently empty; cannot sample frames for VLM verification",
            )

        with state._event_lock:
            # Prune completed/persisted futures so unpolled event_ids never leak unboundedly.
            for stale_id in [
                eid
                for eid, stale_fut in state._event_futures.items()
                if stale_fut.done()
                and (
                    stale_fut.exception() is None
                    or state.index.get_vlm_verification(eid) is not None
                )
            ]:
                state._event_futures.pop(stale_id, None)
            while len(state._event_futures) >= 256:
                oldest_done = next(
                    (eid for eid, f in state._event_futures.items() if f.done()),
                    None,
                )
                if oldest_done is None:
                    break
                state._event_futures.pop(oldest_done, None)

            existing_db = state.index.get_vlm_verification(payload.event_id)
            if existing_db is not None or payload.event_id in state._event_futures:
                return JSONResponse(  # type: ignore[return-value]
                    status_code=409,
                    content=_error_payload(
                        "CV_QUERY_001",
                        f"Duplicate event_id '{payload.event_id}' already submitted or verified",
                    ),
                )
            fut = state.vlm_worker.submit(payload.event_id, frames, payload.question)
            state._event_futures[payload.event_id] = fut

        return EventVerifyQueuedResponse(event_id=payload.event_id, status="queued")

    @app.get("/api/v1/events/{event_id}", response_model=VlmVerificationStatusResponse)
    def get_event_verification(event_id: str) -> VlmVerificationStatusResponse:
        cleaned_id = event_id.strip()
        if not cleaned_id:
            raise ov_error("CV_QUERY_001", "event_id must not be blank")

        persisted = state.index.get_vlm_verification(cleaned_id)
        if persisted is not None:
            with state._event_lock:
                state._event_futures.pop(cleaned_id, None)
            return VlmVerificationStatusResponse(
                event_id=cleaned_id,
                status="completed",
                result=persisted,
            )

        with state._event_lock:
            fut = state._event_futures.get(cleaned_id)

        if fut is None:
            return JSONResponse(  # type: ignore[return-value]
                status_code=404,
                content=_error_payload("CV_QUERY_001", f"Event '{cleaned_id}' not found"),
            )

        if fut.done():
            exc = fut.exception()
            with state._event_lock:
                state._event_futures.pop(cleaned_id, None)
            if exc is not None:
                if isinstance(exc, AppError):
                    raise exc
                raise ov_error("CV_VLM_002", f"VLM verification failed for '{cleaned_id}': {exc}")
            # Re-read index in case persistence finished right between checks.
            persisted_after = state.index.get_vlm_verification(cleaned_id)
            if persisted_after is not None:
                return VlmVerificationStatusResponse(
                    event_id=cleaned_id,
                    status="completed",
                    result=persisted_after,
                )
            return VlmVerificationStatusResponse(
                event_id=cleaned_id,
                status="completed",
                result=fut.result(),
            )

        return JSONResponse(  # type: ignore[return-value]
            status_code=202,
            content=VlmVerificationStatusResponse(
                event_id=cleaned_id,
                status="pending",
                result=None,
            ).model_dump(),
        )

    return app
