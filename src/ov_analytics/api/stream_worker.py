"""Background RTSP/MP4 ingestion manager driving HotPathPipeline and frame buffering."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

import numpy as np
from cv_edge_sdk.ingest.protocol import VideoSourceProtocol
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.observability.logging import StructuredLogger, get_logger

from ov_analytics.errors import ov_error, scrub_ov_secrets
from ov_analytics.pipeline.hot_path import HotPathPipeline

# Errors caused by the setup (weights, prompts, model/index compatibility): every later frame
# would fail the same way, so they stop the stream instead of dropping the frame.
_CONFIG_ERROR_CODES = frozenset({"CV_GROUND_001", "CV_GROUND_003", "CV_MODEL_001", "CV_MODEL_004"})

_FrameOutcome = Literal["ok", "dropped", "exhausted", "stop"]


def _is_config_error(exc: Exception) -> bool:
    if not isinstance(exc, AppError):
        return False
    if exc.code_str == "CV_QUERY_002":
        # The code covers both a dimension/encoder mismatch and a NaN or zero-norm embedding
        # from one frame's crops. Only the latter reports `expected_dim` without a shape.
        details = exc.details or {}
        return "expected_dim" not in details or "actual_shape" in details
    return exc.code_str in _CONFIG_ERROR_CODES


def validate_stream_prompts(prompts: Sequence[str]) -> tuple[str, ...]:
    """Validate and normalize non-empty stream prompt list, raising CV_GROUND_003 on invalid."""
    if not prompts:
        raise ov_error(
            "CV_GROUND_003",
            "At least one non-empty prompt is required for stream processing",
        )
    if len(prompts) > 64:
        raise ov_error("CV_GROUND_003", f"Too many prompts ({len(prompts)} > 64)")
    cleaned: list[str] = []
    for idx, raw in enumerate(prompts):
        if not isinstance(raw, str) or not raw.strip():
            raise ov_error("CV_GROUND_003", f"prompts[{idx}] must be non-blank string")
        cleaned.append(raw.strip())
    return tuple(cleaned)


def validate_score_threshold(score_threshold: float) -> float:
    """Validate finite confidence score threshold in [0.0, 1.0]."""
    if (
        isinstance(score_threshold, bool)
        or not isinstance(score_threshold, (int, float))
        or not math.isfinite(float(score_threshold))
        or float(score_threshold) < 0.0
        or float(score_threshold) > 1.0
    ):
        raise ov_error(
            "CV_GROUND_003",
            f"score_threshold must be finite within [0.0, 1.0], got {score_threshold!r}",
        )
    return float(score_threshold)


class RtspStreamManager:
    """Thread-safe background VideoSourceProtocol -> HotPathPipeline ingestion loop."""

    def __init__(
        self,
        source: VideoSourceProtocol,
        pipeline: HotPathPipeline,
        *,
        source_uri: str | Path = "",
        prompts: Sequence[str] = ("object",),
        score_threshold: float = 0.25,
        max_frames: int | None = None,
        max_buffered_frames: int = 32,
        max_consecutive_retryable_errors: int = 8,
        retry_backoff_sec: float = 0.25,
        auto_reconnect: bool = False,
        max_reconnect_attempts: int | None = None,
        reconnect_initial_backoff_sec: float = 0.5,
        reconnect_max_backoff_sec: float = 30.0,
        logger: StructuredLogger | None = None,
        async_capture: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(max_buffered_frames, bool) or max_buffered_frames < 1:
            raise ValueError(f"max_buffered_frames must be >= 1, got {max_buffered_frames!r}")
        if (
            isinstance(max_consecutive_retryable_errors, bool)
            or max_consecutive_retryable_errors < 0
        ):
            raise ValueError(
                "max_consecutive_retryable_errors must be >= 0, got "
                f"{max_consecutive_retryable_errors!r}"
            )
        if max_frames is not None and (isinstance(max_frames, bool) or max_frames < 1):
            raise ValueError(f"max_frames must be >= 1 when set, got {max_frames!r}")
        if max_reconnect_attempts is not None and (
            isinstance(max_reconnect_attempts, bool)
            or not isinstance(max_reconnect_attempts, int)
            or max_reconnect_attempts < 1
        ):
            raise ValueError(
                f"max_reconnect_attempts must be >= 1 when set, got {max_reconnect_attempts!r}"
            )
        if (
            isinstance(reconnect_initial_backoff_sec, bool)
            or not isinstance(reconnect_initial_backoff_sec, (int, float))
            or not math.isfinite(float(reconnect_initial_backoff_sec))
            or float(reconnect_initial_backoff_sec) <= 0.0
        ):
            raise ValueError(
                "reconnect_initial_backoff_sec must be finite > 0.0, got "
                f"{reconnect_initial_backoff_sec!r}"
            )
        if (
            isinstance(reconnect_max_backoff_sec, bool)
            or not isinstance(reconnect_max_backoff_sec, (int, float))
            or not math.isfinite(float(reconnect_max_backoff_sec))
            or float(reconnect_max_backoff_sec) < float(reconnect_initial_backoff_sec)
        ):
            raise ValueError(
                "reconnect_max_backoff_sec must be finite >= reconnect_initial_backoff_sec, got "
                f"{reconnect_max_backoff_sec!r}"
            )

        self._source = source
        self._pipeline = pipeline
        self._safe_source_uri = str(scrub_ov_secrets(str(source_uri)))
        self._prompts = validate_stream_prompts(prompts)
        self._score_threshold = validate_score_threshold(score_threshold)
        if (
            isinstance(retry_backoff_sec, bool)
            or not isinstance(retry_backoff_sec, (int, float))
            or not math.isfinite(float(retry_backoff_sec))
            or float(retry_backoff_sec) < 0.0
        ):
            raise ValueError(f"retry_backoff_sec must be finite >= 0.0, got {retry_backoff_sec!r}")
        self._max_frames = max_frames
        self._max_consecutive_retryable_errors = int(max_consecutive_retryable_errors)
        self._retry_backoff_sec = max(0.01, float(retry_backoff_sec))
        self._auto_reconnect = bool(auto_reconnect)
        self._max_reconnect_attempts = max_reconnect_attempts
        self._reconnect_initial_backoff_sec = float(reconnect_initial_backoff_sec)
        self._reconnect_max_backoff_sec = float(reconnect_max_backoff_sec)
        self._async_capture = bool(async_capture)
        self._clock = clock
        self._logger = (
            logger
            if logger is not None
            else get_logger("rtsp_stream", edge_node_id=pipeline.config.cam_id)
        )

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False
        self._reconnecting = False
        self._reconnect_count = 0
        self._buffer: deque[np.ndarray] = deque(maxlen=int(max_buffered_frames))

        self._frames_processed = 0
        self._keyframe_ground_calls = 0
        self._motion_skips = 0
        self._embeddings_indexed = 0
        self._last_frame_idx: int | None = None
        self._last_ts_ms: int | None = None
        self._last_frame_at: float | None = None
        self._frame_started_at: float | None = None
        self._consecutive_errors = 0
        # Dropped frames in a row in this source session; bounded by the retry budget.
        self._frame_failure_streak = 0
        self._good_frame_streak = 0
        self._error_counts: dict[str, int] = {}
        self._last_error: str | None = None
        self._started_monotonic: float | None = None
        self._stopped_monotonic: float | None = None
        self._total_compute_sec = 0.0
        self._compute_ms_window: deque[float] = deque(maxlen=512)
        self._capture_dropped_frames = 0

    @property
    def pipeline(self) -> HotPathPipeline:
        return self._pipeline

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def update_prompts(
        self,
        prompts: Sequence[str],
        *,
        score_threshold: float | None = None,
        reset_tracking: bool = False,
    ) -> dict[str, Any]:
        """Atomically update active grounding prompts and optional score threshold."""
        cleaned = validate_stream_prompts(prompts)
        new_thresh = (
            validate_score_threshold(score_threshold) if score_threshold is not None else None
        )
        with self._lock:
            self._prompts = cleaned
            if new_thresh is not None:
                self._score_threshold = new_thresh
            if reset_tracking:
                self._pipeline.reset_tracking()
                self._buffer.clear()
        return self.status()

    def latest_clip_frames(self, max_frames: int = 4) -> list[np.ndarray]:
        """Return copies of up to `max_frames` uniformly sampled buffered BGR frames."""
        if isinstance(max_frames, bool) or max_frames < 1:
            raise ov_error("CV_GROUND_003", f"max_frames must be >= 1, got {max_frames!r}")
        k = int(max_frames)
        with self._lock:
            if not self._buffer:
                return []
            frames = list(self._buffer)
            n = len(frames)
            if n <= k:
                return [frame.copy() for frame in frames]
            if k == 1:
                return [frames[-1].copy()]
            indices = np.linspace(0, n - 1, num=k, dtype=int)
            return [frames[int(idx)].copy() for idx in indices]

    def start(self) -> None:
        """Spawn background stream worker thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._running = True
            self._stopped_monotonic = None
            self._started_monotonic = self._clock()
            self._last_frame_at = None
            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"ov-rtsp-{self._pipeline.config.cam_id}",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout_sec: float = 6.5) -> None:
        """Signal worker stop and wait up to `timeout_sec` (>5s FFmpeg read timeout)."""
        if (
            isinstance(timeout_sec, bool)
            or not isinstance(timeout_sec, (int, float))
            or not math.isfinite(float(timeout_sec))
            or float(timeout_sec) <= 0.0
        ):
            raise ValueError(f"timeout_sec must be finite > 0.0, got {timeout_sec!r}")
        self._stop_event.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(0.1, float(timeout_sec)))
            if not thread.is_alive():
                with self._lock:
                    if self._thread is thread:
                        self._thread = None

    def _compute_reconnect_delay_sec(self, attempt: int) -> float:
        exp = min(max(0, int(attempt) - 1), 60)
        return min(
            self._reconnect_max_backoff_sec,
            self._reconnect_initial_backoff_sec * (2.0**exp),
        )

    def _run_loop(self) -> None:
        """Worker thread owns source.open(), read() loop, and source.close()."""
        attempt = 0
        opened_once = False
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    if self._max_frames is not None and self._frames_processed >= self._max_frames:
                        break

                fatal_stop = False
                disconnect_reason: str | None = None
                source_opened_here = False
                session_flags: dict[str, bool] = {
                    "did_open": False,
                    "reset_attempt": False,
                    "capture_hung": False,
                }
                with self._lock:
                    self._frame_failure_streak = 0
                    self._good_frame_streak = 0
                try:
                    if self._async_capture:
                        fatal_stop, disconnect_reason = self._run_async_capture_session(
                            reset_on_open=opened_once,
                            session_flags=session_flags,
                        )
                    else:
                        source_opened_here = True
                        self._source.open()
                        if opened_once:
                            self._pipeline.reset_tracking()
                        opened_once = True
                        while not self._stop_event.is_set():
                            with self._lock:
                                if (
                                    self._max_frames is not None
                                    and self._frames_processed >= self._max_frames
                                ):
                                    fatal_stop = True
                                    break
                                prompts = self._prompts
                                threshold = self._score_threshold

                            frame = self._source.read()
                            if frame is None:
                                disconnect_reason = "Source read returned None (EOF/disconnect)"
                                break

                            outcome = self._process_captured_frame(frame, prompts, threshold)
                            if outcome == "ok":
                                if self._session_is_healthy():
                                    attempt = 0
                            elif outcome == "exhausted":
                                disconnect_reason = "Frame failure budget exhausted"
                                break
                            elif outcome == "stop":
                                fatal_stop = True
                                break
                except AppError as exc:
                    safe_err = str(scrub_ov_secrets(str(exc)))
                    disconnect_reason = safe_err
                    with self._lock:
                        self._consecutive_errors += 1
                        self._last_error = safe_err
                        self._error_counts[exc.code_str] = (
                            self._error_counts.get(exc.code_str, 0) + 1
                        )
                    self._logger.error(
                        safe_err,
                        cam_id=self._pipeline.config.cam_id,
                        error_code=exc.code_str,
                    )
                except Exception as exc:
                    safe_err = str(scrub_ov_secrets(f"Stream source failure: {exc}"))
                    disconnect_reason = safe_err
                    with self._lock:
                        self._consecutive_errors += 1
                        self._last_error = safe_err
                    self._logger.error(
                        safe_err,
                        cam_id=self._pipeline.config.cam_id,
                        error_code="CV_INGEST_001",
                    )
                finally:
                    if self._async_capture:
                        if session_flags["did_open"]:
                            opened_once = True
                        if session_flags["reset_attempt"]:
                            attempt = 0
                        if session_flags["capture_hung"]:
                            fatal_stop = True
                    if source_opened_here:
                        with suppress(Exception):
                            self._source.close()
                        source_opened_here = False

                if fatal_stop or self._stop_event.is_set() or not self._auto_reconnect:
                    break

                attempt += 1
                if (
                    self._max_reconnect_attempts is not None
                    and attempt > self._max_reconnect_attempts
                ):
                    break

                delay = self._compute_reconnect_delay_sec(attempt)
                with self._lock:
                    self._reconnect_count += 1
                    self._reconnecting = True
                self._logger.warning(
                    f"Reconnecting stream (attempt={attempt}, delay={delay:.2f}s): "
                    f"{disconnect_reason or 'stream ended'}",
                    cam_id=self._pipeline.config.cam_id,
                    error_code="CV_INGEST_001",
                )
                if self._stop_event.wait(delay):
                    break
        finally:
            if not self._async_capture:
                with suppress(Exception):
                    self._source.close()
            if not self._stop_event.is_set() and hasattr(self._pipeline, "drain_async"):
                try:
                    if not self._pipeline.drain_async(timeout_sec=3.0):
                        self._logger.warning(
                            "Timed out draining async embedder at natural stream EOF",
                            cam_id=self._pipeline.config.cam_id,
                        )
                except Exception as exc:
                    self._logger.warning(
                        f"Failed draining async embedder at natural stream EOF: {exc}",
                        cam_id=self._pipeline.config.cam_id,
                    )
            if hasattr(self._pipeline, "close"):
                with suppress(Exception):
                    self._pipeline.close()
            with self._lock:
                self._reconnecting = False
                self._running = False
                self._stopped_monotonic = self._clock()

    def _session_is_healthy(self) -> bool:
        """True once this session has a longer run of good frames than the failure budget.

        Only then does the reconnect backoff start over: a source that yields a frame or two
        after every reopen and then fails again would otherwise reconnect in a tight loop.
        """
        with self._lock:
            return self._good_frame_streak > self._max_consecutive_retryable_errors

    def status(self) -> dict[str, Any]:
        """Return scrubbed real-time telemetry for GET /api/v1/stream/status."""
        with self._lock:
            now = self._clock()
            elapsed = 0.0
            if self._started_monotonic is not None:
                end_ts = self._stopped_monotonic if self._stopped_monotonic is not None else now
                elapsed = max(0.0, end_ts - self._started_monotonic)
            wall_fps = (
                round(self._frames_processed / elapsed, 2)
                if elapsed > 1e-6 and self._frames_processed > 0
                else 0.0
            )
            compute_fps = (
                round(self._frames_processed / self._total_compute_sec, 2)
                if self._total_compute_sec > 1e-6 and self._frames_processed > 0
                else 0.0
            )
            mean_compute_ms = (
                round((self._total_compute_sec * 1000.0) / self._frames_processed, 3)
                if self._frames_processed > 0
                else 0.0
            )
            p95_compute_ms = 0.0
            p99_compute_ms = 0.0
            if self._compute_ms_window:
                sorted_ms = sorted(self._compute_ms_window)
                idx95 = min(len(sorted_ms) - 1, int(math.ceil(0.95 * len(sorted_ms))) - 1)
                idx99 = min(len(sorted_ms) - 1, int(math.ceil(0.99 * len(sorted_ms))) - 1)
                p95_compute_ms = round(sorted_ms[max(0, idx95)], 3)
                p99_compute_ms = round(sorted_ms[max(0, idx99)], 3)
            return {
                "attached": True,
                "running": self._running,
                "source_uri": str(scrub_ov_secrets(self._safe_source_uri)),
                "prompts": list(self._prompts),
                "score_threshold": self._score_threshold,
                "frames_processed": self._frames_processed,
                "keyframe_ground_calls": self._keyframe_ground_calls,
                "motion_skips": self._motion_skips,
                "embeddings_indexed": self._embeddings_indexed,
                "last_frame_idx": self._last_frame_idx,
                "last_ts_ms": self._last_ts_ms,
                "last_frame_age_sec": (
                    round(max(0.0, now - self._last_frame_at), 3)
                    if self._last_frame_at is not None
                    else None
                ),
                "frame_in_flight_sec": (
                    round(max(0.0, now - self._frame_started_at), 3)
                    if self._frame_started_at is not None
                    else None
                ),
                "uptime_sec": round(elapsed, 3),
                "buffered_frames": len(self._buffer),
                "consecutive_errors": self._consecutive_errors,
                "keyframe_consecutive_failures": int(
                    getattr(self._pipeline, "keyframe_consecutive_failures", 0)
                ),
                "grounder_consecutive_failures": int(
                    getattr(self._pipeline, "grounder_consecutive_failures", 0)
                ),
                "indexing_consecutive_failures": int(
                    getattr(self._pipeline, "indexing_consecutive_failures", 0)
                ),
                "reconnect_count": self._reconnect_count,
                "reconnecting": self._reconnecting,
                "error_counts": dict(self._error_counts),
                "last_error": (
                    str(scrub_ov_secrets(self._last_error))
                    if self._last_error is not None
                    else None
                ),
                "stream_wall_fps": wall_fps,
                "pipeline_compute_fps": compute_fps,
                "mean_compute_ms": mean_compute_ms,
                "p95_compute_ms": p95_compute_ms,
                "p99_compute_ms": p99_compute_ms,
                "capture_dropped_frames": self._capture_dropped_frames,
            }

    def _process_captured_frame(
        self,
        frame: Any,
        prompts: tuple[str, ...],
        threshold: float,
    ) -> _FrameOutcome:
        """Process one captured frame.

        A frame that raises is dropped. Returns "exhausted" once more than the budgeted number
        of frames in a row have been dropped (the session should end, and may reconnect), and
        "stop" for config errors or a stop request (the stream should not be restarted).
        """
        t0 = time.monotonic()
        with self._lock:
            self._frame_started_at = self._clock()
        try:
            res = self._pipeline.process_frame(frame, prompts, score_threshold=threshold)
        except Exception as exc:
            if isinstance(exc, AppError):
                code = exc.code_str
                safe_err = str(scrub_ov_secrets(str(exc)))
            else:
                code = type(exc).__name__
                safe_err = str(scrub_ov_secrets(f"Unhandled stream failure: {exc}"))
            fatal = _is_config_error(exc)
            with self._lock:
                self._frame_started_at = None
                self._last_error = safe_err
                self._error_counts[code] = self._error_counts.get(code, 0) + 1
                self._consecutive_errors += 1
                self._frame_failure_streak += 1
                self._good_frame_streak = 0
                exhausted = self._frame_failure_streak > self._max_consecutive_retryable_errors
            log = self._logger.error if fatal or exhausted else self._logger.warning
            log(
                f"Stream frame processing error ({code}): {safe_err}",
                cam_id=self._pipeline.config.cam_id,
                frame_id=frame.frame_idx,
                error_code=code,
            )
            if fatal:
                return "stop"
            if exhausted:
                return "exhausted"
            if self._stop_event.wait(self._retry_backoff_sec):
                return "stop"
            return "dropped"

        dt = time.monotonic() - t0
        with self._lock:
            self._consecutive_errors = 0
            self._frame_failure_streak = 0
            self._good_frame_streak += 1
            self._reconnecting = False
            self._total_compute_sec += dt
            self._compute_ms_window.append(dt * 1000.0)
            self._frames_processed += 1
            if res.ran_grounder:
                self._keyframe_ground_calls += 1
            if res.gate_reason == "static_skip":
                self._motion_skips += 1
            self._embeddings_indexed += res.indexed_count
            self._last_frame_idx = res.frame_idx
            self._last_ts_ms = res.ts_ms
            self._last_frame_at = self._clock()
            self._frame_started_at = None
            self._buffer.append(frame.frame_bgr.copy())
        return "ok"

    def _run_async_capture_session(
        self,
        *,
        reset_on_open: bool = False,
        session_flags: dict[str, bool] | None = None,
    ) -> tuple[bool, str | None]:
        """Own source.open/read/close on a dedicated capture thread with 1-slot drop-oldest."""
        flags = (
            session_flags
            if session_flags is not None
            else {"did_open": False, "reset_attempt": False, "capture_hung": False}
        )
        slot_cond = threading.Condition()
        slot: dict[str, Any] = {"frame": None, "eof": False, "error": None, "opened": False}
        cap_stop = threading.Event()
        source = self._source
        parent = self
        pending_reset = reset_on_open

        def _cap_loop() -> None:
            try:
                source.open()
                with slot_cond:
                    slot["opened"] = True
                    slot_cond.notify_all()
                while not cap_stop.is_set() and not parent._stop_event.is_set():
                    frame = source.read()
                    if cap_stop.is_set() or parent._stop_event.is_set():
                        return
                    if frame is None:
                        with slot_cond:
                            slot["eof"] = True
                            slot_cond.notify_all()
                        return
                    with slot_cond:
                        if cap_stop.is_set() or parent._stop_event.is_set():
                            return
                        if slot["frame"] is not None:
                            with parent._lock:
                                parent._capture_dropped_frames += 1
                        slot["frame"] = frame
                        slot_cond.notify_all()
            except BaseException as exc:
                with slot_cond:
                    slot["error"] = exc
                    slot_cond.notify_all()
            finally:
                with suppress(Exception):
                    source.close()

        cap_thread = threading.Thread(
            target=_cap_loop,
            name=f"ov-cap-{self._pipeline.config.cam_id}",
            daemon=True,
        )
        cap_thread.start()
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    if self._max_frames is not None and self._frames_processed >= self._max_frames:
                        return True, None
                    prompts = self._prompts
                    threshold = self._score_threshold

                with slot_cond:
                    while (
                        slot["frame"] is None
                        and not slot["eof"]
                        and slot["error"] is None
                        and not (pending_reset and bool(slot["opened"]))
                        and not self._stop_event.is_set()
                    ):
                        slot_cond.wait(timeout=0.05)
                    if bool(slot["opened"]):
                        flags["did_open"] = True
                    if self._stop_event.is_set():
                        return True, None
                    err = slot["error"]
                    frame = slot["frame"]
                    slot["frame"] = None
                    eof = bool(slot["eof"])
                if pending_reset and flags["did_open"]:
                    self._pipeline.reset_tracking()
                    pending_reset = False
                if frame is not None:
                    outcome = self._process_captured_frame(frame, prompts, threshold)
                    if outcome == "ok":
                        if self._session_is_healthy():
                            flags["reset_attempt"] = True
                    elif outcome == "exhausted":
                        return False, "Frame failure budget exhausted"
                    elif outcome == "stop":
                        return True, None
                if err is not None:
                    raise err
                if frame is None:
                    if eof:
                        return False, "Source read returned None (EOF/disconnect)"
                    continue
            return True, None
        finally:
            cap_stop.set()
            with slot_cond:
                slot_cond.notify_all()
            cap_thread.join(timeout=5.5)
            if cap_thread.is_alive():
                flags["capture_hung"] = True
                self._logger.warning(
                    "Capture thread did not exit within 5.5s teardown budget; "
                    "marking session terminal to avoid unsafe cross-thread close",
                    cam_id=self._pipeline.config.cam_id,
                    error_code="CV_INGEST_001",
                )
