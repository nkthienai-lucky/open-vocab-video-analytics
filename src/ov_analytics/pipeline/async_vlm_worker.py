"""Bounded async background VLM verification worker with queue-full backpressure."""

from __future__ import annotations

import math
import queue
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.adapters.protocols import BaseVideoVlm
from ov_analytics.errors import ov_error
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.schemas import VlmVerificationOutput


def _default_ts_ms() -> int:
    return int(time.time() * 1000)


@dataclass(slots=True)
class _VlmTask:
    event_id: str
    frames_bgr: tuple[np.ndarray, ...]
    question: str
    future: Future[VlmVerificationOutput]


class AsyncVlmWorker:
    """Single-worker background thread executing BaseVideoVlm with bounded queue shedding."""

    def __init__(
        self,
        vlm: BaseVideoVlm,
        *,
        index: SemanticVideoIndex | None = None,
        max_queue_size: int = 16,
        overflow_policy: Literal["reject", "drop_oldest"] = "reject",
        created_ts_fn: Callable[[], int] = _default_ts_ms,
        vram_retry_attempts: int = 2,
        vram_retry_delay_sec: float = 0.05,
    ) -> None:
        if isinstance(max_queue_size, bool) or max_queue_size < 1:
            raise ValueError(f"max_queue_size must be >= 1, got {max_queue_size!r}")
        if overflow_policy not in ("reject", "drop_oldest"):
            raise ValueError(
                f"overflow_policy must be 'reject' or 'drop_oldest', got {overflow_policy!r}"
            )
        if isinstance(vram_retry_attempts, bool) or vram_retry_attempts < 0:
            raise ValueError(f"vram_retry_attempts must be >= 0, got {vram_retry_attempts!r}")
        if (
            isinstance(vram_retry_delay_sec, bool)
            or not isinstance(vram_retry_delay_sec, (int, float))
            or not math.isfinite(float(vram_retry_delay_sec))
            or float(vram_retry_delay_sec) < 0.0
        ):
            raise ValueError(
                f"vram_retry_delay_sec must be finite >= 0.0, got {vram_retry_delay_sec!r}"
            )
        if not callable(created_ts_fn):
            raise TypeError("created_ts_fn must be callable")

        self._vlm = vlm
        self._index = index
        self._max_queue_size = max_queue_size
        self._overflow_policy: Literal["reject", "drop_oldest"] = overflow_policy
        self._created_ts_fn = created_ts_fn
        self._vram_retry_attempts = vram_retry_attempts
        self._vram_retry_delay_sec = vram_retry_delay_sec

        self._queue: queue.Queue[_VlmTask] = queue.Queue(maxsize=max_queue_size)
        self._state_lock = threading.RLock()
        self._running = False
        self._stopping = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._done_event = threading.Event()

        self._submitted_count = 0
        self._completed_count = 0
        self._failed_count = 0
        self._dropped_count = 0
        self._total_latency_ms = 0.0
        self._total_infer_latency_ms = 0.0
        self._last_load_ms = 0.0

    def __enter__(self) -> AsyncVlmWorker:
        self.start()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.stop()

    @property
    def index(self) -> SemanticVideoIndex | None:
        return self._index

    @property
    def is_running(self) -> bool:
        with self._state_lock:
            return self._running and not self._stopping

    @property
    def submitted_count(self) -> int:
        with self._state_lock:
            return self._submitted_count

    @property
    def completed_count(self) -> int:
        with self._state_lock:
            return self._completed_count

    @property
    def failed_count(self) -> int:
        with self._state_lock:
            return self._failed_count

    @property
    def dropped_count(self) -> int:
        with self._state_lock:
            return self._dropped_count

    @property
    def pending_count(self) -> int:
        return self._queue.qsize()

    @property
    def mean_latency_ms(self) -> float:
        with self._state_lock:
            finished = self._completed_count + self._failed_count
            if finished == 0:
                return 0.0
            return self._total_latency_ms / float(finished)

    def stats(self) -> dict[str, Any]:
        """Return live VLM worker health and throughput statistics."""
        with self._state_lock:
            finished = self._completed_count + self._failed_count
            mean_lat = self._total_latency_ms / float(finished) if finished > 0 else 0.0
            mean_infer_lat = self._total_infer_latency_ms / float(finished) if finished > 0 else 0.0
            return {
                "running": self._running and not self._stopping,
                "pending": self._queue.qsize(),
                "submitted": self._submitted_count,
                "completed": self._completed_count,
                "failed": self._failed_count,
                "dropped": self._dropped_count,
                "mean_latency_ms": round(mean_lat, 3),
                "mean_infer_latency_ms": round(mean_infer_lat, 3),
                "last_load_ms": round(self._last_load_ms, 3),
                "overflow_policy": self._overflow_policy,
            }

    def start(self) -> None:
        with self._state_lock:
            if self._running:
                return
            if self._thread is not None and self._thread.is_alive():
                raise ov_error(
                    "CV_VLM_002",
                    "Previous AsyncVlmWorker thread is still shutting down; retry after completion",
                )
            self._stopping = False
            self._running = True
            self._stop_event.clear()
            self._done_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="ov-async-vlm-worker",
                daemon=True,
            )
            self._thread.start()

    def submit(
        self,
        event_id: str,
        frames_bgr: Sequence[np.ndarray],
        question: str,
    ) -> Future[VlmVerificationOutput]:
        """Enqueue an event verification clip non-blockingly; raises CV_VLM_002 when full."""
        if not isinstance(event_id, str) or not event_id.strip():
            raise ValueError("event_id must be a non-blank string")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-blank string")
        if len(frames_bgr) == 0:
            raise ValueError("frames_bgr must not be empty")

        fut: Future[VlmVerificationOutput] = Future()
        task = _VlmTask(
            event_id=event_id.strip(),
            frames_bgr=tuple(frames_bgr),
            question=question.strip(),
            future=fut,
        )

        with self._state_lock:
            if not self._running or self._stopping:
                raise ov_error("CV_VLM_002", "AsyncVlmWorker is not running")
            for _attempt in range(2):
                try:
                    self._queue.put_nowait(task)
                    self._submitted_count += 1
                    return fut
                except queue.Full as exc:
                    if self._overflow_policy == "reject":
                        self._dropped_count += 1
                        raise ov_error(
                            "CV_VLM_002",
                            f"AsyncVlmWorker queue full (maxsize={self._max_queue_size}); "
                            f"dropped '{task.event_id}'",
                        ) from exc
                    try:
                        oldest = self._queue.get_nowait()
                    except queue.Empty:
                        continue
                    self._dropped_count += 1
                    if not oldest.future.done():
                        oldest.future.set_exception(
                            ov_error(
                                "CV_VLM_002",
                                f"AsyncVlmWorker dropped stale task '{oldest.event_id}' "
                                "under drop_oldest policy",
                            )
                        )
                    self._queue.task_done()
            self._dropped_count += 1
            raise ov_error(
                "CV_VLM_002",
                f"AsyncVlmWorker queue full (maxsize={self._max_queue_size}); "
                f"dropped '{task.event_id}'",
            )

    def _verify_with_vram_retry(self, task: _VlmTask) -> VlmVerificationOutput:
        attempts = self._vram_retry_attempts + 1
        for attempt in range(attempts):
            try:
                return self._vlm.verify_event(task.event_id, task.frames_bgr, task.question)
            except AppError as exc:
                is_retryable_vram = exc.code_str == "CV_VRAM_001" and attempt < attempts - 1
                if not is_retryable_vram:
                    raise
                delay_sec = min(3.0, self._vram_retry_delay_sec * (2.0 ** min(attempt, 60)))
                if self._stop_event.wait(delay_sec):
                    raise ov_error(
                        "CV_VLM_002", "AsyncVlmWorker stopped during VRAM retry"
                    ) from exc
        raise ov_error("CV_VLM_002", "Unreachable retry termination")

    def _run_loop(self) -> None:
        try:
            while True:
                with self._state_lock:
                    if self._stopping:
                        return
                try:
                    task = self._queue.get(timeout=0.05)
                except queue.Empty:
                    continue

                t0 = time.perf_counter()
                try:
                    out = self._verify_with_vram_retry(task)
                    if self._index is not None:
                        ts = self._created_ts_fn()
                        if isinstance(ts, bool) or not isinstance(ts, int) or ts < 0:
                            raise ValueError(f"created_ts_fn returned invalid timestamp: {ts!r}")
                        self._index.record_vlm_verification(output=out, created_ts_ms=ts)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    raw_infer = getattr(self._vlm, "last_infer_ms", None)
                    infer_ms = (
                        float(raw_infer)
                        if isinstance(raw_infer, (int, float))
                        and math.isfinite(float(raw_infer))
                        and float(raw_infer) > 0.0
                        else elapsed_ms
                    )
                    raw_load = getattr(self._vlm, "last_load_ms", 0.0)
                    load_ms = (
                        float(raw_load)
                        if isinstance(raw_load, (int, float)) and math.isfinite(float(raw_load))
                        else 0.0
                    )
                    with self._state_lock:
                        self._completed_count += 1
                        self._total_latency_ms += elapsed_ms
                        self._total_infer_latency_ms += infer_ms
                        if load_ms > 0.0:
                            self._last_load_ms = load_ms
                    if not task.future.done():
                        task.future.set_result(out)
                except BaseException as exc:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    raw_infer = getattr(self._vlm, "last_infer_ms", None)
                    infer_ms = (
                        float(raw_infer)
                        if isinstance(raw_infer, (int, float))
                        and math.isfinite(float(raw_infer))
                        and float(raw_infer) > 0.0
                        else elapsed_ms
                    )
                    with self._state_lock:
                        self._failed_count += 1
                        self._total_latency_ms += elapsed_ms
                        self._total_infer_latency_ms += infer_ms
                    if not task.future.done():
                        task.future.set_exception(exc)
                finally:
                    self._queue.task_done()
        finally:
            self._drain_remaining_as_stopped()
            self._done_event.set()

    def _drain_remaining_as_stopped(self) -> None:
        while True:
            try:
                leftover = self._queue.get_nowait()
            except queue.Empty:
                return
            if not leftover.future.done():
                leftover.future.set_exception(
                    ov_error("CV_VLM_002", "AsyncVlmWorker stopped before task started")
                )
            self._queue.task_done()

    def stop(self, timeout_sec: float = 5.0) -> None:
        """Stop worker thread cleanly; any unstarted tasks fail with CV_VLM_002."""
        with self._state_lock:
            if not self._running and self._thread is None:
                return
            self._stopping = True
            self._stop_event.set()
            thread = self._thread

        if thread is not None and thread.is_alive():
            self._done_event.wait(timeout=max(0.0, float(timeout_sec)))
            if thread.is_alive():
                # Fail queued unstarted items immediately so callers never hang on Future.result().
                self._drain_remaining_as_stopped()
            else:
                thread.join(timeout=0.5)

        with self._state_lock:
            self._running = False
            if thread is not None and not thread.is_alive():
                self._thread = None
