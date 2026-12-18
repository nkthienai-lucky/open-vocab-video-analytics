"""Multi-stream worker pool & thread-safe cross-stream batched grounding proxy."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ov_analytics.adapters.protocols import BaseOpenVocabGrounder
from ov_analytics.errors import ov_error
from ov_analytics.schemas import OpenVocabDetection

if TYPE_CHECKING:
    from ov_analytics.api.stream_worker import RtspStreamManager
    from ov_analytics.index.semantic_store import SemanticVideoIndex
    from ov_analytics.runtime import VramBudgetGovernor


@dataclass(slots=True)
class _GroundRequest:
    frame_bgr: np.ndarray
    prompts: tuple[str, ...]
    score_threshold: float
    future: Future[list[OpenVocabDetection]]


def _validate_batched_prompts(prompts: Sequence[str]) -> tuple[str, ...]:
    if isinstance(prompts, (str, bytes)) or not isinstance(prompts, Sequence):
        raise ov_error(
            "CV_GROUND_003",
            f"prompts must be a non-empty sequence of strings, got {type(prompts).__name__}",
        )
    cleaned: list[str] = []
    for item in prompts:
        if not isinstance(item, str) or not item.strip():
            raise ov_error(
                "CV_GROUND_003",
                f"Each prompt must be a non-blank string, got {item!r}",
            )
        cleaned.append(item.strip())
    if not cleaned:
        raise ov_error("CV_GROUND_003", "prompts sequence must contain at least one label")
    return tuple(cleaned)


class BatchedGrounderProxy:
    """Thread-safe proxy coalescing concurrent ground() calls across streams into batches."""

    def __init__(
        self,
        grounder: BaseOpenVocabGrounder,
        *,
        max_batch_size: int = 4,
        max_batch_wait_ms: float = 4.0,
    ) -> None:
        if (
            isinstance(max_batch_size, bool)
            or not isinstance(max_batch_size, int)
            or max_batch_size < 1
        ):
            raise ov_error(
                "CV_GROUND_003",
                f"max_batch_size must be strict int >= 1, got {max_batch_size!r}",
            )
        if (
            isinstance(max_batch_wait_ms, bool)
            or not isinstance(max_batch_wait_ms, (int, float))
            or not math.isfinite(float(max_batch_wait_ms))
            or float(max_batch_wait_ms) < 0.0
        ):
            raise ov_error(
                "CV_GROUND_003",
                f"max_batch_wait_ms must be finite >= 0.0, got {max_batch_wait_ms!r}",
            )
        self._grounder = grounder
        self._max_batch_size = int(max_batch_size)
        self._max_batch_wait_ms = float(max_batch_wait_ms)
        self._max_batch_wait_sec = float(max_batch_wait_ms) / 1000.0

        self._cond = threading.Condition()
        self._queue: deque[_GroundRequest] = deque()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._running = False
        self._closed_explicitly = False

        self._total_requests = 0
        self._batches_dispatched = 0
        self._total_dispatched_items = 0

    def _start_locked(self) -> None:
        if self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set():
            self._running = True
            return
        stop_evt = threading.Event()
        self._stop_event = stop_evt
        self._running = True
        self._thread = threading.Thread(
            target=self._dispatch_loop,
            args=(stop_evt,),
            name="ov-batched-grounder",
            daemon=True,
        )
        self._thread.start()

    def enable_objectness(self) -> None:
        """Forward the request to the wrapped grounder, if it can report objectness."""
        enable = getattr(self._grounder, "enable_objectness", None)
        if callable(enable):
            enable()

    def enable_vocab_competition(self) -> None:
        """Forward the request to the wrapped grounder, if it can report margins."""
        enable = getattr(self._grounder, "enable_vocab_competition", None)
        if callable(enable):
            enable()

    def start(self) -> None:
        """Start the background coalescing dispatcher thread idempotently."""
        with self._cond:
            self._closed_explicitly = False
            self._start_locked()

    def stop(self, timeout_sec: float = 5.0) -> None:
        """Signal shutdown, fail un-dispatched futures cleanly, and join worker thread."""
        if (
            isinstance(timeout_sec, bool)
            or not isinstance(timeout_sec, (int, float))
            or not math.isfinite(float(timeout_sec))
            or float(timeout_sec) <= 0.0
        ):
            raise ValueError(f"timeout_sec must be finite > 0.0, got {timeout_sec!r}")
        with self._cond:
            self._closed_explicitly = True
            self._stop_event.set()
            self._running = False
            pending = list(self._queue)
            self._queue.clear()
            thread = self._thread
            self._cond.notify_all()
        for req in pending:
            if not req.future.done():
                req.future.set_exception(
                    ov_error("CV_GROUND_002", "BatchedGrounderProxy stopped before dispatch")
                )
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=float(timeout_sec))
            if not thread.is_alive():
                with self._cond:
                    if self._thread is thread:
                        self._thread = None

    def _dispatch_group(
        self,
        prompts_tup: tuple[str, ...],
        threshold: float,
        group: list[_GroundRequest],
    ) -> None:
        batch_fn = getattr(self._grounder, "ground_batch", None)
        if callable(batch_fn) and len(group) > 1:
            try:
                frames = [req.frame_bgr for req in group]
                results = batch_fn(frames, prompts_tup, score_threshold=threshold)
                if len(results) != len(group):
                    raise ov_error(
                        "CV_GROUND_002",
                        f"ground_batch returned {len(results)} lists for {len(group)} frames",
                    )
                for req, dets in zip(group, results, strict=True):
                    if not req.future.done():
                        req.future.set_result(list(dets))
            except BaseException as exc:
                for req in group:
                    if not req.future.done():
                        req.future.set_exception(exc)
            finally:
                with self._cond:
                    self._batches_dispatched += 1
                    self._total_dispatched_items += len(group)
            return

        for req in group:
            try:
                dets = self._grounder.ground(req.frame_bgr, prompts_tup, score_threshold=threshold)
                if not req.future.done():
                    req.future.set_result(list(dets))
            except BaseException as exc:
                if not req.future.done():
                    req.future.set_exception(exc)
            finally:
                with self._cond:
                    self._batches_dispatched += 1
                    self._total_dispatched_items += 1

    def _dispatch_loop(self, stop_evt: threading.Event) -> None:
        current = threading.current_thread()
        try:
            while True:
                with self._cond:
                    while not self._queue and not stop_evt.is_set():
                        self._cond.wait(timeout=0.05)
                    if not self._queue and stop_evt.is_set():
                        break
                    if (
                        self._max_batch_wait_sec > 0.0
                        and len(self._queue) < self._max_batch_size
                        and not stop_evt.is_set()
                    ):
                        deadline = time.monotonic() + self._max_batch_wait_sec
                        while len(self._queue) < self._max_batch_size and not stop_evt.is_set():
                            rem = deadline - time.monotonic()
                            if rem <= 0.0:
                                break
                            self._cond.wait(timeout=rem)
                    if not self._queue and stop_evt.is_set():
                        break
                    batch: list[_GroundRequest] = []
                    while self._queue and len(batch) < self._max_batch_size:
                        batch.append(self._queue.popleft())

                if not batch:
                    continue
                groups: dict[tuple[tuple[str, ...], float], list[_GroundRequest]] = {}
                for req in batch:
                    groups.setdefault((req.prompts, req.score_threshold), []).append(req)
                for (prompts_tup, threshold), group in groups.items():
                    self._dispatch_group(prompts_tup, threshold, group)
        finally:
            leftover: list[_GroundRequest] = []
            with self._cond:
                if self._thread is current:
                    self._running = False
                    self._thread = None
                    leftover = list(self._queue)
                    self._queue.clear()
            for req in leftover:
                if not req.future.done():
                    req.future.set_exception(
                        ov_error("CV_GROUND_002", "BatchedGrounderProxy terminated")
                    )

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        """Submit frame to cross-stream batcher and block until its detections return."""
        cleaned_prompts = _validate_batched_prompts(prompts)
        if (
            isinstance(score_threshold, bool)
            or not isinstance(score_threshold, (int, float))
            or not math.isfinite(float(score_threshold))
        ):
            raise ov_error(
                "CV_GROUND_003",
                f"score_threshold must be finite numeric, got {score_threshold!r}",
            )
        fut: Future[list[OpenVocabDetection]] = Future()
        req = _GroundRequest(
            frame_bgr=frame_bgr,
            prompts=cleaned_prompts,
            score_threshold=float(score_threshold),
            future=fut,
        )
        with self._cond:
            if self._closed_explicitly:
                raise ov_error("CV_GROUND_002", "BatchedGrounderProxy has been stopped")
            if (
                not self._running
                or self._thread is None
                or not self._thread.is_alive()
                or self._stop_event.is_set()
            ):
                self._start_locked()
            self._queue.append(req)
            self._total_requests += 1
            self._cond.notify_all()
        return fut.result()

    def stats(self) -> dict[str, Any]:
        """Return thread-safe batcher utilization metrics."""
        with self._cond:
            mean_bs = (
                float(self._total_dispatched_items) / float(self._batches_dispatched)
                if self._batches_dispatched > 0
                else 0.0
            )
            return {
                "running": self._running,
                "total_requests": self._total_requests,
                "batches_dispatched": self._batches_dispatched,
                "mean_batch_size": round(mean_bs, 3),
                "max_batch_size": self._max_batch_size,
                "max_batch_wait_ms": self._max_batch_wait_ms,
            }


class MultiStreamEdgePool:
    """Coordinate N concurrent RtspStreamManager workers sharing Tier 1 / Index / Governor."""

    def __init__(
        self,
        *,
        index: SemanticVideoIndex | None = None,
        batcher: BatchedGrounderProxy | None = None,
        governor: VramBudgetGovernor | None = None,
    ) -> None:
        self.index = index
        self.batcher = batcher
        self.governor = governor
        self._lock = threading.RLock()
        self._streams: dict[str, RtspStreamManager] = {}

    @staticmethod
    def _normalize_cam_id(cam_id: str) -> str:
        if not isinstance(cam_id, str) or not cam_id.strip():
            raise ov_error("CV_INGEST_002", f"cam_id must be a non-blank string, got {cam_id!r}")
        return cam_id.strip()

    def add_stream(self, cam_id: str, manager: RtspStreamManager) -> None:
        """Register a named RtspStreamManager instance in the edge pool."""
        clean_id = self._normalize_cam_id(cam_id)
        if manager.pipeline.config.cam_id != clean_id:
            raise ov_error(
                "CV_INGEST_002",
                f"Stream cam_id mismatch: pool key {clean_id!r} != pipeline.config.cam_id "
                f"{manager.pipeline.config.cam_id!r}",
            )
        if self.index is not None and manager.pipeline.index is not self.index:
            raise ov_error(
                "CV_QUERY_002",
                "Registered stream pipeline.index must match MultiStreamEdgePool.index",
            )
        with self._lock:
            if clean_id in self._streams:
                raise ov_error(
                    "CV_INGEST_002",
                    f"Duplicate stream cam_id in MultiStreamEdgePool: {clean_id!r}",
                )
            self._streams[clean_id] = manager

    def remove_stream(self, cam_id: str, *, stop_timeout_sec: float = 6.5) -> bool:
        """Stop (if running) and remove a registered stream by `cam_id`."""
        clean_id = self._normalize_cam_id(cam_id)
        with self._lock:
            mgr = self._streams.get(clean_id)
        if mgr is None:
            return False
        mgr.stop(timeout_sec=stop_timeout_sec)
        with self._lock:
            return self._streams.pop(clean_id, None) is not None

    def get_stream(self, cam_id: str) -> RtspStreamManager | None:
        clean_id = self._normalize_cam_id(cam_id)
        with self._lock:
            return self._streams.get(clean_id)

    def cam_ids(self) -> list[str]:
        with self._lock:
            return list(self._streams.keys())

    def start_all(self) -> None:
        """Start optional grounder batcher and all registered stream workers."""
        if self.batcher is not None:
            self.batcher.start()
        with self._lock:
            managers = list(self._streams.values())
        for mgr in managers:
            mgr.start()

    def stop_all(self, timeout_sec: float = 6.5) -> None:
        """Concurrently stop all registered stream workers within `timeout_sec`, then batcher."""
        if (
            isinstance(timeout_sec, bool)
            or not isinstance(timeout_sec, (int, float))
            or not math.isfinite(float(timeout_sec))
            or float(timeout_sec) <= 0.0
        ):
            raise ValueError(f"timeout_sec must be finite > 0.0, got {timeout_sec!r}")
        with self._lock:
            items = list(self._streams.items())
        stop_threads: list[threading.Thread] = []
        for cid, mgr in items:
            t = threading.Thread(
                target=mgr.stop,
                kwargs={"timeout_sec": float(timeout_sec)},
                name=f"ov-pool-stop-{cid}",
                daemon=True,
            )
            t.start()
            stop_threads.append(t)
        deadline = time.monotonic() + float(timeout_sec) + 0.5
        for t in stop_threads:
            rem = max(0.05, deadline - time.monotonic())
            t.join(timeout=rem)
        if self.batcher is not None:
            self.batcher.stop(timeout_sec=min(5.0, float(timeout_sec)))

    def status(self) -> dict[str, Any]:
        """Return aggregate throughput telemetry alongside per-stream status dicts."""
        with self._lock:
            items = list(self._streams.items())
        streams_status = {cid: mgr.status() for cid, mgr in items}
        running_streams = sum(1 for st in streams_status.values() if bool(st.get("running", False)))
        agg_compute_fps = round(
            sum(float(st.get("pipeline_compute_fps", 0.0)) for st in streams_status.values()), 2
        )
        agg_wall_fps = round(
            sum(float(st.get("stream_wall_fps", 0.0)) for st in streams_status.values()), 2
        )
        total_processed = sum(int(st.get("frames_processed", 0)) for st in streams_status.values())
        total_dropped = sum(
            int(st.get("capture_dropped_frames", 0)) for st in streams_status.values()
        )
        return {
            "total_streams": len(streams_status),
            "running_streams": running_streams,
            "aggregate_compute_fps": agg_compute_fps,
            "aggregate_wall_fps": agg_wall_fps,
            "total_frames_processed": total_processed,
            "total_capture_dropped_frames": total_dropped,
            "batcher": self.batcher.stats() if self.batcher is not None else None,
            "streams": streams_status,
        }


__all__ = ["BatchedGrounderProxy", "MultiStreamEdgePool"]
