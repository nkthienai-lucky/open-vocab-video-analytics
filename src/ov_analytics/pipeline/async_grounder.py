"""Asynchronous non-blocking background keyframe grounder with 1-slot drop-oldest."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ov_analytics.adapters.protocols import BaseOpenVocabGrounder
from ov_analytics.errors import ov_error
from ov_analytics.schemas import OpenVocabDetection

if TYPE_CHECKING:
    from ov_analytics.runtime import VramBudgetGovernor


@dataclass(frozen=True, slots=True)
class AsyncGroundResult:
    """Completed keyframe grounding output produced by AsyncKeyframeGrounder."""

    frame_idx: int
    detections: list[OpenVocabDetection]
    infer_ms: float
    epoch: int = 0
    ts_ms: int = 0
    # The frame `detections` were computed on. Consumers must crop from this frame: by the time
    # the result is polled, the stream has moved on by up to `max_async_lag_frames` frames.
    frame_bgr: np.ndarray | None = field(default=None, repr=False, compare=False)


def _is_backed_by_immutable_bytes(frame: np.ndarray) -> bool:
    """True only if nobody can change the pixels: a read-only array chain ending in `bytes`.

    `writeable=False` alone proves nothing: a read-only view can sit on a writable array or a
    bytearray, and a locked array can still have writable views taken before it was locked.
    """
    node: Any = frame
    while isinstance(node, np.ndarray):
        if node.flags.writeable:
            return False
        node = node.base
    if isinstance(node, memoryview):
        node = node.obj
    return isinstance(node, bytes)


@dataclass(slots=True)
class _GroundJob:
    frame_idx: int
    frame_bgr: np.ndarray
    prompts: tuple[str, ...]
    score_threshold: float
    epoch: int
    ts_ms: int = 0


class AsyncKeyframeGrounder:
    """Decouple slow keyframe open-vocab detection from hot-path tracking FPS."""

    def __init__(
        self,
        grounder: BaseOpenVocabGrounder,
        *,
        governor: VramBudgetGovernor | None = None,
        tier_name: Literal["hot", "mask", "vlm"] = "hot",
        on_outcome: Callable[[bool], None] | None = None,
    ) -> None:
        self._grounder = grounder
        # Called once per finished job, including jobs whose result is discarded as stale.
        self._on_outcome = on_outcome
        self._governor = governor
        self._tier_name: Literal["hot", "mask", "vlm"] = tier_name

        self._cond = threading.Condition()
        self._pending_job: _GroundJob | None = None
        self._latest_result: AsyncGroundResult | None = None
        self._last_error: Exception | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._running = False
        self._closed_explicitly = False
        self._epoch = 0

        self._submitted = 0
        self._completed = 0
        self._dropped = 0
        self._failed = 0
        self._total_infer_ms = 0.0

    def _start_locked(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            if not self._stop_event.is_set():
                self._running = True
                return
            raise ov_error(
                "CV_GROUND_002",
                "AsyncKeyframeGrounder previous worker thread is still shutting down",
            )
        stop_evt = threading.Event()
        self._stop_event = stop_evt
        self._running = True
        self._thread = threading.Thread(
            target=self._worker_loop,
            args=(stop_evt,),
            name="ov-async-grounder",
            daemon=True,
        )
        self._thread.start()

    def start(self) -> None:
        """Start the background grounding thread idempotently."""
        with self._cond:
            self._closed_explicitly = False
            self._start_locked()

    def stop(self, timeout_sec: float = 5.0) -> None:
        """Signal stop, discard queued job & stale result, and join worker thread."""
        if (
            isinstance(timeout_sec, bool)
            or not isinstance(timeout_sec, (int, float))
            or not math.isfinite(float(timeout_sec))
            or float(timeout_sec) <= 0.0
        ):
            raise ValueError(f"timeout_sec must be finite > 0.0, got {timeout_sec!r}")
        with self._cond:
            self._closed_explicitly = True
            self._epoch += 1
            self._stop_event.set()
            self._running = False
            self._pending_job = None
            self._latest_result = None
            self._last_error = None
            thread = self._thread
            self._cond.notify_all()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=float(timeout_sec))
            if not thread.is_alive():
                with self._cond:
                    if self._thread is thread:
                        self._thread = None

    def _acquire_governor_ctx(self) -> Any:
        if self._governor is None:
            return nullcontext()
        est = getattr(self._grounder, "estimated_vram_mb", None)
        if not isinstance(est, bool) and isinstance(est, int):
            if est == 0:
                return nullcontext()
            if est > 0:
                return self._governor.acquire_tier(self._tier_name, est)
        return self._governor.acquire_tier(self._tier_name)

    def _worker_loop(self, stop_evt: threading.Event) -> None:
        current = threading.current_thread()
        try:
            while True:
                with self._cond:
                    while self._pending_job is None and not stop_evt.is_set():
                        self._cond.wait(timeout=0.05)
                    if stop_evt.is_set():
                        break
                    job = self._pending_job
                    self._pending_job = None
                if job is None:
                    continue

                t0 = time.perf_counter()
                try:
                    with self._acquire_governor_ctx():
                        dets = list(
                            self._grounder.ground(
                                job.frame_bgr,
                                job.prompts,
                                score_threshold=job.score_threshold,
                            )
                        )
                    infer_ms = (time.perf_counter() - t0) * 1000.0
                    with self._cond:
                        self._completed += 1
                        self._total_infer_ms += infer_ms
                        if self._on_outcome is not None:
                            self._on_outcome(True)
                        if not stop_evt.is_set() and job.epoch == self._epoch:
                            self._last_error = None
                            self._latest_result = AsyncGroundResult(
                                frame_idx=job.frame_idx,
                                detections=dets,
                                infer_ms=infer_ms,
                                epoch=job.epoch,
                                ts_ms=job.ts_ms,
                                frame_bgr=job.frame_bgr,
                            )
                except Exception as exc:
                    infer_ms = (time.perf_counter() - t0) * 1000.0
                    with self._cond:
                        self._failed += 1
                        self._total_infer_ms += infer_ms
                        if self._on_outcome is not None:
                            self._on_outcome(False)
                        if not stop_evt.is_set() and job.epoch == self._epoch:
                            self._last_error = exc
                # Do not pin a full-resolution frame while idling for the next job.
                job = None
        finally:
            with self._cond:
                if self._thread is current:
                    self._running = False
                    self._thread = None

    def submit(
        self,
        frame_idx: int,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
        ts_ms: int = 0,
    ) -> bool:
        """Enqueue a keyframe copy (drop-oldest if busy); return False if an older job dropped."""
        if isinstance(frame_idx, bool) or not isinstance(frame_idx, int) or frame_idx < 0:
            raise ov_error("CV_GROUND_003", f"frame_idx must be strict int >= 0, got {frame_idx!r}")
        if isinstance(prompts, (str, bytes)) or not isinstance(prompts, Sequence):
            raise ov_error("CV_GROUND_003", "prompts must be a non-empty sequence of strings")
        cleaned = tuple(p.strip() for p in prompts if isinstance(p, str) and p.strip())
        if not cleaned or len(cleaned) != len(prompts):
            raise ov_error("CV_GROUND_003", "prompts must contain non-blank strings only")
        if (
            isinstance(score_threshold, bool)
            or not isinstance(score_threshold, (int, float))
            or not math.isfinite(float(score_threshold))
            or float(score_threshold) < 0.0
            or float(score_threshold) > 1.0
        ):
            raise ov_error(
                "CV_GROUND_003",
                f"score_threshold must be finite in [0.0, 1.0], got {score_threshold!r}",
            )
        if (
            not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.ndim != 3
            or frame_bgr.shape[0] <= 0
            or frame_bgr.shape[1] <= 0
            or frame_bgr.shape[2] != 3
            or frame_bgr.dtype != np.uint8
        ):
            raise ov_error(
                "CV_GROUND_003",
                f"frame_bgr must be non-empty HxWx3 uint8 array, got "
                f"{getattr(frame_bgr, 'shape', None)} dtype={getattr(frame_bgr, 'dtype', None)}",
            )

        frame_payload = frame_bgr if _is_backed_by_immutable_bytes(frame_bgr) else frame_bgr.copy()
        with self._cond:
            if self._closed_explicitly:
                raise ov_error("CV_GROUND_002", "AsyncKeyframeGrounder has been stopped")
            if (
                not self._running
                or self._thread is None
                or not self._thread.is_alive()
                or self._stop_event.is_set()
            ):
                self._start_locked()
            job = _GroundJob(
                frame_idx=int(frame_idx),
                frame_bgr=frame_payload,
                prompts=cleaned,
                score_threshold=float(score_threshold),
                epoch=self._epoch,
                ts_ms=int(ts_ms),
            )
            dropped_old = self._pending_job is not None
            if dropped_old:
                self._dropped += 1
            self._pending_job = job
            self._submitted += 1
            self._cond.notify_all()
        return not dropped_old

    def poll_result(self) -> AsyncGroundResult | None:
        """Pop and return the latest completed AsyncGroundResult for the current epoch."""
        with self._cond:
            res = self._latest_result
            self._latest_result = None
            if res is not None and res.epoch != self._epoch:
                return None
            return res

    def pop_last_error(self) -> Exception | None:
        """Pop and return the latest background grounder exception for the current epoch."""
        with self._cond:
            err = self._last_error
            self._last_error = None
            return err

    def reset_pending(self) -> None:
        """Advance epoch and discard any pending job, stale error, or unconsumed result."""
        with self._cond:
            self._epoch += 1
            if self._pending_job is not None:
                self._dropped += 1
            self._pending_job = None
            self._latest_result = None
            self._last_error = None

    def stats(self) -> dict[str, Any]:
        """Return thread-safe worker counters & mean latency."""
        with self._cond:
            total_done = self._completed + self._failed
            mean_ms = (self._total_infer_ms / float(total_done)) if total_done > 0 else 0.0
            return {
                "running": self._running,
                "submitted": self._submitted,
                "completed": self._completed,
                "dropped": self._dropped,
                "failed": self._failed,
                "mean_infer_ms": round(mean_ms, 3),
                "epoch": self._epoch,
            }


__all__ = ["AsyncGroundResult", "AsyncKeyframeGrounder"]
