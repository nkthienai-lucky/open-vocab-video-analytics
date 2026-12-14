"""Asynchronous non-blocking background keyframe grounder with 1-slot drop-oldest."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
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


@dataclass(slots=True)
class _GroundJob:
    frame_idx: int
    frame_bgr: np.ndarray
    prompts: tuple[str, ...]
    score_threshold: float


class AsyncKeyframeGrounder:
    """Decouple slow keyframe open-vocab detection from hot-path tracking FPS."""

    def __init__(
        self,
        grounder: BaseOpenVocabGrounder,
        *,
        governor: VramBudgetGovernor | None = None,
        tier_name: Literal["hot", "mask", "vlm"] = "hot",
    ) -> None:
        self._grounder = grounder
        self._governor = governor
        self._tier_name: Literal["hot", "mask", "vlm"] = tier_name

        self._cond = threading.Condition()
        self._pending_job: _GroundJob | None = None
        self._latest_result: AsyncGroundResult | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._running = False
        self._closed_explicitly = False

        self._submitted = 0
        self._completed = 0
        self._dropped = 0
        self._failed = 0
        self._total_infer_ms = 0.0

    def _start_locked(self) -> None:
        if self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set():
            self._running = True
            return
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
            self._stop_event.set()
            self._running = False
            self._pending_job = None
            self._latest_result = None
            thread = self._thread
            self._cond.notify_all()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=float(timeout_sec))
            if not thread.is_alive():
                with self._cond:
                    if self._thread is thread:
                        self._thread = None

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
                    lease_ctx = (
                        self._governor.acquire_tier(self._tier_name)
                        if self._governor is not None
                        else nullcontext()
                    )
                    with lease_ctx:
                        dets = list(
                            self._grounder.ground(
                                job.frame_bgr,
                                job.prompts,
                                score_threshold=job.score_threshold,
                            )
                        )
                    infer_ms = (time.perf_counter() - t0) * 1000.0
                    res = AsyncGroundResult(
                        frame_idx=job.frame_idx,
                        detections=dets,
                        infer_ms=infer_ms,
                    )
                    with self._cond:
                        self._completed += 1
                        self._total_infer_ms += infer_ms
                        if not stop_evt.is_set():
                            self._latest_result = res
                except BaseException:
                    infer_ms = (time.perf_counter() - t0) * 1000.0
                    with self._cond:
                        self._failed += 1
                        self._total_infer_ms += infer_ms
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
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.size == 0:
            raise ov_error("CV_GROUND_003", "frame_bgr must be a non-empty HxWx3 array")

        job = _GroundJob(
            frame_idx=int(frame_idx),
            frame_bgr=frame_bgr.copy(),
            prompts=cleaned,
            score_threshold=float(score_threshold),
        )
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
            dropped_old = self._pending_job is not None
            if dropped_old:
                self._dropped += 1
            self._pending_job = job
            self._submitted += 1
            self._cond.notify_all()
        return not dropped_old

    def poll_result(self) -> AsyncGroundResult | None:
        """Pop and return the latest completed AsyncGroundResult, if any."""
        with self._cond:
            res = self._latest_result
            self._latest_result = None
            return res

    def reset_pending(self) -> None:
        """Discard any pending job or unconsumed result (used on scene reset)."""
        with self._cond:
            if self._pending_job is not None:
                self._dropped += 1
            self._pending_job = None
            self._latest_result = None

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
            }


__all__ = ["AsyncGroundResult", "AsyncKeyframeGrounder"]
