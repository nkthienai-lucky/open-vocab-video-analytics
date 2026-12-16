"""Bounded drop-oldest background worker decoupling crop encoding, Re-ID & WAL indexing."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np
from cv_edge_sdk.tracking.types import TrackOutput

from ov_analytics.adapters.protocols import BaseEmbeddingEncoder
from ov_analytics.errors import ov_error
from ov_analytics.runtime import TierName, VramBudgetGovernor


@dataclass(frozen=True, slots=True)
class EmbedIndexJob:
    """Single bounded crop batch queued for asynchronous encoding & indexing."""

    epoch: int
    pipeline_epoch: int
    frame_idx: int
    ts_ms: int
    frame_wh: tuple[int, int]
    selected_tracks: tuple[TrackOutput, ...]
    selected_crops: tuple[np.ndarray, ...]
    unencoded_active: tuple[TrackOutput, ...]
    live_offset_ids: tuple[int, ...]
    class_labels: tuple[str, ...] = ()
    # Set when the crops come from an earlier frame than `frame_idx` (async grounding): the
    # observation is recorded at that frame, while Re-ID state stays on `frame_idx`.
    obs_frame_idx: int | None = None
    obs_ts_ms: int | None = None
    obs_boxes: tuple[tuple[float, float, float, float], ...] = ()
    obs_recovered: tuple[bool, ...] = ()


class AsyncEmbedIndexWorker:
    """Bounded drop-oldest background worker decoupling SigLIP 2 + Re-ID + SQLite from hot path."""

    def __init__(
        self,
        encoder: BaseEmbeddingEncoder,
        on_complete: Callable[[EmbedIndexJob, np.ndarray], int],
        *,
        max_queue: int = 2,
        governor: VramBudgetGovernor | None = None,
        tier_name: TierName = "hot",
        on_outcome: Callable[[bool], None] | None = None,
    ) -> None:
        if isinstance(max_queue, bool) or not isinstance(max_queue, int) or max_queue < 1:
            raise ValueError(f"max_queue must be strict int >= 1, got {max_queue!r}")
        if tier_name not in ("hot", "mask", "vlm"):
            raise ValueError(f"tier_name must be 'hot', 'mask', or 'vlm', got {tier_name!r}")

        self._encoder = encoder
        self._on_complete = on_complete
        # Called with False for a job that raised and True for one that encoded and indexed
        # crops. A job without crops never touches the encoder, so it reports nothing.
        self._on_outcome = on_outcome
        self._max_queue = int(max_queue)
        self._governor = governor
        self._tier_name: TierName = tier_name

        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._running = False
        self._closed_explicitly = False
        self._epoch = 0
        self._queue: deque[EmbedIndexJob] = deque()
        self._busy = False
        self._last_error: Exception | None = None

        self._submitted = 0
        self._dropped = 0
        self._completed = 0
        self._failed = 0
        self._indexed_total = 0
        self._total_embed_ms = 0.0

    def _start_locked(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            if not self._stop_event.is_set() and self._running:
                self._closed_explicitly = False
                return
            raise ov_error(
                "CV_GROUND_002",
                "Cannot restart AsyncEmbedIndexWorker while previous worker thread is still "
                "stopping",
            )
        self._closed_explicitly = False
        self._stop_event = threading.Event()
        self._running = True
        evt = self._stop_event
        t = threading.Thread(
            target=self._worker_loop,
            args=(evt,),
            name="ov-async-embed-worker",
            daemon=True,
        )
        self._thread = t
        t.start()

    def start(self) -> None:
        """Start the background embed/index thread idempotently."""
        with self._cond:
            self._start_locked()

    def stop(self, timeout_sec: float = 5.0) -> None:
        """Signal stop, discard queued jobs, and join worker thread."""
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
            self._queue.clear()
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
        est = getattr(self._encoder, "estimated_vram_mb", None)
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
                    while not self._queue and not stop_evt.is_set():
                        self._cond.wait(timeout=0.05)
                    if stop_evt.is_set():
                        break
                    job = self._queue.popleft()
                    if job.epoch != self._epoch:
                        self._cond.notify_all()
                        continue
                    self._busy = True

                t0 = time.perf_counter()
                try:
                    with self._acquire_governor_ctx():
                        if job.selected_crops:
                            embeddings = self._encoder.encode_crops(job.selected_crops)
                        else:
                            dim = int(getattr(self._encoder, "dim", 768))
                            embeddings = np.empty((0, dim), dtype=np.float32)

                    with self._cond:
                        stale = stop_evt.is_set() or job.epoch != self._epoch
                    if not stale:
                        indexed_n = int(self._on_complete(job, embeddings))
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        if self._on_outcome is not None and job.selected_crops:
                            self._on_outcome(True)
                        with self._cond:
                            self._completed += 1
                            self._indexed_total += max(0, indexed_n)
                            self._total_embed_ms += elapsed_ms
                            self._busy = False
                            self._cond.notify_all()
                    else:
                        with self._cond:
                            self._busy = False
                            self._cond.notify_all()
                except Exception as exc:
                    if self._on_outcome is not None:
                        self._on_outcome(False)
                    with self._cond:
                        self._failed += 1
                        if (
                            not stop_evt.is_set()
                            and job.epoch == self._epoch
                            and self._last_error is None
                        ):
                            self._last_error = exc
                        self._busy = False
                        self._cond.notify_all()
        finally:
            with self._cond:
                self._busy = False
                if self._thread is current:
                    self._running = False
                    self._thread = None
                self._cond.notify_all()

    def submit(
        self,
        *,
        frame_idx: int,
        ts_ms: int,
        frame_wh: tuple[int, int],
        selected_tracks: Sequence[TrackOutput],
        selected_crops: Sequence[np.ndarray],
        unencoded_active: Sequence[TrackOutput],
        live_offset_ids: Sequence[int],
        class_labels: Sequence[str] = (),
        pipeline_epoch: int = 0,
        obs_frame_idx: int | None = None,
        obs_ts_ms: int | None = None,
        obs_boxes: Sequence[tuple[float, float, float, float]] = (),
        obs_recovered: Sequence[bool] = (),
    ) -> bool:
        """Copy small crops and enqueue job (drop-oldest when queue full)."""
        if len(selected_tracks) != len(selected_crops):
            raise ov_error(
                "CV_GROUND_003",
                f"selected_tracks ({len(selected_tracks)}) != "
                f"selected_crops ({len(selected_crops)})",
            )
        copied_crops = tuple(np.ascontiguousarray(crop).copy() for crop in selected_crops)
        with self._cond:
            if self._closed_explicitly:
                raise ov_error("CV_GROUND_002", "AsyncEmbedIndexWorker has been stopped")
            if (
                not self._running
                or self._thread is None
                or not self._thread.is_alive()
                or self._stop_event.is_set()
            ):
                self._start_locked()
            job = EmbedIndexJob(
                epoch=self._epoch,
                pipeline_epoch=int(pipeline_epoch),
                frame_idx=int(frame_idx),
                ts_ms=int(ts_ms),
                frame_wh=(int(frame_wh[0]), int(frame_wh[1])),
                selected_tracks=tuple(selected_tracks),
                selected_crops=copied_crops,
                unencoded_active=tuple(unencoded_active),
                live_offset_ids=tuple(int(x) for x in live_offset_ids),
                class_labels=tuple(str(lbl) for lbl in class_labels),
                obs_frame_idx=obs_frame_idx,
                obs_ts_ms=obs_ts_ms,
                obs_boxes=tuple(obs_boxes),
                obs_recovered=tuple(obs_recovered),
            )
            dropped_old = False
            if len(self._queue) >= self._max_queue:
                self._queue.popleft()
                self._dropped += 1
                dropped_old = True
            self._queue.append(job)
            self._submitted += 1
            self._cond.notify_all()
            return not dropped_old

    def reset_pending(self) -> None:
        """Advance monotonic epoch and discard queued jobs + stale error (on tracking reset)."""
        with self._cond:
            self._epoch += 1
            self._queue.clear()
            self._last_error = None
            self._cond.notify_all()

    def pop_last_error(self) -> Exception | None:
        """Return and clear the latest active-epoch background worker exception, if any."""
        with self._cond:
            err = self._last_error
            self._last_error = None
            return err

    def current_epoch(self) -> int:
        with self._cond:
            return self._epoch

    def drain(self, timeout_sec: float = 2.0) -> bool:
        """Wait until queued and in-flight jobs finish (best-effort helper)."""
        if (
            isinstance(timeout_sec, bool)
            or not isinstance(timeout_sec, (int, float))
            or not math.isfinite(float(timeout_sec))
            or float(timeout_sec) <= 0.0
        ):
            raise ValueError(f"timeout_sec must be finite > 0.0, got {timeout_sec!r}")
        deadline = time.monotonic() + float(timeout_sec)
        with self._cond:
            while (self._queue or self._busy) and time.monotonic() < deadline:
                remaining = max(1e-4, deadline - time.monotonic())
                self._cond.wait(timeout=min(0.05, remaining))
            return not self._queue and not self._busy

    def stats(self) -> dict[str, Any]:
        with self._cond:
            return {
                "running": self._running,
                "submitted": self._submitted,
                "dropped": self._dropped,
                "completed": self._completed,
                "failed": self._failed,
                "indexed_total": self._indexed_total,
                "queue_depth": len(self._queue),
                "mean_embed_ms": round(self._total_embed_ms / max(1, self._completed), 3),
            }


__all__ = ["AsyncEmbedIndexWorker", "EmbedIndexJob"]
