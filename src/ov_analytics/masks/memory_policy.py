"""Bounded streaming memory bank policy preventing OOM on long videos (LVOS/RTSP)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from cv_edge_sdk.observability.logging import StructuredLogger


@dataclass(frozen=True, slots=True)
class MemorySlot:
    """Metadata describing a frame slot retained in the streaming memory bank."""

    frame_idx: int
    is_seed: bool
    token_cost: int = 1


@dataclass(frozen=True, slots=True)
class MemoryAdmissionResult:
    """Result of admitting a frame into BoundedMemoryBankPolicy."""

    retained_frames: tuple[int, ...]
    evicted_frames: tuple[int, ...]


class BoundedMemoryBankPolicy:
    """O(1)-VRAM FIFO sliding memory window with permanently pinned seed anchors."""

    def __init__(
        self,
        *,
        max_pinned_seed_frames: int = 1,
        max_recent_frames: int = 6,
        max_total_entries: int = 8,
        pin_first_seed: bool = True,
        logger: StructuredLogger | None = None,
    ) -> None:
        for name, val in (
            ("max_pinned_seed_frames", max_pinned_seed_frames),
            ("max_recent_frames", max_recent_frames),
            ("max_total_entries", max_total_entries),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be positive int, got {val!r}")
        if max_total_entries < max_pinned_seed_frames + 1:
            raise ValueError(
                f"max_total_entries ({max_total_entries}) must be >= "
                f"max_pinned_seed_frames + 1 ({max_pinned_seed_frames + 1})"
            )
        self.max_pinned_seed_frames = max_pinned_seed_frames
        self.max_recent_frames = max_recent_frames
        self.max_total_entries = max_total_entries
        self.pin_first_seed = bool(pin_first_seed)
        self._logger = logger

        self._seeds: OrderedDict[int, MemorySlot] = OrderedDict()
        self._recent: OrderedDict[int, MemorySlot] = OrderedDict()

    def __len__(self) -> int:
        return len(self._seeds) + len(self._recent)

    @property
    def seed_frames(self) -> tuple[int, ...]:
        return tuple(self._seeds.keys())

    @property
    def recent_frames(self) -> tuple[int, ...]:
        return tuple(self._recent.keys())

    def retained_frames(self) -> tuple[int, ...]:
        return tuple(self._seeds.keys()) + tuple(self._recent.keys())

    def reset(self) -> None:
        self._seeds.clear()
        self._recent.clear()

    def record_frame(
        self,
        frame_idx: int,
        *,
        is_seed: bool = False,
        token_cost: int = 1,
    ) -> MemoryAdmissionResult:
        """Admit frame_idx into memory bank, returning any FIFO-evicted frame indices."""
        if isinstance(frame_idx, bool) or not isinstance(frame_idx, int) or frame_idx < 0:
            raise ValueError(f"frame_idx must be non-negative int, got {frame_idx!r}")
        if isinstance(token_cost, bool) or not isinstance(token_cost, int) or token_cost < 1:
            raise ValueError(f"token_cost must be positive int, got {token_cost!r}")

        evicted: list[int] = []

        # Rule 1: An already-pinned seed stays pinned regardless of subsequent is_seed=False calls.
        if frame_idx in self._seeds:
            return MemoryAdmissionResult(
                retained_frames=self.retained_frames(),
                evicted_frames=(),
            )

        if is_seed:
            if len(self._seeds) < self.max_pinned_seed_frames:
                self._recent.pop(frame_idx, None)
                self._seeds[frame_idx] = MemorySlot(
                    frame_idx=frame_idx,
                    is_seed=True,
                    token_cost=token_cost,
                )
            elif self.pin_first_seed:
                # Keep original anchor seed(s) pinned; demote extra seed into sliding window.
                if frame_idx in self._recent:
                    self._recent.move_to_end(frame_idx)
                else:
                    self._recent[frame_idx] = MemorySlot(
                        frame_idx=frame_idx,
                        is_seed=False,
                        token_cost=token_cost,
                    )
            else:
                # Replace oldest seed when pin_first_seed is explicitly False.
                evicted_seed, _ = self._seeds.popitem(last=False)
                evicted.append(evicted_seed)
                self._recent.pop(frame_idx, None)
                self._seeds[frame_idx] = MemorySlot(
                    frame_idx=frame_idx,
                    is_seed=True,
                    token_cost=token_cost,
                )
        else:
            if frame_idx in self._recent:
                self._recent.move_to_end(frame_idx)
            else:
                self._recent[frame_idx] = MemorySlot(
                    frame_idx=frame_idx,
                    is_seed=False,
                    token_cost=token_cost,
                )

        # Rule 2: Always trim recent window to preserve total_entries <= max_total_entries.
        allowed_recent = min(
            self.max_recent_frames,
            max(0, self.max_total_entries - len(self._seeds)),
        )
        while len(self._recent) > allowed_recent:
            old_idx, _ = self._recent.popitem(last=False)
            evicted.append(old_idx)

        if evicted and self._logger is not None:
            self._logger.info(
                "Memory bank FIFO eviction",
                frame_id=frame_idx,
                error_code="CV_MASK_003",
                context={
                    "evicted_frames": evicted,
                    "retained_count": len(self),
                    "max_total_entries": self.max_total_entries,
                },
            )

        return MemoryAdmissionResult(
            retained_frames=self.retained_frames(),
            evicted_frames=tuple(evicted),
        )
