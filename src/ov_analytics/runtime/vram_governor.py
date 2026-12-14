"""Deterministic 3-tier VRAM Budget Governor for RTX 5060 8GB."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

from cv_edge_sdk.observability.logging import StructuredLogger

from ov_analytics.errors import ov_error, scrub_ov_secrets
from ov_analytics.runtime.nvml_probe import GpuMemoryProbe, NullGpuProbe
from ov_analytics.schemas import VramBudgetConfig

TierName = Literal["hot", "mask", "vlm"]
GovernorState = Literal["HOT_ONLY", "MASK_ACTIVE", "VLM_BURST", "SHEDDING"]

_ALL_TIERS: tuple[TierName, ...] = ("hot", "mask", "vlm")


@dataclass(frozen=True, slots=True)
class VramLease:
    """Active execution lease granted by VramBudgetGovernor."""

    lease_id: str
    tier: TierName
    reserved_mb: int


class VramBudgetGovernor:
    """Thread-safe admission controller preventing OOM and ABBA deadlocks across 3 tiers."""

    def __init__(
        self,
        config: VramBudgetConfig | None = None,
        *,
        probe: GpuMemoryProbe | None = None,
        logger: StructuredLogger | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config if config is not None else VramBudgetConfig()
        self._probe: GpuMemoryProbe = (
            probe if probe is not None else NullGpuProbe(total_mb=self.config.physical_vram_mb)
        )
        self._logger = logger
        self._clock = clock
        self._lock = threading.RLock()

        self._active_leases: dict[TierName, int] = {t: 0 for t in _ALL_TIERS}
        self._resident_mb: dict[TierName, int] = {t: 0 for t in _ALL_TIERS}
        self._tier_gen: dict[TierName, int] = {t: 0 for t in _ALL_TIERS}
        self._shed_handlers: dict[TierName, dict[str, Callable[[], None]]] = {
            t: {} for t in _ALL_TIERS
        }
        self._pending_shed: set[TierName] = set()
        self._shed_until: float = 0.0
        self._in_shed_cooldown: bool = False

    def _default_mb_for(self, tier: TierName) -> int:
        if tier == "hot":
            return self.config.hot_tier_mb
        if tier == "mask":
            return self.config.mask_tier_mb
        return self.config.vlm_tier_mb

    def _refresh_shedding_locked(self) -> None:
        if self._in_shed_cooldown and self._clock() >= self._shed_until:
            self._in_shed_cooldown = False

    def _compute_active_state_locked(self) -> GovernorState:
        self._refresh_shedding_locked()
        if self._in_shed_cooldown:
            return "SHEDDING"
        if self._active_leases["vlm"] > 0 or self._resident_mb["vlm"] > 0:
            return "VLM_BURST"
        if self._active_leases["mask"] > 0 or self._resident_mb["mask"] > 0:
            return "MASK_ACTIVE"
        return "HOT_ONLY"

    @property
    def state(self) -> GovernorState:
        with self._lock:
            return self._compute_active_state_locked()

    @property
    def total_managed_mb(self) -> int:
        with self._lock:
            return sum(self._resident_mb.values())

    def active_leases_for(self, tier: TierName) -> int:
        with self._lock:
            return self._active_leases[tier]

    def resident_mb_for(self, tier: TierName) -> int:
        with self._lock:
            return self._resident_mb[tier]

    def register_shed_handler(
        self,
        tier: TierName,
        handler: Callable[[], None],
        *,
        key: str = "default",
    ) -> None:
        """Register a named weight-eviction callback invoked outside the governor lock."""
        with self._lock:
            self._shed_handlers[tier][key] = handler

    def _shed_order_for(self, requesting_tier: TierName) -> tuple[TierName, ...]:
        if requesting_tier == "hot":
            return ("vlm", "mask")
        if requesting_tier == "mask":
            return ("vlm",)
        return ("mask",)

    def _can_admit_locked(self, tier: TierName, req_mb: int) -> tuple[bool, int, int, int]:
        current_res = self._resident_mb[tier]
        delta_managed = max(0, req_mb - current_res)
        projected_managed = sum(self._resident_mb.values()) + delta_managed
        probe_used = max(0, int(self._probe.used_vram_mb()))
        physical_ceiling = self.config.physical_vram_mb - self.config.driver_safety_margin_mb
        projected_physical = probe_used + delta_managed
        ok = projected_managed <= self.config.hard_ceiling_mb and (
            projected_physical <= physical_ceiling
        )
        return ok, projected_managed, projected_physical, physical_ceiling

    def _invoke_shed_unlocked(
        self,
        candidates: list[tuple[TierName, int, Callable[[], None]]],
    ) -> None:
        shed_done: list[tuple[TierName, int]] = []
        try:
            for target_tier, snap_gen, handler in candidates:
                handler()
                shed_done.append((target_tier, snap_gen))
        finally:
            if shed_done:
                with self._lock:
                    for target_tier, snap_gen in shed_done:
                        if (
                            self._active_leases[target_tier] == 0
                            and self._tier_gen[target_tier] == snap_gen
                        ):
                            self._resident_mb[target_tier] = 0
                            self._pending_shed.discard(target_tier)

    def _composite_handler_locked(self, tier: TierName) -> Callable[[], None] | None:
        handlers = list(self._shed_handlers[tier].values())
        if not handlers:
            return None

        def _run_all() -> None:
            first_exc: BaseException | None = None
            for fn in handlers:
                try:
                    fn()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
            if first_exc is not None:
                raise first_exc

        return _run_all

    def evict_tier(self, tier: TierName) -> bool:
        """Explicitly evict a cached tier's resident weights if no active lease is held."""
        handler: Callable[[], None] | None = None
        snap_gen = 0
        with self._lock:
            if self._active_leases[tier] > 0:
                return False
            if self._resident_mb[tier] == 0 and not self._shed_handlers[tier]:
                return True
            snap_gen = self._tier_gen[tier]
            handler = self._composite_handler_locked(tier)
            if handler is None:
                self._resident_mb[tier] = 0
                return True
        handler()
        with self._lock:
            if self._active_leases[tier] == 0 and self._tier_gen[tier] == snap_gen:
                self._resident_mb[tier] = 0
                self._pending_shed.discard(tier)
                return True
            return False

    @contextmanager
    def acquire_tier(
        self,
        tier: TierName,
        estimated_mb: int | None = None,
    ) -> Iterator[VramLease]:
        """Acquire a GPU execution lease for a tier, shedding idle tiers if safe."""
        if estimated_mb is None:
            req_mb = self._default_mb_for(tier)
        else:
            if isinstance(estimated_mb, bool) or not isinstance(estimated_mb, int):
                raise ValueError(f"estimated_mb must be int, got {type(estimated_mb).__name__}")
            if estimated_mb < 0:
                raise ValueError(f"estimated_mb must be >= 0, got {estimated_mb}")
            req_mb = estimated_mb

        # Step 1: Cooldown & initial admission check + collect safe shed candidates under lock.
        candidates: list[tuple[TierName, int, Callable[[], None]]] = []
        with self._lock:
            self._refresh_shedding_locked()
            if self._in_shed_cooldown and tier in ("mask", "vlm"):
                raise ov_error(
                    "CV_VRAM_001",
                    f"Tier '{tier}' rejected during SHEDDING cooldown",
                    details={"tier": tier, "state": "SHEDDING"},
                )
            ok, proj_m, proj_p, phys_ceil = self._can_admit_locked(tier, req_mb)
            if not ok:
                for other in self._shed_order_for(tier):
                    if self._active_leases[other] == 0 and self._resident_mb[other] > 0:
                        handler = self._composite_handler_locked(other)
                        if handler is not None:
                            candidates.append((other, self._tier_gen[other], handler))
                        else:
                            # No external handler registered; drop accounting cleanly.
                            self._resident_mb[other] = 0

        # Step 2: Run shed handlers outside self._lock to eliminate ABBA deadlocks.
        if candidates:
            self._invoke_shed_unlocked(candidates)

        # Step 3: Re-check admission and grant lease atomically under lock.
        lease_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._refresh_shedding_locked()
            if self._in_shed_cooldown and tier in ("mask", "vlm"):
                raise ov_error(
                    "CV_VRAM_001",
                    f"Tier '{tier}' rejected during SHEDDING cooldown",
                    details={"tier": tier, "state": "SHEDDING"},
                )
            ok, proj_m, proj_p, phys_ceil = self._can_admit_locked(tier, req_mb)
            if not ok:
                if self._logger is not None:
                    self._logger.warning(
                        "VRAM admission rejected",
                        error_code="CV_VRAM_001",
                        context={
                            "tier": tier,
                            "requested_mb": req_mb,
                            "projected_managed_mb": proj_m,
                            "hard_ceiling_mb": self.config.hard_ceiling_mb,
                            "projected_physical_mb": proj_p,
                            "physical_ceiling_mb": phys_ceil,
                        },
                    )
                raise ov_error(
                    "CV_VRAM_001",
                    (
                        f"Insufficient VRAM budget for tier '{tier}': "
                        f"managed={proj_m}/{self.config.hard_ceiling_mb} MiB, "
                        f"physical={proj_p}/{phys_ceil} MiB"
                    ),
                    details={
                        "tier": tier,
                        "requested_mb": req_mb,
                        "projected_managed_mb": proj_m,
                        "hard_ceiling_mb": self.config.hard_ceiling_mb,
                        "projected_physical_mb": proj_p,
                        "physical_ceiling_mb": phys_ceil,
                    },
                )

            self._active_leases[tier] += 1
            self._tier_gen[tier] += 1
            if req_mb > self._resident_mb[tier]:
                self._resident_mb[tier] = req_mb
            lease = VramLease(lease_id=lease_id, tier=tier, reserved_mb=req_mb)

        try:
            yield lease
        finally:
            deferred_handler: Callable[[], None] | None = None
            deferred_gen = 0
            with self._lock:
                self._active_leases[tier] = max(0, self._active_leases[tier] - 1)
                if self._active_leases[tier] == 0 and tier in self._pending_shed:
                    deferred_gen = self._tier_gen[tier]
                    deferred_handler = self._composite_handler_locked(tier)
                    if deferred_handler is None:
                        self._resident_mb[tier] = 0
                        self._pending_shed.discard(tier)
            if deferred_handler is not None:
                deferred_handler()
                with self._lock:
                    if self._active_leases[tier] == 0 and self._tier_gen[tier] == deferred_gen:
                        self._resident_mb[tier] = 0
                        self._pending_shed.discard(tier)

    def record_oom_shedding(self, exc: BaseException) -> None:
        """Enter SHEDDING state on CUDA OOM and evict non-hot tiers safely."""
        to_shed_now: list[tuple[TierName, int, Callable[[], None]]] = []
        with self._lock:
            self._in_shed_cooldown = True
            self._shed_until = self._clock() + self.config.shed_cooldown_sec
            for tier in ("vlm", "mask"):
                if self._active_leases[tier] == 0:
                    handler = self._composite_handler_locked(tier)
                    if handler is not None and self._resident_mb[tier] > 0:
                        to_shed_now.append((tier, self._tier_gen[tier], handler))
                    else:
                        self._resident_mb[tier] = 0
                else:
                    self._pending_shed.add(tier)

        if to_shed_now:
            self._invoke_shed_unlocked(to_shed_now)

        if self._logger is not None:
            self._logger.critical(
                f"CUDA OOM shedding triggered: {scrub_ov_secrets(exc)}",
                error_code="CV_VRAM_002",
                context={"shed_cooldown_sec": self.config.shed_cooldown_sec},
            )
