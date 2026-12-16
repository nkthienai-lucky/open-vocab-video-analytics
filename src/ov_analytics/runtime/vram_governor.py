"""VramBudgetGovernor bound to OV_ERROR_REGISTRY, with per-component tier accounting."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace

from cv_edge_sdk.observability.errors import ErrorRegistry
from cv_edge_sdk.observability.logging import StructuredLogger
from cv_edge_sdk.runtime.nvml_probe import GpuMemoryProbe
from cv_edge_sdk.runtime.vram_governor import TierLease, TierName, VramBudgetConfig
from cv_edge_sdk.runtime.vram_governor import VramBudgetGovernor as _SdkVramBudgetGovernor

from ov_analytics.errors import OV_ERROR_REGISTRY


class VramBudgetGovernor(_SdkVramBudgetGovernor):
    """SDK governor that charges a tier for all of its resident components.

    The SDK reserves the largest single lease a tier has seen, which under-counts a tier whose
    models stay loaded side by side (OWLv2 and SigLIP 2 are both "hot"). Here a tier's
    reservation is the sum of the components admitted since the tier was last empty.

    A lease carries no component identity, so its `estimated_mb` is used as one: repeated and
    nested leases for the same estimate are one component, and two components that declare the
    same estimate in the same tier are counted once. A lease without an estimate reserves the
    tier's configured budget, which covers the components up to that size.
    """

    def __init__(
        self,
        config: VramBudgetConfig | None = None,
        *,
        probe: GpuMemoryProbe | None = None,
        logger: StructuredLogger | None = None,
        clock: Callable[[], float] = time.monotonic,
        registry: ErrorRegistry = OV_ERROR_REGISTRY,
    ) -> None:
        super().__init__(
            config,
            probe=probe,
            logger=logger,
            clock=clock,
            registry=registry,
        )
        tiers: tuple[TierName, ...] = ("hot", "mask", "vlm")
        # Both guarded by the SDK's `_lock`.
        self._admitted: dict[TierName, set[int]] = {t: set() for t in tiers}
        self._admitting: dict[TierName, Counter[int]] = {t: Counter() for t in tiers}

    def _finish_admitting(self, tier: TierName, component: int) -> None:
        pending = self._admitting[tier]
        pending[component] -= 1
        if pending[component] <= 0:
            del pending[component]

    @contextmanager
    def acquire_tier(
        self,
        tier: TierName,
        estimated_mb: int | None = None,
    ) -> Iterator[TierLease]:
        if estimated_mb is not None:
            if isinstance(estimated_mb, bool) or not isinstance(estimated_mb, int):
                raise ValueError(f"estimated_mb must be int, got {type(estimated_mb).__name__}")
            if estimated_mb < 0:
                raise ValueError(f"estimated_mb must be >= 0, got {estimated_mb}")

        with self._lock:
            admitted = self._admitted[tier]
            if self._resident_mb[tier] == 0:
                admitted.clear()
            components = admitted | set(self._admitting[tier])
            if estimated_mb is None:
                tier_mb = max(self._default_mb_for(tier), sum(components))
            else:
                tier_mb = sum(components | {estimated_mb})
                # Visible to concurrent admissions before the SDK has granted this one.
                self._admitting[tier][estimated_mb] += 1

        granted = False
        try:
            # The SDK admits `tier_mb - resident` and raises the tier's reservation to `tier_mb`.
            with super().acquire_tier(tier, tier_mb) as lease:
                granted = True
                if estimated_mb is None:
                    yield replace(lease, reserved_mb=self._default_mb_for(tier))
                else:
                    with self._lock:
                        self._admitted[tier].add(estimated_mb)
                        self._finish_admitting(tier, estimated_mb)
                    yield replace(lease, reserved_mb=estimated_mb)
        finally:
            if not granted and estimated_mb is not None:
                with self._lock:
                    self._finish_admitting(tier, estimated_mb)


__all__ = ["VramBudgetGovernor"]
