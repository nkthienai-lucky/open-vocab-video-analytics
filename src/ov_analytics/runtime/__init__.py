"""Runtime utilities for VRAM budgeting and GPU probing."""

from __future__ import annotations

from ov_analytics.runtime.nvml_probe import GpuMemoryProbe, NullGpuProbe, NvmlGpuProbe
from ov_analytics.runtime.vram_governor import (
    GovernorState,
    TierName,
    VramBudgetGovernor,
    VramLease,
)

__all__ = [
    "GovernorState",
    "GpuMemoryProbe",
    "NullGpuProbe",
    "NvmlGpuProbe",
    "TierName",
    "VramBudgetGovernor",
    "VramLease",
]
