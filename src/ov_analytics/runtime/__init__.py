"""Runtime utilities for VRAM budgeting and GPU probing."""

from __future__ import annotations

from ov_analytics.runtime.multi_tensor_runner import (
    BaseMultiTensorRunner,
    OnnxMultiTensorRunner,
    TrtMultiTensorRunner,
    create_multi_tensor_runner,
)
from ov_analytics.runtime.nvml_probe import GpuMemoryProbe, NullGpuProbe, NvmlGpuProbe
from ov_analytics.runtime.precision_gate import (
    EmbeddingParitySummary,
    assert_precision_gate_passed,
    evaluate_embedding_parity,
)
from ov_analytics.runtime.siglip2_edge import Siglip2EdgeVisionEncoder, preprocess_siglip2_crops
from ov_analytics.runtime.vram_governor import (
    GovernorState,
    TierName,
    VramBudgetGovernor,
    VramLease,
)

__all__ = [
    "BaseMultiTensorRunner",
    "EmbeddingParitySummary",
    "GovernorState",
    "GpuMemoryProbe",
    "NullGpuProbe",
    "NvmlGpuProbe",
    "OnnxMultiTensorRunner",
    "Siglip2EdgeVisionEncoder",
    "TierName",
    "TrtMultiTensorRunner",
    "VramBudgetGovernor",
    "VramLease",
    "assert_precision_gate_passed",
    "create_multi_tensor_runner",
    "evaluate_embedding_parity",
    "preprocess_siglip2_crops",
]
