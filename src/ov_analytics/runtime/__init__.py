"""Runtime utilities: thin re-exports & OV_ERROR_REGISTRY bindings over cv-edge-sdk."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from cv_edge_sdk.inference.multi_tensor import (
    MultiTensorRunner,
    OnnxMultiTensorRunner,
    TrtMultiTensorRunner,
    verify_sidecar_sha256,
)
from cv_edge_sdk.inference.multi_tensor import (
    create_multi_tensor_runner as _sdk_create_multi_tensor_runner,
)
from cv_edge_sdk.observability.errors import ErrorRegistry
from cv_edge_sdk.observability.logging import StructuredLogger
from cv_edge_sdk.runtime.nvml_probe import GpuMemoryProbe, NvmlGpuProbe, StaticGpuProbe
from cv_edge_sdk.runtime.vram_governor import (
    GovernorState,
    TierLease,
    TierName,
    VramBudgetConfig,
)
from cv_edge_sdk.runtime.vram_governor import (
    VramBudgetGovernor as _SdkVramBudgetGovernor,
)

from ov_analytics.errors import OV_ERROR_REGISTRY
from ov_analytics.runtime.ingest_factory import create_video_source
from ov_analytics.runtime.precision_gate import (
    EmbeddingParitySummary,
    assert_precision_gate_passed,
    evaluate_embedding_parity,
)

MultiBackendName = Literal["onnx_cpu", "onnx_cuda", "trt_fp16", "trt_int8"]
BaseMultiTensorRunner = MultiTensorRunner
NullGpuProbe = StaticGpuProbe
VramLease = TierLease


class VramBudgetGovernor(_SdkVramBudgetGovernor):
    """VramBudgetGovernor pre-bound to OV_ERROR_REGISTRY."""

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


def create_multi_tensor_runner(
    model_path: Path | str,
    backend: MultiBackendName,
    *,
    device: str = "cuda:0",
    require_cuda: bool = False,
    verify_sha256: bool = True,
    strict_meta: bool = False,
    registry: ErrorRegistry = OV_ERROR_REGISTRY,
) -> MultiTensorRunner:
    """Create MultiTensorRunner bound to OV_ERROR_REGISTRY."""
    return _sdk_create_multi_tensor_runner(
        model_path,
        backend,
        device=device,
        require_cuda=require_cuda,
        verify_sha256=verify_sha256,
        strict_meta=strict_meta,
        registry=registry,
    )


from ov_analytics.runtime.openvino_multi import (  # noqa: E402
    OpenVinoMultiTensorRunner,
    PerformanceHint,
)
from ov_analytics.runtime.siglip2_edge import (  # noqa: E402
    Siglip2EdgeVisionEncoder,
    preprocess_siglip2_crops,
)

__all__ = [
    "BaseMultiTensorRunner",
    "EmbeddingParitySummary",
    "GovernorState",
    "GpuMemoryProbe",
    "MultiBackendName",
    "MultiTensorRunner",
    "NullGpuProbe",
    "NvmlGpuProbe",
    "OnnxMultiTensorRunner",
    "OpenVinoMultiTensorRunner",
    "PerformanceHint",
    "Siglip2EdgeVisionEncoder",
    "StaticGpuProbe",
    "TierLease",
    "TierName",
    "TrtMultiTensorRunner",
    "VramBudgetConfig",
    "VramBudgetGovernor",
    "VramLease",
    "assert_precision_gate_passed",
    "create_multi_tensor_runner",
    "create_video_source",
    "evaluate_embedding_parity",
    "preprocess_siglip2_crops",
    "verify_sidecar_sha256",
]
