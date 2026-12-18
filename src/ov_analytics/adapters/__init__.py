"""Model adapter protocols, deterministic CPU fixtures, and Apache-2.0 GPU adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from ov_analytics.adapters.edge_grounder import EdgeOpenVocabAdapter, TextConditionedCpuGrounder
from ov_analytics.adapters.grounding_dino import GroundingDinoAdapter, OmDetTurboGrounder
from ov_analytics.adapters.omdet_support import require_omdet_dependencies
from ov_analytics.adapters.owlv2 import Owlv2Adapter, export_owlv2_vision_onnx
from ov_analytics.adapters.protocols import (
    BaseEmbeddingEncoder,
    BaseOpenVocabGrounder,
    BaseVideoMaskTracker,
    BaseVideoVlm,
    SyntheticEmbeddingEncoder,
    SyntheticGrounder,
)
from ov_analytics.adapters.sam2_tracker import Sam2VideoTrackerAdapter
from ov_analytics.adapters.siglip2 import Siglip2Encoder, export_siglip2_vision_onnx
from ov_analytics.adapters.smolvlm2 import SmolVLM2Adapter


def create_open_vocab_grounder(
    name: Literal["owlv2", "omdet-turbo", "cpu-edge"] = "owlv2",
    *,
    device: str = "cuda:0",
    model_dir: Path | str | None = None,
) -> Owlv2Adapter | OmDetTurboGrounder | TextConditionedCpuGrounder:
    """Open-vocabulary detector for `HotPathPipeline`, by name. OWLv2 is the default.

    `"omdet-turbo"` is opt-in: see `OmDetTurboGrounder` for what it needs and STATUS.md §2.12 for
    how the two compare. `"cpu-edge"` is opt-in: a small text-conditioned detector on OpenVINO CPU
    loaded from `model_dir`, meant for `PipelineConfig.for_cpu_edge`; see STATUS.md §2.13.
    """
    if name == "owlv2":
        return Owlv2Adapter(device=device)
    if name == "omdet-turbo":
        require_omdet_dependencies()
        return OmDetTurboGrounder(device=device)
    if name == "cpu-edge":
        if model_dir is None:
            raise ValueError(
                'the "cpu-edge" grounder needs model_dir, the exported model directory'
            )
        return TextConditionedCpuGrounder(model_dir)
    raise ValueError(f"unknown open-vocabulary grounder {name!r}")


__all__ = [
    "BaseEmbeddingEncoder",
    "BaseOpenVocabGrounder",
    "BaseVideoMaskTracker",
    "BaseVideoVlm",
    "EdgeOpenVocabAdapter",
    "GroundingDinoAdapter",
    "OmDetTurboGrounder",
    "Owlv2Adapter",
    "Sam2VideoTrackerAdapter",
    "Siglip2Encoder",
    "SmolVLM2Adapter",
    "SyntheticEmbeddingEncoder",
    "SyntheticGrounder",
    "TextConditionedCpuGrounder",
    "create_open_vocab_grounder",
    "export_owlv2_vision_onnx",
    "export_siglip2_vision_onnx",
]
