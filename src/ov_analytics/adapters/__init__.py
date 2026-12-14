"""Model adapter protocols, deterministic CPU fixtures, and Apache-2.0 GPU adapters."""

from __future__ import annotations

from ov_analytics.adapters.edge_grounder import EdgeOpenVocabAdapter
from ov_analytics.adapters.grounding_dino import GroundingDinoAdapter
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

__all__ = [
    "BaseEmbeddingEncoder",
    "BaseOpenVocabGrounder",
    "BaseVideoMaskTracker",
    "BaseVideoVlm",
    "EdgeOpenVocabAdapter",
    "GroundingDinoAdapter",
    "Owlv2Adapter",
    "Sam2VideoTrackerAdapter",
    "Siglip2Encoder",
    "SmolVLM2Adapter",
    "SyntheticEmbeddingEncoder",
    "SyntheticGrounder",
    "export_owlv2_vision_onnx",
    "export_siglip2_vision_onnx",
]
