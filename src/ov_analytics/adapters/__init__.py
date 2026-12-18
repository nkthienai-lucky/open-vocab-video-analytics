"""Model adapter protocols, deterministic CPU fixtures, and Apache-2.0 GPU adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from ov_analytics.adapters.edge_grounder import EdgeOpenVocabAdapter, TextConditionedCpuGrounder
from ov_analytics.adapters.grounding_dino import GroundingDinoAdapter, OmDetTurboGrounder
from ov_analytics.adapters.omdet_support import require_omdet_dependencies
from ov_analytics.adapters.omdet_trt import (
    DEFAULT_OMDET_TRT_ENGINE,
    OmdetTurboTrtGrounder,
    load_omdet_trt_or_none,
)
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
    name: Literal["owlv2", "omdet-turbo", "omdet-turbo-trt", "cpu-edge"] = "owlv2",
    *,
    device: str = "cuda:0",
    model_dir: Path | str | None = None,
) -> Owlv2Adapter | OmDetTurboGrounder | OmdetTurboTrtGrounder | TextConditionedCpuGrounder:
    """Open-vocabulary detector for `HotPathPipeline`, by name. OWLv2 is the default.

    `"omdet-turbo-trt"` is OmDet-Turbo on a TensorRT FP16 engine (`model_dir` overrides the engine
    file, or the directory that holds it); see `OmdetTurboTrtGrounder` and STATUS.md section 2.16.
    If `timm`, the weights, TensorRT or the engine are missing, or the engine does not load
    (corrupt, out of memory), it logs one warning line and returns the OWLv2 grounder; the
    TensorRT grounder is returned already loaded.
    `"omdet-turbo"` is opt-in: see `OmDetTurboGrounder` for what it needs and STATUS.md §2.12 for
    how the two compare. `"cpu-edge"` is opt-in: a small text-conditioned detector on OpenVINO CPU
    loaded from `model_dir`, meant for `PipelineConfig.for_cpu_edge`; see STATUS.md §2.13.
    """
    if name == "owlv2":
        return Owlv2Adapter(device=device)
    if name == "omdet-turbo":
        require_omdet_dependencies()
        return OmDetTurboGrounder(device=device)
    if name == "omdet-turbo-trt":
        engine = None if model_dir is None else Path(model_dir)
        if engine is not None and engine.is_dir():
            engine = engine / DEFAULT_OMDET_TRT_ENGINE.name
        grounder = load_omdet_trt_or_none(engine_path=engine, device=device)
        return grounder if grounder is not None else Owlv2Adapter(device=device)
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
    "OmdetTurboTrtGrounder",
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
