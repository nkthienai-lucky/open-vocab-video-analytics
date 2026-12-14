"""Model adapter protocols and deterministic CPU fixtures for M1 testing."""

from __future__ import annotations

from ov_analytics.adapters.protocols import (
    BaseEmbeddingEncoder,
    BaseOpenVocabGrounder,
    BaseVideoMaskTracker,
    BaseVideoVlm,
    SyntheticEmbeddingEncoder,
    SyntheticGrounder,
)

__all__ = [
    "BaseEmbeddingEncoder",
    "BaseOpenVocabGrounder",
    "BaseVideoMaskTracker",
    "BaseVideoVlm",
    "SyntheticEmbeddingEncoder",
    "SyntheticGrounder",
]
