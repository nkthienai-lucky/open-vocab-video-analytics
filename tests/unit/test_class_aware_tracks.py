"""A rider whose box overlaps the horse under it can only get a track with `class_aware_tracks`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from cv_edge_sdk.ingest.motion_gate import MotionGateConfig
from cv_edge_sdk.ingest.protocol import VideoFrame

from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline import HotPathPipeline
from ov_analytics.schemas import OpenVocabDetection, PipelineConfig

# IoU 0.55: above the tracker preset's spawn guard (0.45) and duplicate threshold (0.50).
HORSE = (100.0, 100.0, 300.0, 250.0)
RIDER = (150.0, 60.0, 290.0, 240.0)


class _Grounder:
    estimated_vram_mb = 0

    def __init__(self) -> None:
        self.calls = 0

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        self.calls += 1
        horse = OpenVocabDetection(xyxy=HORSE, conf=0.9, label="a horse", prompt_index=0)
        rider = OpenVocabDetection(xyxy=RIDER, conf=0.8, label="a person", prompt_index=1)
        # The horse is established first, the rider is detected from the third call on.
        return [horse] if self.calls <= 2 else [horse, rider]


class _Encoder:
    estimated_vram_mb = 0
    dim = 4

    def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        return np.tile(np.eye(1, 4, dtype=np.float32), (len(crops_bgr), 1))

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        return np.tile(np.eye(1, 4, dtype=np.float32), (len(texts), 1))


def _emitted_track_count(
    tmp_path: Path, backend: Literal["rust", "python"], **overrides: Any
) -> int:
    config = PipelineConfig.for_open_vocab(
        cam_id="cam",
        keyframe_interval=1,
        embedding_dim=4,
        enable_cmc=False,
        enable_reid_recovery=False,
        motion_gate=MotionGateConfig(enabled=False),
        **overrides,
    )
    index = SemanticVideoIndex(tmp_path / f"{backend}.sqlite3", embedding_dim=4)
    frame = np.zeros((360, 480, 3), dtype=np.uint8)
    try:
        with HotPathPipeline(
            config,
            grounder=_Grounder(),
            encoder=_Encoder(),
            index=index,
            tracker_backend=backend,
            publish_jpeg=False,
        ) as pipeline:
            for i in range(10):
                result = pipeline.process_frame(
                    VideoFrame(frame_idx=i, ts_ms=i * 40, frame_bgr=frame, cam_id="cam"),
                    ["a horse", "a person"],
                )
            return len(result.tracks)
    finally:
        index.close()


@pytest.fixture(params=["python", "rust"])
def backend(request: pytest.FixtureRequest) -> str:
    if request.param == "rust":
        pytest.importorskip("cv_edge_sdk_rs")
    return str(request.param)


def test_default_config_suppresses_the_overlapping_rider(
    tmp_path: Path, backend: Literal["rust", "python"]
) -> None:
    assert _emitted_track_count(tmp_path, backend) == 1


def test_class_aware_tracks_keep_horse_and_rider(
    tmp_path: Path, backend: Literal["rust", "python"]
) -> None:
    assert _emitted_track_count(tmp_path, backend, class_aware_tracks=True) == 2
