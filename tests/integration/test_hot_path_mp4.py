"""Real-fixture synthetic MP4 integration test for HotPathPipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from cv_edge_sdk.ingest.motion_gate import MotionGateConfig
from cv_edge_sdk.ingest.opencv_source import OpenCvVideoSource
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.adapters.protocols import SyntheticEmbeddingEncoder, SyntheticGrounder
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline.hot_path import HotPathPipeline
from ov_analytics.schemas import NaturalLanguageQuery, PipelineConfig


def _write_synthetic_mp4(path: Path) -> None:
    """Create a 24-frame MP4 with moving colored boxes followed by a static segment."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(path), fourcc, 12.0, (640, 360))
    assert writer.isOpened()
    try:
        for idx in range(24):
            frame = np.full((360, 640, 3), 25, dtype=np.uint8)
            # Freeze scene after frame 12 so MotionGate triggers static_skip.
            step = min(idx, 12)
            red_x = 40 + step * 10
            blue_x = 420 - step * 8
            # BGR: pure red box (top-left) and pure blue box (bottom-right)
            frame[60:140, red_x : red_x + 70] = (10, 10, 240)
            frame[200:290, blue_x : blue_x + 70] = (240, 10, 10)
            writer.write(frame)
    finally:
        writer.release()


def test_hot_path_mp4_end_to_end_retrieval_and_motion_gate(tmp_path: Path) -> None:
    mp4_path = tmp_path / "synthetic_scene.mp4"
    _write_synthetic_mp4(mp4_path)

    cfg = PipelineConfig(
        cam_id="cam-synth-01",
        keyframe_interval=3,
        embedding_dim=768,
        motion_gate=MotionGateConfig(
            enabled=True,
            pixel_diff_threshold=12,
            min_changed_ratio=0.005,
            hold_frames=1,
            max_skip_frames=20,
        ),
    )
    index = SemanticVideoIndex(tmp_path / "index.db", embedding_dim=768, gallery_backend="auto")
    encoder = SyntheticEmbeddingEncoder(dim=768)
    grounder = SyntheticGrounder()
    pipeline = HotPathPipeline(
        cfg,
        grounder=grounder,
        encoder=encoder,
        index=index,
        tracker_backend="auto",
        always_publish_jpeg=True,
    )

    try:
        # LiveFrameHub contract: returns (0, None) before first publish.
        seq0, payload0 = pipeline.live_hub.snapshot()
        assert seq0 == 0
        assert payload0 is None

        with OpenCvVideoSource(mp4_path, cam_id="cam-synth-01") as src:
            summary = pipeline.run_source(src, ["red suitcase", "blue cart"])

        assert summary.frames_read == 24
        assert summary.keyframe_ground_calls >= 2
        assert summary.motion_skips >= 1
        assert summary.embeddings_indexed >= 2
        assert index.track_count() == 2

        seq1, payload1 = pipeline.live_hub.snapshot(include_frame=True)
        assert seq1 == 24
        assert payload1 is not None
        assert "jpeg_b64" in payload1

        q_red = NaturalLanguageQuery(query_text="red suitcase", cam_id="cam-synth-01", top_k=5)
        q_emb = encoder.encode_text([q_red.query_text])[0]
        matches = index.query(q_red, q_emb)

        assert matches
        assert matches[0].class_label == "red suitcase"
        assert matches[0].calibrated_score > 0.5

        with OpenCvVideoSource(mp4_path) as bad_src, pytest.raises(AppError) as exc_info:
            pipeline.run_source(bad_src, ["   "])
        assert exc_info.value.code_str == "CV_GROUND_003"
    finally:
        index.close()
