"""Late detections are moved by the object's own optical flow, not just by camera motion."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import cv2
import numpy as np
import pytest
from cv_edge_sdk.ingest.motion_gate import MotionGateConfig
from cv_edge_sdk.ingest.protocol import VideoFrame

from eval.davis_quality_common import FixedLagGrounder
from ov_analytics.eval_metrics.moment_retrieval import box_iou
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline import HotPathPipeline, hot_path
from ov_analytics.pipeline.object_motion import compensate_object_motion
from ov_analytics.schemas import OpenVocabDetection, PipelineConfig

W, H = 400, 300
SIZE = 90


def _texture(shape: tuple[int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (shape[0] // 10 + 1, shape[1] // 10 + 1, 3), dtype=np.uint8)
    big = cv2.resize(noise, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    return np.asarray(big)


def _scene(x: int, y: int, *, pan: int = 0) -> np.ndarray:
    frame = np.roll(_texture((H, W), seed=1), pan, axis=1)
    frame[y : y + SIZE, x : x + SIZE] = _texture((SIZE, SIZE), seed=2)
    return frame


def _det(x: float, y: float) -> OpenVocabDetection:
    return OpenVocabDetection(
        xyxy=(x, y, x + SIZE, y + SIZE), conf=0.9, label="box", prompt_index=0
    )


def _compensate(
    source: np.ndarray, current: np.ndarray, det: OpenVocabDetection, prior: Any
) -> tuple[float, float, float, float]:
    ((idx, box, conf, label),) = compensate_object_motion(
        source, current, [det], [(0, prior, det.conf, det.label)]
    )
    assert (idx, conf, label) == (0, 0.9, "box")
    return box


@pytest.mark.parametrize(("dx", "dy"), [(24, 0), (-18, 12), (6, -20)])
def test_box_follows_an_object_moving_over_a_static_background(dx: int, dy: int) -> None:
    det = _det(150, 100)
    box = _compensate(_scene(150, 100), _scene(150 + dx, 100 + dy), det, det.xyxy)
    expected = (150.0 + dx, 100.0 + dy, 150.0 + dx + SIZE, 100.0 + dy + SIZE)
    assert box_iou(box, expected) > 0.93
    assert box_iou(det.xyxy, expected) < 0.8


def test_camera_estimate_seeds_the_search_for_object_plus_camera_motion() -> None:
    det = _det(120, 100)
    prior = (150.0, 100.0, 150.0 + SIZE, 100.0 + SIZE)
    box = _compensate(_scene(120, 100), _scene(166, 100, pan=30), det, prior)
    assert box_iou(box, (166.0, 100.0, 166.0 + SIZE, 100.0 + SIZE)) > 0.93


def test_textureless_box_keeps_the_camera_estimate() -> None:
    flat = np.full((H, W, 3), 90, dtype=np.uint8)
    prior = (161.0, 103.0, 251.0, 193.0)
    assert _compensate(flat, flat.copy(), _det(150, 100), prior) == prior


def test_forward_backward_failure_keeps_the_camera_estimate() -> None:
    unrelated = _texture((H, W), seed=99)
    prior = (161.0, 103.0, 251.0, 193.0)
    assert _compensate(_scene(150, 100), unrelated, _det(150, 100), prior) == prior


def test_resolution_change_keeps_the_camera_estimate() -> None:
    prior = (161.0, 103.0, 251.0, 193.0)
    smaller = _scene(150, 100)[:200, :300]
    assert _compensate(_scene(150, 100), smaller, _det(150, 100), prior) == prior


def test_compensated_box_is_clipped_to_the_frame() -> None:
    det = _det(W - SIZE - 6, 100)
    current = _scene(150, 100)
    with mock.patch(
        "ov_analytics.pipeline.object_motion._median_flow", return_value=np.array([40.0, 0.0])
    ):
        box = _compensate(_scene(150, 100), current, det, det.xyxy)
    assert box == (W - SIZE + 34.0, 100.0, float(W), 190.0)


class _Grounder:
    """Returns the true box of the object in whatever frame it is shown."""

    estimated_vram_mb = 0

    def __init__(self, positions: dict[int, int]) -> None:
        self._positions = positions

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        return [_det(self._positions[int(frame_bgr[0, 0, 0])], 100)]


class _Encoder:
    estimated_vram_mb = 0
    dim = 4

    def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        return np.tile(np.eye(1, 4, dtype=np.float32), (len(crops_bgr), 1))

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        return np.tile(np.eye(1, 4, dtype=np.float32), (len(texts), 1))


@pytest.mark.parametrize("enabled", [False, True])
def test_hot_path_feeds_the_tracker_the_compensated_box(tmp_path: Path, enabled: bool) -> None:
    lag, step = 5, 6
    positions = {i: 42 + step * i for i in range(30)}
    now = 0
    fed: dict[int, list[float]] = {}
    config = PipelineConfig.for_open_vocab(
        cam_id="cam",
        keyframe_interval=4,
        adaptive_keyframe_stride=False,
        embedding_dim=4,
        enable_cmc=False,
        enable_reid_recovery=False,
        min_crop_blur_var=0.0,
        motion_gate=MotionGateConfig(enabled=False),
        async_grounding=True,
        async_object_motion=enabled,
    )
    index = SemanticVideoIndex(tmp_path / "idx.sqlite3", embedding_dim=4)
    original_update = hot_path.UnifiedTracker.update

    def spy(self: Any, detections: Any, frame_idx: int, *args: Any, **kwargs: Any) -> Any:
        fed[frame_idx] = [d.xyxy[0] for d in detections]
        return original_update(self, detections, frame_idx, *args, **kwargs)

    try:
        with (
            mock.patch.object(
                hot_path,
                "AsyncKeyframeGrounder",
                lambda inner, **_kw: FixedLagGrounder(inner, lag=lag, clock=lambda: now),
            ),
            mock.patch.object(hot_path.UnifiedTracker, "update", spy),
            HotPathPipeline(
                config,
                grounder=_Grounder(positions),
                encoder=_Encoder(),
                index=index,
                publish_jpeg=False,
            ) as pipeline,
        ):
            for now in range(10):
                frame = _scene(positions[now], 100)
                frame[0, 0] = now  # lets the grounder tell which frame it was given
                pipeline.process_frame(
                    VideoFrame(frame_idx=now, ts_ms=now * 40, frame_bgr=frame, cam_id="cam"),
                    ["box"],
                )
    finally:
        index.close()

    # Frame 0 is grounded synchronously. The first async request is made on frame 4 or 5 and
    # arrives `lag` frames later, when the object has moved `lag * step` = 30 px.
    async_frames = sorted(f for f in fed if f > 0)
    assert async_frames, "no async result reached the tracker"
    delivered_at = async_frames[0]
    source = delivered_at - lag
    assert positions[source] + (lag * step if enabled else 0) == pytest.approx(
        fed[delivered_at][0], abs=2.0
    )


def test_open_vocab_preset_compensates_object_motion_by_default() -> None:
    assert PipelineConfig.for_open_vocab(cam_id="cam").async_object_motion is True
    assert PipelineConfig(cam_id="cam").async_object_motion is False
