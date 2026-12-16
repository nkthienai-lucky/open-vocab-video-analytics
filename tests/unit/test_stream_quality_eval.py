"""CPU tests for the quality axis of the paced multi-stream benchmark."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest

from ov_analytics.eval_metrics.stream_quality import (
    FrameRecord,
    gt_boxes_from_davis_mask,
    summarize_stream,
)
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.schemas import OpenVocabDetection


def test_gt_boxes_from_davis_mask_returns_one_box_per_object_color() -> None:
    mask = np.zeros((100, 200, 3), dtype=np.uint8)
    mask[10:40, 20:60] = (0, 0, 128)
    mask[50:90, 120:180] = (0, 128, 0)
    assert sorted(gt_boxes_from_davis_mask(mask)) == [
        (20.0, 10.0, 60.0, 40.0),
        (120.0, 50.0, 180.0, 90.0),
    ]
    assert gt_boxes_from_davis_mask(np.zeros((8, 8, 3), dtype=np.uint8)) == []


def test_summarize_stream_reports_fresh_hz_age_and_recall() -> None:
    gt = (0.0, 0.0, 10.0, 10.0)
    off = (50.0, 50.0, 60.0, 60.0)
    records = [
        # No detections have been applied yet: counts against recall, excluded from age.
        FrameRecord(0, 0.01, None, ()),
        FrameRecord(1, 0.11, 0, (gt,)),
        FrameRecord(2, 0.21, None, (gt,)),
        # Frame 3 was dropped by the capture slot, so there is no record for it.
        FrameRecord(4, 0.41, None, (off,)),
        FrameRecord(5, 0.51, 3, (gt,)),
    ]
    out = summarize_stream(
        records, gt_for_frame=lambda _i: [gt], fps=10.0, frames_offered=6, iou_threshold=0.5
    )

    assert out["frames_offered"] == 6
    assert out["frames_processed"] == 5
    assert out["frames_dropped"] == 1
    assert out["fresh_detection_updates"] == 2
    assert out["duration_sec"] == pytest.approx(0.6)
    assert out["fresh_detection_hz"] == pytest.approx(2 / 0.6, abs=1e-3)
    # Age = completion time - scheduled capture time of the frame the detections came from.
    ages_ms = [110.0, 210.0, 410.0, 210.0]
    assert out["detection_age_ms_p50"] == pytest.approx(np.percentile(ages_ms, 50), abs=0.01)
    assert out["detection_age_ms_p95"] == pytest.approx(np.percentile(ages_ms, 95), abs=0.01)
    assert out["frames_before_first_detection"] == 1
    assert out["gt_objects"] == 5
    assert out["gt_objects_matched"] == 3
    assert out["box_recall"] == pytest.approx(0.6)
    # All 6 offered frames, dropped frame 3 scored against the output still on screen.
    assert (out["gt_objects_realtime"], out["gt_objects_matched_realtime"]) == (6, 4)


def test_summarize_stream_matches_one_prediction_to_at_most_one_gt_object() -> None:
    a = (0.0, 0.0, 10.0, 10.0)
    b = (1.0, 0.0, 11.0, 10.0)
    out = summarize_stream(
        [FrameRecord(0, 0.01, 0, (a,))],
        gt_for_frame=lambda _i: [a, b],
        fps=10.0,
        frames_offered=1,
        iou_threshold=0.5,
    )
    assert (out["gt_objects"], out["gt_objects_matched"]) == (2, 1)


def test_summarize_stream_without_any_detection_has_no_age() -> None:
    out = summarize_stream(
        [FrameRecord(0, 0.01, None, ())],
        gt_for_frame=lambda _i: [],
        fps=10.0,
        frames_offered=1,
        iou_threshold=0.5,
    )
    assert out["detection_age_ms_p95"] is None
    assert out["box_recall"] is None


class _SquareGrounder:
    estimated_vram_mb = 0

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        _ = score_threshold
        ys, xs = np.nonzero(frame_bgr[..., 2] > 200)
        box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
        return [OpenVocabDetection(xyxy=box, conf=0.9, label=prompts[0], prompt_index=0)]

    def ground_batch(
        self,
        frames_bgr: Sequence[np.ndarray],
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[list[OpenVocabDetection]]:
        return [self.ground(f, prompts, score_threshold=score_threshold) for f in frames_bgr]


class _ConstEncoder:
    dim = 8
    estimated_vram_mb = 0

    def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        return np.ones((len(crops), 8), dtype=np.float32)

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        return np.ones((len(texts), 8), dtype=np.float32)


@pytest.mark.parametrize("async_grounding", [False, True], ids=["sync", "async"])
def test_paced_pool_harness_runs_end_to_end_with_stub_models(
    tmp_path: Path, async_grounding: bool
) -> None:
    """Exercises the harness wiring on CPU; the stub numbers themselves mean nothing."""
    from eval import bench_wave9b_multistream as bench

    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[30:90, 40:110, 2] = 255
    mask = np.zeros_like(img)
    mask[30:90, 40:110] = (0, 0, 128)
    img_dir, ann_dir = tmp_path / "JPEGImages" / "480p", tmp_path / "Annotations" / "480p"
    for scene in ("a", "b"):
        (img_dir / scene).mkdir(parents=True)
        (ann_dir / scene).mkdir(parents=True)
        for i in range(3):
            cv2.imwrite(str(img_dir / scene / f"{i:05d}.jpg"), img)
            cv2.imwrite(str(ann_dir / scene / f"{i:05d}.png"), mask)

    clips = {s: bench._load_scene_clip(s, davis_root=tmp_path) for s in ("a", "b")}
    index = SemanticVideoIndex(tmp_path / "paced.sqlite3", embedding_dim=8)
    try:
        out = bench._run_paced_pool(
            clips=clips,
            fps=40.0,
            frames_per_stream=20,
            async_grounding=async_grounding,
            grounder=_SquareGrounder(),
            encoder=_ConstEncoder(),
            index=index,
            embedding_dim=8,
            tracker_backend="python",
        )
    finally:
        index.close()

    assert set(out["per_stream"]) == {"a", "b"}
    for stats in out["per_stream"].values():
        assert stats["frames_offered"] == 20
        assert stats["frames_processed"] + stats["frames_dropped"] == 20
        assert stats["fresh_detection_updates"] >= 1
    assert out["aggregate"]["frames_offered"] == 40
    assert out["aggregate"]["detection_age_ms_p95"] is not None
    assert 0.0 <= out["aggregate"]["box_recall"] <= 1.0
