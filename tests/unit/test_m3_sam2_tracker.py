"""CPU-verifiable unit tests for Sam2VideoTrackerAdapter, eviction, and SemanticVideoIndex."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.adapters import BaseVideoMaskTracker, Sam2VideoTrackerAdapter
from ov_analytics.adapters.sam2_tracker import _evict_session_frames
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.masks.rle import encode_mask_rle
from ov_analytics.runtime.vram_governor import VramBudgetGovernor
from ov_analytics.schemas import BoxPromptSpec, TextPromptSpec, TrackMaskRecord, VramBudgetConfig


def test_sam2_protocol_and_vram_guard_without_loading_weights() -> None:
    tight_gov = VramBudgetGovernor(VramBudgetConfig(hard_ceiling_mb=500, mask_tier_mb=1600))
    adapter = Sam2VideoTrackerAdapter(governor=tight_gov, estimated_vram_mb=1600)

    assert isinstance(adapter, BaseVideoMaskTracker)
    assert not adapter.is_loaded

    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(AppError) as exc_vram:
        adapter.track_mask(
            frame,
            BoxPromptSpec(xyxy=(1.0, 1.0, 20.0, 20.0), label="box"),
            frame_idx=0,
            ts_ms=0,
            track_id=1,
        )
    assert exc_vram.value.code_str == "CV_VRAM_001"
    assert not adapter.is_loaded

    # TextPromptSpec without grounder must fail fast with CV_MASK_001 before acquiring mask lease.
    with pytest.raises(AppError) as exc_txt:
        adapter.track_mask(
            frame,
            TextPromptSpec(text="red suitcase"),
            frame_idx=0,
            ts_ms=0,
            track_id=2,
        )
    assert exc_txt.value.code_str == "CV_MASK_001"


def test_evict_session_frames_purges_processed_and_memory_dicts() -> None:
    class _FakeSession:
        def __init__(self) -> None:
            self.processed_frames = {0: "f0", 1: "f1", 2: "f2"}
            self.output_dict_per_obj = {
                0: {
                    "cond_frame_outputs": {0: "c0", 1: "c1"},
                    "non_cond_frame_outputs": {1: "nc1", 2: "nc2"},
                }
            }
            self.frames_tracked_per_obj = {0: {0: True, 1: True, 2: True}}
            self.point_inputs_per_obj = {0: {0: "p0", 1: "p1"}}
            self.mask_inputs_per_obj = {0: {1: "m1"}}

    sess = _FakeSession()
    _evict_session_frames(sess, (1,), pinned_seeds=frozenset({0}))

    assert 0 in sess.processed_frames
    assert 1 not in sess.processed_frames
    assert 0 in sess.output_dict_per_obj[0]["cond_frame_outputs"]
    assert 1 not in sess.output_dict_per_obj[0]["cond_frame_outputs"]
    assert 1 not in sess.output_dict_per_obj[0]["non_cond_frame_outputs"]
    assert 1 not in sess.frames_tracked_per_obj[0]
    assert 1 not in sess.point_inputs_per_obj[0]
    assert 1 not in sess.mask_inputs_per_obj[0]


def test_track_mask_record_allows_none_bbox_and_persists_mask_event(tmp_path: Path) -> None:
    empty_mask = np.zeros((16, 16), dtype=np.uint8)
    rec = TrackMaskRecord(
        track_id=7,
        frame_idx=12,
        ts_ms=400,
        class_label="suitcase",
        bbox_xyxy=None,
        mask_rle=encode_mask_rle(empty_mask),
        j_score=0.0,
        f_score=0.0,
    )
    assert rec.bbox_xyxy is None

    idx = SemanticVideoIndex(tmp_path / "masks.db", embedding_dim=768, gallery_backend="python")
    try:
        ev_id = idx.record_mask_event(event_id="ev-mask-01", cam_id="cam0", record=rec)
        assert ev_id == "ev-mask-01"
        assert idx.mask_event_count() == 1
        with pytest.raises(ValueError):
            idx.record_mask_event(event_id="   ", cam_id="cam0", record=rec)
    finally:
        idx.close()
