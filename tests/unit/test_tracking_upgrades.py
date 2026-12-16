"""Unit and integration-style tests for P0-P2 tracking upgrades (NMS, CMC, Re-ID)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
from cv_edge_sdk.ingest.motion_gate import MotionGateConfig
from cv_edge_sdk.ingest.protocol import VideoFrame
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.tracking.types import TrackOutput

from ov_analytics.adapters.owlv2 import filter_and_nms_detections
from ov_analytics.adapters.protocols import SyntheticEmbeddingEncoder
from ov_analytics.index.semantic_store import ObservationBatchItem, SemanticVideoIndex
from ov_analytics.pipeline.hot_path import HotPathPipeline
from ov_analytics.pipeline.reid_recovery import AppearanceReIdLinker
from ov_analytics.schemas import OpenVocabDetection, PipelineConfig, open_vocab_tracker_preset


def _make_track(
    track_id: int,
    xyxy: tuple[float, float, float, float],
    *,
    class_id: int = 0,
    conf: float = 0.85,
) -> TrackOutput:
    return TrackOutput(
        track_id=track_id,
        xyxy=xyxy,
        conf=conf,
        class_id=class_id,
        age_frames=3,
        time_since_update=0,
        hits=3,
        foot_xy=(0.5 * (xyxy[0] + xyxy[2]), xyxy[3]),
        is_occluded=False,
    )


def test_filter_and_nms_detections_suppresses_duplicates_keeps_nested() -> None:
    dets = [
        # Two overlapping 'car' boxes -> only 0.90 survives.
        OpenVocabDetection(
            xyxy=(100.0, 100.0, 220.0, 200.0), conf=0.90, label="car", prompt_index=0
        ),
        OpenVocabDetection(
            xyxy=(104.0, 102.0, 218.0, 198.0), conf=0.72, label="car", prompt_index=0
        ),
        # Cross-class duplicate 'truck' on nearly the exact same region -> suppressed.
        OpenVocabDetection(
            xyxy=(102.0, 100.0, 222.0, 202.0), conf=0.65, label="truck", prompt_index=1
        ),
        # Large 'person' + nested 'helmet' (low IoU) -> both preserved.
        OpenVocabDetection(
            xyxy=(300.0, 80.0, 420.0, 340.0), conf=0.88, label="person", prompt_index=2
        ),
        OpenVocabDetection(
            xyxy=(335.0, 85.0, 385.0, 125.0), conf=0.80, label="helmet", prompt_index=3
        ),
        # Degenerate tiny box (< 64 px) -> rejected.
        OpenVocabDetection(xyxy=(10.0, 10.0, 15.0, 15.0), conf=0.99, label="car", prompt_index=0),
        # Full-frame box (> 92% of 640x480) -> rejected.
        OpenVocabDetection(xyxy=(0.0, 0.0, 635.0, 475.0), conf=0.95, label="car", prompt_index=0),
    ]

    kept = filter_and_nms_detections(dets, (640, 480), max_detections=5)
    labels = [(d.label, round(d.conf, 2)) for d in kept]
    assert labels == [("car", 0.90), ("person", 0.88), ("helmet", 0.80)]

    capped = filter_and_nms_detections(dets, (640, 480), max_detections=2)
    assert len(capped) == 2


class _ScriptedGrounder:
    def __init__(self, script: dict[int, list[OpenVocabDetection]]) -> None:
        self._script = script

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        _ = frame_bgr, prompts, score_threshold
        # Match against caller-specified frame step encoded in top-left pixel marker.
        key = int(frame_bgr[0, 0, 0])
        return list(self._script.get(key, []))


class _ScriptedEncoder:
    dim = 768

    def __init__(self, key_to_vec: dict[int, np.ndarray]) -> None:
        self._key_to_vec = key_to_vec

    def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(crops_bgr), self.dim), dtype=np.float32)
        for idx, crop in enumerate(crops_bgr):
            # Pick prototype using mean blue channel bucket written on crop.
            code = int(round(float(np.mean(crop[:, :, 0])) / 50.0))
            vec = self._key_to_vec.get(code)
            if vec is None:
                vec = np.ones(self.dim, dtype=np.float32)
            out[idx] = vec / np.linalg.norm(vec)
        return out

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        return np.ones((len(texts), self.dim), dtype=np.float32) / np.sqrt(self.dim)


def test_open_vocab_preset_suppresses_blip_and_handles_label_oscillation(tmp_path: Path) -> None:
    script = {
        # Frame 0: single-frame false blip below instant_confirm_conf (0.55) -> never confirmed.
        0: [
            OpenVocabDetection(
                xyxy=(20.0, 20.0, 80.0, 80.0), conf=0.35, label="cow", prompt_index=0
            )
        ],
        # Frames 2, 4, 6: oscillating label between 'cow' and 'cattle' on same box -> 1 track ID.
        2: [
            OpenVocabDetection(
                xyxy=(150.0, 120.0, 260.0, 240.0), conf=0.62, label="cow", prompt_index=0
            )
        ],
        4: [
            OpenVocabDetection(
                xyxy=(156.0, 122.0, 266.0, 242.0), conf=0.58, label="cattle", prompt_index=1
            )
        ],
        6: [
            OpenVocabDetection(
                xyxy=(160.0, 124.0, 270.0, 244.0), conf=0.64, label="cow", prompt_index=0
            )
        ],
    }
    cfg = PipelineConfig.for_open_vocab(
        "cam-osc",
        keyframe_interval=2,
        enable_cmc=False,
        enable_reid_recovery=False,
        adaptive_keyframe_stride=False,
        min_crop_blur_var=0.0,
        motion_gate=MotionGateConfig(enabled=False),
    )
    index = SemanticVideoIndex(tmp_path / "osc.db", embedding_dim=768, gallery_backend="python")
    pipeline = HotPathPipeline(
        cfg,
        grounder=_ScriptedGrounder(script),
        encoder=SyntheticEmbeddingEncoder(dim=768),
        index=index,
        tracker_backend="auto",
        publish_jpeg=False,
    )
    try:
        for idx in range(7):
            frame_bgr = np.full((320, 480, 3), 60, dtype=np.uint8)
            frame_bgr[0, 0, 0] = idx
            res = pipeline.process_frame(
                VideoFrame(frame_idx=idx, ts_ms=idx * 50, frame_bgr=frame_bgr, cam_id="cam-osc"),
                ["cow", "cattle"],
                score_threshold=0.22,
            )
            if idx == 0:
                assert res.tracks == ()
        assert index.track_count() == 1
    finally:
        index.close()


def test_hot_path_cmc_and_adaptive_stride_on_panning_scene(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    world_w, world_h = 800, 320
    view_w = 480
    canvas = np.full((world_h, world_w, 3), 40, dtype=np.uint8)
    # Paint static textured background features so Lucas-Kanade CMC tracks camera pan accurately.
    for _ in range(180):
        cx = int(rng.integers(15, world_w - 15))
        cy = int(rng.integers(15, world_h - 15))
        r = int(rng.integers(3, 8))
        color = tuple(int(v) for v in rng.integers(90, 245, size=3))
        cv2.circle(canvas, (cx, cy), r, color, -1)

    # Target sits fixed in world coordinates while camera pans right by +14 px/frame.
    world_box = (320.0, 90.0, 420.0, 210.0)
    script: dict[int, list[OpenVocabDetection]] = {}
    for fidx in range(12):
        pan_x = fidx * 14
        x1 = world_box[0] - pan_x
        x2 = world_box[2] - pan_x
        script[fidx] = [
            OpenVocabDetection(
                xyxy=(x1, world_box[1], x2, world_box[3]),
                conf=0.72,
                label="horse",
                prompt_index=0,
            )
        ]

    cfg = PipelineConfig.for_open_vocab(
        "cam-pan",
        keyframe_interval=5,
        adaptive_keyframe_stride=True,
        adaptive_min_stride=2,
        enable_cmc=True,
        min_crop_blur_var=0.0,
        enable_reid_recovery=False,
        motion_gate=MotionGateConfig(enabled=False),
    )
    index = SemanticVideoIndex(tmp_path / "pan.db", embedding_dim=768, gallery_backend="python")
    pipeline = HotPathPipeline(
        cfg,
        grounder=_ScriptedGrounder(script),
        encoder=SyntheticEmbeddingEncoder(dim=768),
        index=index,
        tracker_backend="auto",
        publish_jpeg=False,
    )
    try:
        grounded = 0
        for fidx in range(12):
            pan_x = fidx * 14
            crop_view = canvas[:, pan_x : pan_x + view_w].copy()
            # Draw foreground red block in world coords; encode step index at (0,0).
            bx1 = int(world_box[0] - pan_x)
            bx2 = int(world_box[2] - pan_x)
            crop_view[int(world_box[1]) : int(world_box[3]), bx1:bx2] = (30, 30, 220)
            crop_view[0, 0, 0] = fidx
            res = pipeline.process_frame(
                VideoFrame(frame_idx=fidx, ts_ms=fidx * 50, frame_bgr=crop_view, cam_id="cam-pan"),
                ["horse"],
                score_threshold=0.22,
            )
            if res.ran_grounder:
                grounded += 1

        # Adaptive stride drops from 5 down to <=2 under strong pan; CMC preserves 1 track ID.
        assert grounded >= 5
        assert index.track_count() == 1
    finally:
        index.close()


def test_appearance_reid_linker_recovery_guards_and_reset() -> None:
    linker = AppearanceReIdLinker(cos_threshold=0.78, max_gap_frames=20, max_center_dist_ratio=0.40)
    e1 = np.zeros(768, dtype=np.float32)
    e1[0] = 1.0
    e2 = np.zeros(768, dtype=np.float32)
    e2[1] = 1.0

    # Frame 0: track 1 and track 2 appear.
    out0 = linker.resolve_and_update(
        [_make_track(1, (50.0, 50.0, 130.0, 150.0)), _make_track(2, (350.0, 50.0, 430.0, 150.0))],
        np.stack([e1, e2]),
        frame_idx=0,
        frame_wh=(640, 480),
    )
    assert [t.track_id for t in out0] == [1, 2]

    # Frame 5: track 1 disappears.
    linker.resolve_and_update(
        [_make_track(2, (355.0, 50.0, 435.0, 150.0))],
        np.stack([e2]),
        frame_idx=5,
        frame_wh=(640, 480),
    )

    # Frame 10: two new candidates compete for lost track 1:
    # raw 3 has 0.99 cosine close to lost 1; raw 4 has dissimilar embedding e3.
    e_close = np.zeros(768, dtype=np.float32)
    e_close[0] = 0.99
    e_close[2] = 0.14
    e3 = np.zeros(768, dtype=np.float32)
    e3[3] = 1.0
    out10 = linker.resolve_and_update(
        [
            _make_track(2, (360.0, 50.0, 440.0, 150.0)),
            _make_track(3, (70.0, 55.0, 150.0, 155.0)),
            _make_track(4, (200.0, 200.0, 280.0, 300.0)),
        ],
        np.stack([e2, e_close, e3]),
        frame_idx=10,
        frame_wh=(640, 480),
    )
    assert [t.track_id for t in out10] == [2, 1, 4]

    # Excessive spatial jump rejects even an identical embedding.
    linker.resolve_and_update(
        [_make_track(2, (360.0, 50.0, 440.0, 150.0))],
        np.stack([e2]),
        frame_idx=15,
        frame_wh=(640, 480),
    )
    out20 = linker.resolve_and_update(
        [_make_track(2, (360.0, 50.0, 440.0, 150.0)), _make_track(5, (520.0, 360.0, 600.0, 460.0))],
        np.stack([e2, e1]),
        frame_idx=20,
        frame_wh=(640, 480),
    )
    assert [t.track_id for t in out20] == [2, 5]

    linker.reset()
    out_after_reset = linker.resolve_and_update(
        [_make_track(9, (70.0, 55.0, 150.0, 155.0))],
        np.stack([e1]),
        frame_idx=22,
        frame_wh=(640, 480),
    )
    assert [t.track_id for t in out_after_reset] == [9]


def test_hot_path_reid_recovers_canonical_id_and_resets_cleanly(tmp_path: Path) -> None:
    proto1 = np.zeros(768, dtype=np.float32)
    proto1[10] = 1.0

    script = {
        # Frame 0: car at left.
        0: [
            OpenVocabDetection(
                xyxy=(40.0, 100.0, 140.0, 200.0), conf=0.80, label="car", prompt_index=0
            )
        ],
        # Frame 1-2: missed occlusion (tracker buffer = 1 so track expires before frame 3).
        # Frame 3: re-appears shifted 140 px (zero IoU overlap, within 0.40 * diag).
        3: [
            OpenVocabDetection(
                xyxy=(180.0, 100.0, 280.0, 200.0), conf=0.82, label="car", prompt_index=0
            )
        ],
        # Frame 5 (post reset): different object at same spot -> must not link to pre-reset track.
        5: [
            OpenVocabDetection(
                xyxy=(180.0, 100.0, 280.0, 200.0), conf=0.82, label="car", prompt_index=0
            )
        ],
    }
    cfg = PipelineConfig.for_open_vocab(
        "cam-reid",
        keyframe_interval=1,
        adaptive_keyframe_stride=False,
        enable_cmc=False,
        enable_reid_recovery=True,
        reid_cos_threshold=0.80,
        min_crop_blur_var=0.0,
        tracker=PipelineConfig.for_open_vocab("x").tracker.model_copy(
            update={"lost_track_buffer_frames": 1, "min_lost_buffer_frames": 1}
        ),
        motion_gate=MotionGateConfig(enabled=False),
    )
    index = SemanticVideoIndex(tmp_path / "reid.db", embedding_dim=768, gallery_backend="python")
    pipeline = HotPathPipeline(
        cfg,
        grounder=_ScriptedGrounder(script),
        encoder=_ScriptedEncoder({1: proto1}),
        index=index,
        tracker_backend="auto",
        publish_jpeg=False,
    )
    try:
        frame0 = np.full((320, 480, 3), 50, dtype=np.uint8)
        frame0[0, 0, 0] = 0
        res0 = pipeline.process_frame(
            VideoFrame(frame_idx=0, ts_ms=0, frame_bgr=frame0, cam_id="cam-reid"), ["car"]
        )
        assert len(res0.tracks) == 1
        first_id = res0.tracks[0].track_id

        for empty_idx in (1, 2):
            f_miss = np.full((320, 480, 3), 50, dtype=np.uint8)
            f_miss[0, 0, 0] = empty_idx
            pipeline.process_frame(
                VideoFrame(
                    frame_idx=empty_idx, ts_ms=empty_idx * 50, frame_bgr=f_miss, cam_id="cam-reid"
                ),
                ["car"],
            )

        frame3 = np.full((320, 480, 3), 50, dtype=np.uint8)
        frame3[0, 0, 0] = 3
        res3 = pipeline.process_frame(
            VideoFrame(frame_idx=3, ts_ms=150, frame_bgr=frame3, cam_id="cam-reid"), ["car"]
        )
        assert len(res3.tracks) == 1
        assert res3.tracks[0].track_id == first_id
        assert index.track_count() == 1

        # Reset must wipe both tracker and Re-ID prototypes cleanly.
        pipeline.reset_tracking()
        frame5 = np.full((320, 480, 3), 50, dtype=np.uint8)
        frame5[0, 0, 0] = 5
        res5 = pipeline.process_frame(
            VideoFrame(frame_idx=5, ts_ms=250, frame_bgr=frame5, cam_id="cam-reid"), ["car"]
        )
        assert len(res5.tracks) == 1
        assert res5.tracks[0].track_id != first_id
        assert index.track_count() == 2
    finally:
        index.close()


def test_hot_path_coasting_track_not_stolen_and_retains_alias(tmp_path: Path) -> None:
    proto1 = np.zeros(768, dtype=np.float32)
    proto1[15] = 1.0

    script = {
        # Frame 0: Car A spawns at (40, 100, 140, 200) -> confirmed raw_id=1.
        0: [
            OpenVocabDetection(
                xyxy=(40.0, 100.0, 140.0, 200.0), conf=0.82, label="car", prompt_index=0
            )
        ],
        # Frame 1: Car A occluded & coasting; Car B spawns beyond BIoU gate (230..330)
        # within Re-ID spatial radius -> must get ID 2 (not steal coasting ID 1).
        1: [
            OpenVocabDetection(
                xyxy=(230.0, 100.0, 330.0, 200.0), conf=0.82, label="car", prompt_index=0
            )
        ],
        # Frame 4 (gap=4 > reid_max_gap_frames=2, within buffer=6): Car A rematches -> keeps ID 1.
        4: [
            OpenVocabDetection(
                xyxy=(42.0, 100.0, 142.0, 200.0), conf=0.85, label="car", prompt_index=0
            ),
            OpenVocabDetection(
                xyxy=(232.0, 100.0, 332.0, 200.0), conf=0.85, label="car", prompt_index=0
            ),
        ],
    }
    cfg = PipelineConfig.for_open_vocab(
        "cam-coast",
        keyframe_interval=1,
        adaptive_keyframe_stride=False,
        enable_cmc=False,
        enable_reid_recovery=True,
        reid_cos_threshold=0.75,
        reid_max_gap_frames=2,
        min_crop_blur_var=0.0,
        tracker=PipelineConfig.for_open_vocab("x").tracker.model_copy(
            update={"lost_track_buffer_frames": 6, "min_lost_buffer_frames": 6}
        ),
        motion_gate=MotionGateConfig(enabled=False),
    )
    index = SemanticVideoIndex(tmp_path / "coast.db", embedding_dim=768, gallery_backend="python")
    pipeline = HotPathPipeline(
        cfg,
        grounder=_ScriptedGrounder(script),
        encoder=_ScriptedEncoder({1: proto1}),
        index=index,
        tracker_backend="auto",
        publish_jpeg=False,
    )
    try:
        for idx in range(5):
            f = np.full((320, 480, 3), 50, dtype=np.uint8)
            f[0, 0, 0] = idx
            res = pipeline.process_frame(
                VideoFrame(frame_idx=idx, ts_ms=idx * 50, frame_bgr=f, cam_id="cam-coast"), ["car"]
            )
            if idx == 1:
                assert [t.track_id for t in res.tracks] == [2]
            elif idx == 4:
                ids = sorted(t.track_id for t in res.tracks)
                assert ids == [1, 2]
        assert index.track_count() == 2
    finally:
        index.close()


def test_reid_linker_preserves_recovered_alias_across_long_coasting() -> None:
    linker = AppearanceReIdLinker(cos_threshold=0.80, max_gap_frames=2)
    e1 = np.zeros(768, dtype=np.float32)
    e1[3] = 1.0

    # Frame 0: raw track 1 -> canonical 1.
    out0 = linker.resolve_and_update(
        [_make_track(1, (50.0, 50.0, 150.0, 150.0))],
        np.stack([e1]),
        frame_idx=0,
        frame_wh=(640, 480),
    )
    assert [t.track_id for t in out0] == [1]

    # Frame 2: track 1 expired & dropped, raw track 2 spawns -> recovers canonical 1.
    out2 = linker.resolve_and_update(
        [_make_track(2, (70.0, 50.0, 170.0, 150.0))],
        np.stack([e1]),
        frame_idx=2,
        frame_wh=(640, 480),
    )
    assert [t.track_id for t in out2] == [1]

    # Frame 8 (gap=6 > max_gap_frames=2): raw track 2 is coasting (in live_raw_ids).
    # Neither its alias (2 -> 1) nor lost entry for canonical 1 may be evicted.
    linker.resolve_and_update(
        [],
        np.empty((0, 768), dtype=np.float32),
        frame_idx=8,
        frame_wh=(640, 480),
        live_raw_ids=[2],
    )
    out9 = linker.resolve_and_update(
        [_make_track(2, (75.0, 50.0, 175.0, 150.0))],
        np.stack([e1]),
        frame_idx=9,
        frame_wh=(640, 480),
    )
    assert [t.track_id for t in out9] == [1]


def test_tracking_validators_reject_bool_and_non_finite() -> None:
    with pytest.raises(ValueError, match="max_detections"):
        filter_and_nms_detections([], (640, 480), max_detections=True)
    with pytest.raises(ValueError, match="iou_nms"):
        filter_and_nms_detections([], (640, 480), iou_nms=float("nan"))
    with pytest.raises(ValueError, match="max_box_area_ratio"):
        filter_and_nms_detections([], (640, 480), max_box_area_ratio=True)
    with pytest.raises(ValueError, match="max_gap_frames"):
        AppearanceReIdLinker(max_gap_frames=True)
    with pytest.raises(ValueError, match="max_center_dist_ratio"):
        AppearanceReIdLinker(max_center_dist_ratio=float("inf"))
    with pytest.raises(ValueError, match="ambiguity_margin"):
        AppearanceReIdLinker(ambiguity_margin=True)


def test_filter_and_nms_nested_same_class_and_cross_class_scale_guard() -> None:
    dets = [
        # Full bus + nested half-bus duplicate (IoU=0.44, IoMin=1.0, area ratio=0.44).
        OpenVocabDetection(
            xyxy=(100.0, 100.0, 300.0, 260.0), conf=0.88, label="bus", prompt_index=0
        ),
        OpenVocabDetection(
            xyxy=(110.0, 110.0, 230.0, 225.0), conf=0.60, label="bus", prompt_index=0
        ),
        # Co-located rider inside motorbike (IoMin=1.0>=0.75, area_ratio=2.11>1.8 -> kept),
        # plus equal-scale synonym 'car' (IoMin=0.96>=0.75, area_ratio=1.04<=1.8 -> dropped).
        OpenVocabDetection(
            xyxy=(400.0, 120.0, 580.0, 360.0), conf=0.85, label="motorbike", prompt_index=1
        ),
        OpenVocabDetection(
            xyxy=(430.0, 125.0, 535.0, 320.0), conf=0.80, label="person", prompt_index=2
        ),
        OpenVocabDetection(
            xyxy=(402.0, 122.0, 578.0, 352.0), conf=0.78, label="car", prompt_index=3
        ),
    ]
    kept = filter_and_nms_detections(dets, (640, 480))
    assert [(d.label, round(d.conf, 2)) for d in kept] == [
        ("bus", 0.88),
        ("motorbike", 0.85),
        ("person", 0.80),
    ]


def test_open_vocab_preset_and_batch_upsert_rollback(tmp_path: Path) -> None:
    preset = open_vocab_tracker_preset()
    assert preset.stage_order_mode == "p2_per_class_deferred"
    assert preset.enable_oru is False

    index = SemanticVideoIndex(tmp_path / "batch.db", embedding_dim=4, gallery_backend="python")
    try:
        good_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        zero_emb = np.zeros(4, dtype=np.float32)
        with pytest.raises(AppError, match="non-zero"):
            index.upsert_observations_batch(
                [
                    ObservationBatchItem(
                        track_id=1,
                        cam_id="cam0",
                        class_label="car",
                        frame_idx=0,
                        ts_ms=0,
                        bbox_xyxy=(10.0, 10.0, 50.0, 50.0),
                        conf=0.9,
                        embedding=good_emb,
                    ),
                    ObservationBatchItem(
                        track_id=2,
                        cam_id="cam0",
                        class_label="car",
                        frame_idx=0,
                        ts_ms=0,
                        bbox_xyxy=(60.0, 10.0, 100.0, 50.0),
                        conf=0.9,
                        embedding=zero_emb,
                    ),
                ]
            )
        assert index.track_count() == 0
        assert len(index) == 0

        # Mid-transaction DB error after SQL write rolls back SQLite and keeps gallery empty.
        orig_execute = index._db.execute
        calls = {"n": 0}

        def _fail_on_fourth(sql: str, params: tuple[object, ...] = ()) -> object:
            calls["n"] += 1
            if calls["n"] == 4:
                raise RuntimeError("simulated mid-batch disk error")
            return orig_execute(sql, params)

        index._db.execute = _fail_on_fourth  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="simulated"):
                index.upsert_observations_batch(
                    [
                        ObservationBatchItem(
                            track_id=1,
                            cam_id="cam0",
                            class_label="car",
                            frame_idx=0,
                            ts_ms=0,
                            bbox_xyxy=(10.0, 10.0, 50.0, 50.0),
                            conf=0.9,
                            embedding=good_emb,
                        ),
                        ObservationBatchItem(
                            track_id=2,
                            cam_id="cam0",
                            class_label="car",
                            frame_idx=0,
                            ts_ms=0,
                            bbox_xyxy=(60.0, 10.0, 100.0, 50.0),
                            conf=0.9,
                            embedding=good_emb,
                        ),
                    ]
                )
        finally:
            index._db.execute = orig_execute  # type: ignore[method-assign]
        assert index.track_count() == 0
        assert len(index) == 0

        uids = index.upsert_observations_batch(
            [
                ObservationBatchItem(
                    track_id=1,
                    cam_id="cam0",
                    class_label="car",
                    frame_idx=0,
                    ts_ms=0,
                    bbox_xyxy=(10.0, 10.0, 50.0, 50.0),
                    conf=0.9,
                    embedding=good_emb,
                ),
                ObservationBatchItem(
                    track_id=2,
                    cam_id="cam0",
                    class_label="bus",
                    frame_idx=0,
                    ts_ms=0,
                    bbox_xyxy=(60.0, 10.0, 100.0, 50.0),
                    conf=0.85,
                    embedding=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
                ),
            ]
        )
        assert len(uids) == 2
        assert index.track_count() == 2
        assert len(index) == 2
    finally:
        index.close()


def test_hot_path_reindex_cooldown_skips_redundant_encode(tmp_path: Path) -> None:
    proto = np.zeros(768, dtype=np.float32)
    proto[4] = 1.0

    class _CountingEncoder(_ScriptedEncoder):
        def __init__(self, key_to_vec: dict[int, np.ndarray]) -> None:
            super().__init__(key_to_vec)
            self.encode_calls = 0

        def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
            self.encode_calls += 1
            return super().encode_crops(crops_bgr)

    script = {
        idx: [
            OpenVocabDetection(
                xyxy=(100.0, 100.0, 200.0, 200.0), conf=0.82, label="car", prompt_index=0
            )
        ]
        for idx in range(7)
    }
    cfg = PipelineConfig.for_open_vocab(
        "cam-cd",
        keyframe_interval=1,
        reindex_cooldown_frames=5,
        enable_cmc=False,
        adaptive_keyframe_stride=False,
        min_crop_blur_var=0.0,
        motion_gate=MotionGateConfig(enabled=False),
    )
    enc = _CountingEncoder({1: proto})
    index = SemanticVideoIndex(tmp_path / "cd.db", embedding_dim=768, gallery_backend="python")
    pipeline = HotPathPipeline(
        cfg,
        grounder=_ScriptedGrounder(script),
        encoder=enc,
        index=index,
        tracker_backend="auto",
        publish_jpeg=False,
    )
    try:
        for idx in range(7):
            f = np.full((320, 480, 3), 50, dtype=np.uint8)
            f[0, 0, 0] = idx
            res = pipeline.process_frame(
                VideoFrame(frame_idx=idx, ts_ms=idx * 50, frame_bgr=f, cam_id="cam-cd"), ["car"]
            )
            assert [t.track_id for t in res.tracks] == [1]

        # Encoded on frame 0 and 5 only; frames 1-4 and 6 skipped without losing Re-ID state.
        assert enc.encode_calls == 2
        assert index.track_count() == 1
        assert pipeline._reid is not None
        assert 1 in pipeline._reid._active
        assert 1 not in pipeline._reid._lost
    finally:
        index.close()


def test_reid_hungarian_class_gate_ambiguity_and_warp() -> None:
    linker = AppearanceReIdLinker(
        cos_threshold=0.78,
        max_gap_frames=10,
        max_center_dist_ratio=0.40,
        ambiguity_margin=0.05,
    )
    e1 = np.zeros(768, dtype=np.float32)
    e1[0] = 1.0
    e_near = np.zeros(768, dtype=np.float32)
    e_near[0] = 0.80
    e_near[1] = 0.60

    # Frame 0: track 1 (class 0) at (50, 50, 130, 150).
    linker.resolve_and_update(
        [_make_track(1, (50.0, 50.0, 130.0, 150.0), class_id=0)],
        np.stack([e1]),
        frame_idx=0,
        frame_wh=(640, 480),
    )
    linker.resolve_and_update(
        [], np.empty((0, 768), dtype=np.float32), frame_idx=1, frame_wh=(640, 480)
    )

    # Class mismatch (class_id=1) requires cos >= 0.86; 0.80 is rejected.
    out_diff_cls = linker.resolve_and_update(
        [_make_track(2, (55.0, 50.0, 135.0, 150.0), class_id=1)],
        np.stack([e_near]),
        frame_idx=2,
        frame_wh=(640, 480),
    )
    assert [t.track_id for t in out_diff_cls] == [2]

    # Warp lost boxes by +80px right and verify ambiguity rejection when two lost tracks tie.
    linker.reset()
    e_a = np.zeros(768, dtype=np.float32)
    e_a[5] = 1.0
    e_b = np.zeros(768, dtype=np.float32)
    e_b[5] = 0.99
    e_b[6] = float(np.sqrt(1.0 - 0.99**2))
    linker.resolve_and_update(
        [
            _make_track(10, (40.0, 50.0, 120.0, 150.0)),
            _make_track(11, (60.0, 50.0, 140.0, 150.0)),
        ],
        np.stack([e_a, e_b]),
        frame_idx=0,
        frame_wh=(640, 480),
    )
    linker.resolve_and_update(
        [], np.empty((0, 768), dtype=np.float32), frame_idx=1, frame_wh=(640, 480)
    )
    warp = np.array([[1.0, 0.0, 80.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    linker.warp_lost_boxes(warp)
    assert linker._lost[10].last_xyxy[0] == pytest.approx(120.0)

    # Ambiguity margin rejects match because e_a vs e_b only differ by ~0.01 < 0.05.
    out_amb = linker.resolve_and_update(
        [_make_track(12, (125.0, 50.0, 205.0, 150.0))],
        np.stack([e_a]),
        frame_idx=2,
        frame_wh=(640, 480),
    )
    assert [t.track_id for t in out_amb] == [12]


def test_adaptive_stride_ignores_pending_tracks_on_static_scene(tmp_path: Path) -> None:
    script = {
        idx: [
            OpenVocabDetection(
                xyxy=(80.0, 80.0, 180.0, 180.0), conf=0.35, label="car", prompt_index=0
            )
        ]
        for idx in range(7)
    }
    cfg = PipelineConfig.for_open_vocab(
        "cam-static",
        keyframe_interval=5,
        adaptive_keyframe_stride=True,
        adaptive_min_stride=2,
        enable_cmc=False,
        enable_reid_recovery=False,
        motion_gate=MotionGateConfig(enabled=False),
    )
    index = SemanticVideoIndex(tmp_path / "stat.db", embedding_dim=768, gallery_backend="python")
    pipeline = HotPathPipeline(
        cfg,
        grounder=_ScriptedGrounder(script),
        encoder=SyntheticEmbeddingEncoder(dim=768),
        index=index,
        tracker_backend="auto",
        publish_jpeg=False,
    )
    try:
        grounded_frames = []
        for idx in range(7):
            f = np.full((320, 480, 3), 50, dtype=np.uint8)
            f[0, 0, 0] = idx
            res = pipeline.process_frame(
                VideoFrame(frame_idx=idx, ts_ms=idx * 50, frame_bgr=f, cam_id="cam-static"),
                ["car"],
            )
            if res.ran_grounder:
                grounded_frames.append(idx)
        assert grounded_frames == [0, 5]
    finally:
        index.close()


def test_wave1_remaining_contracts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from ov_analytics.adapters.owlv2 import Owlv2Adapter
    from ov_analytics.runtime.siglip2_edge import Siglip2EdgeVisionEncoder

    # 1. Column ambiguity guard: 2 nearly identical unknowns competing for 1 lost track.
    linker = AppearanceReIdLinker(
        cos_threshold=0.78,
        max_gap_frames=10,
        ambiguity_margin=0.05,
    )
    e1 = np.zeros(768, dtype=np.float32)
    e1[0] = 1.0
    e_twin = np.zeros(768, dtype=np.float32)
    e_twin[0] = 0.99
    e_twin[1] = float(np.sqrt(1.0 - 0.99**2))
    linker.resolve_and_update(
        [_make_track(1, (80.0, 80.0, 160.0, 160.0))],
        np.stack([e1]),
        frame_idx=0,
        frame_wh=(640, 480),
    )
    linker.resolve_and_update(
        [], np.empty((0, 768), dtype=np.float32), frame_idx=1, frame_wh=(640, 480)
    )
    out_col_amb = linker.resolve_and_update(
        [
            _make_track(2, (82.0, 80.0, 162.0, 160.0)),
            _make_track(3, (85.0, 80.0, 165.0, 160.0)),
        ],
        np.stack([e1, e_twin]),
        frame_idx=2,
        frame_wh=(640, 480),
    )
    assert [t.track_id for t in out_col_amb] == [2, 3]

    # 2. Siglip2EdgeVisionEncoder delegates calibration to text_encoder.
    text_stub = SimpleNamespace(logit_scale=112.5, logit_bias=-13.2)
    edge_enc = Siglip2EdgeVisionEncoder(
        tmp_path / "dummy.engine",
        backend="trt_fp16",
        text_encoder=text_stub,  # type: ignore[arg-type]
    )
    assert edge_enc.logit_scale == pytest.approx(112.5)
    assert edge_enc.logit_bias == pytest.approx(-13.2)

    # 3. HotPathPipeline clamps ground_threshold <= conf_low and skips CMC on static_skip.
    seen_thresholds: list[float] = []

    class _ThresholdSpyGrounder:
        def ground(
            self,
            frame_bgr: np.ndarray,
            prompts: Sequence[str],
            *,
            score_threshold: float = 0.25,
        ) -> list[OpenVocabDetection]:
            _ = frame_bgr, prompts
            seen_thresholds.append(float(score_threshold))
            return []

    cfg = PipelineConfig.for_open_vocab(
        "cam-spy",
        keyframe_interval=2,
        # With recovery on, the grounder is asked for the lower recovery score floor instead.
        objectness_recovery={"enabled": False},
        motion_gate=MotionGateConfig(enabled=True, hold_frames=0, max_skip_frames=20),
    )
    index = SemanticVideoIndex(tmp_path / "spy.db", embedding_dim=768, gallery_backend="python")
    pipeline = HotPathPipeline(
        cfg,
        grounder=_ThresholdSpyGrounder(),
        encoder=SyntheticEmbeddingEncoder(dim=768),
        index=index,
        tracker_backend="auto",
        publish_jpeg=False,
    )
    cmc_calls = {"n": 0}
    assert pipeline._cmc is not None
    orig_est = pipeline._cmc.estimate

    def _spy_est(*args: object, **kwargs: object) -> np.ndarray:
        cmc_calls["n"] += 1
        return orig_est(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pipeline._cmc, "estimate", _spy_est)
    try:
        static_frame = np.full((240, 320, 3), 80, dtype=np.uint8)
        for idx in range(4):
            res = pipeline.process_frame(
                VideoFrame(frame_idx=idx, ts_ms=idx * 50, frame_bgr=static_frame, cam_id="cam-spy"),
                ["car"],
                score_threshold=0.35,
            )
            if idx == 0:
                assert seen_thresholds[-1] == pytest.approx(0.18)
            else:
                assert res.gate_reason == "static_skip"
        assert cmc_calls["n"] == 1
    finally:
        index.close()

    # 4. Owlv2Adapter._get_cached_text_features reuses cached prompt embeddings.
    adapter = Owlv2Adapter(device="cpu")
    txt_calls = {"n": 0}

    class _DummyTensor:
        def __init__(self, shape: tuple[int, ...], vals: np.ndarray | None = None) -> None:
            self.shape = shape
            self._vals = vals if vals is not None else np.ones(shape, dtype=np.float32)

        def to(self, *_args: object, **_kwargs: object) -> _DummyTensor:
            return self

        def reshape(self, *shape: int) -> _DummyTensor:
            return _DummyTensor(shape, self._vals.reshape(shape))

        def __getitem__(self, idx: object) -> np.ndarray:
            return self._vals[idx]

    class _StubOwlv2Inner:
        def get_text_features(self, **_kwargs: object) -> _DummyTensor:
            txt_calls["n"] += 1
            return _DummyTensor((2, 4))

    adapter._model = SimpleNamespace(owlv2=_StubOwlv2Inner())
    adapter._processor = lambda **_kwargs: {
        "input_ids": _DummyTensor((2, 3), np.ones((2, 3), dtype=np.int64))
    }
    q1, _ = adapter._get_cached_text_features(["car", "bus"])
    q2, _ = adapter._get_cached_text_features(["car", "bus"])
    assert txt_calls["n"] == 1
    assert q1 is q2
