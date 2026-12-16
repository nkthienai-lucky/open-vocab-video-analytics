"""Low-score detections re-enter the tracker when OWLv2's objectness head vouches for them."""

from __future__ import annotations

import json
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from cv_edge_sdk.ingest.motion_gate import MotionGateConfig
from cv_edge_sdk.ingest.protocol import VideoFrame
from pydantic import ValidationError

from eval import davis_quality_common as common
from eval.davis_quality_common import FixedLagGrounder
from ov_analytics.adapters.owlv2 import Owlv2Adapter
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline import HotPathPipeline, hot_path
from ov_analytics.pipeline.objectness_recovery import admit_detections
from ov_analytics.schemas import (
    ObjectnessRecoveryConfig,
    OpenVocabDetection,
    PipelineConfig,
    open_vocab_tracker_preset,
)

SELECTED_PATH = common.SPLIT_PATH.with_name("selected_recall.json")
BOX = (100.0, 100.0, 220.0, 240.0)
OTHER = (300.0, 60.0, 400.0, 200.0)
ON = ObjectnessRecoveryConfig(enabled=True)
TRACKER = open_vocab_tracker_preset()


def _det(
    conf: float,
    objectness: float | None,
    xyxy: tuple[float, float, float, float] = BOX,
) -> OpenVocabDetection:
    return OpenVocabDetection(
        xyxy=xyxy, conf=conf, label="a dog", prompt_index=0, objectness=objectness
    )


def _admit(*dets: OpenVocabDetection) -> list[tuple[tuple[float, ...], float]]:
    return [(d.xyxy, d.conf) for d in admit_detections(dets, ON, TRACKER)]


def test_objectness_is_optional_and_bounded() -> None:
    assert OpenVocabDetection(xyxy=BOX, conf=0.5, label="x", prompt_index=0).objectness is None
    with pytest.raises(ValidationError):
        _det(0.5, 1.5)


def test_recovery_is_off_unless_asked_for() -> None:
    assert ObjectnessRecoveryConfig().enabled is False
    assert PipelineConfig(cam_id="cam").objectness_recovery.enabled is False


def test_disabled_recovery_changes_nothing() -> None:
    dets = [_det(0.12, 0.9), _det(0.25, 0.9, OTHER)]
    assert admit_detections(dets, ObjectnessRecoveryConfig(), TRACKER) == dets


def test_low_score_box_with_the_highest_objectness_may_start_a_track() -> None:
    ((_, conf),) = _admit(_det(0.12, 0.60))
    assert TRACKER.activation_thres <= conf
    assert TRACKER.high_conf <= conf
    # Below fast_confirm_conf: a recovered box still has to persist across keyframes.
    assert TRACKER.fast_confirm_conf is not None and conf < TRACKER.fast_confirm_conf


def test_low_score_box_that_is_not_the_most_object_like_may_only_sustain_a_track() -> None:
    out = dict(_admit(_det(0.50, 0.90, OTHER), _det(0.12, 0.60)))
    assert out[OTHER] == 0.50
    assert TRACKER.conf_low <= out[BOX] < TRACKER.high_conf


def test_relative_objectness_is_measured_against_admissible_boxes_only() -> None:
    # The 0.06 box is under the score floor, so its objectness must not outrank the other one.
    ((box, conf),) = _admit(_det(0.06, 0.99, OTHER), _det(0.12, 0.60))
    assert box == BOX and conf >= TRACKER.activation_thres


def test_low_score_box_with_low_objectness_is_dropped() -> None:
    assert _admit(_det(0.12, 0.10)) == []


def test_box_under_the_score_floor_is_dropped_whatever_its_objectness() -> None:
    assert _admit(_det(0.09, 0.99)) == []


@pytest.mark.parametrize("conf", [0.28, 0.33, 0.45, 0.90])
def test_high_score_boxes_are_never_weakened(conf: float) -> None:
    ((_, out),) = [r for r in _admit(_det(0.95, 0.99, OTHER), _det(conf, 0.01)) if r[0] == BOX]
    assert out == conf


def test_salient_box_already_above_the_spawn_score_keeps_its_score() -> None:
    assert _admit(_det(0.41, 0.80)) == [(BOX, 0.41)]


def test_box_between_conf_low_and_high_conf_keeps_sustaining_without_objectness() -> None:
    ((_, conf),) = [r for r in _admit(_det(0.95, 0.99, OTHER), _det(0.20, 0.01)) if r[0] == BOX]
    assert conf == 0.20


def test_grounder_without_objectness_behaves_like_recovery_off() -> None:
    assert _admit(_det(0.12, None), _det(0.20, None, OTHER)) == [(OTHER, 0.20)]


class _FakeTensor:
    def __init__(self, arr: Any) -> None:
        self.arr = np.asarray(arr, dtype=np.float64)

    def __getitem__(self, key: Any) -> _FakeTensor:
        return _FakeTensor(self.arr[key.arr.astype(bool) if isinstance(key, _FakeTensor) else key])

    def __gt__(self, other: float) -> _FakeTensor:
        return _FakeTensor(self.arr > other)

    def __len__(self) -> int:
        return len(self.arr)

    def float(self) -> _FakeTensor:
        return self

    def reshape(self, *shape: int) -> _FakeTensor:
        return _FakeTensor(self.arr.reshape(*shape))

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.arr


def _fake_torch() -> Any:
    return types.SimpleNamespace(
        sigmoid=lambda t: _FakeTensor(1.0 / (1.0 + np.exp(-t.arr))),
        max=lambda t, dim: types.SimpleNamespace(values=_FakeTensor(t.arr.max(axis=dim))),
    )


def _logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


def test_adapter_aligns_objectness_with_the_boxes_that_pass_the_score_threshold() -> None:
    adapter = Owlv2Adapter(device="cpu")
    adapter._model = types.SimpleNamespace(
        objectness_predictor=lambda _feats: _FakeTensor(
            [[_logit(0.9), _logit(0.2), _logit(0.7)], [_logit(0.3), _logit(0.4), _logit(0.5)]]
        )
    )
    logits = _FakeTensor(
        [
            [[_logit(0.4), _logit(0.1)], [_logit(0.01), _logit(0.02)], [_logit(0.1), _logit(0.3)]],
            [
                [_logit(0.01), _logit(0.01)],
                [_logit(0.6), _logit(0.1)],
                [_logit(0.01), _logit(0.01)],
            ],
        ]
    )
    results = [{"scores": _FakeTensor([0.4, 0.3])}, {"scores": _FakeTensor([0.6])}]
    out = adapter._with_objectness(
        results, image_feats=object(), logits=logits, score_threshold=0.1, torch_mod=_fake_torch()
    )
    np.testing.assert_allclose(out[0]["objectness"].numpy(), [0.9, 0.7])
    np.testing.assert_allclose(out[1]["objectness"].numpy(), [0.4])


def test_adapter_leaves_results_alone_when_the_model_has_no_objectness_head() -> None:
    adapter = Owlv2Adapter(device="cpu")
    adapter._model = types.SimpleNamespace()
    results = [{"scores": _FakeTensor([0.4])}]
    out = adapter._with_objectness(
        results, image_feats=object(), logits=None, score_threshold=0.1, torch_mod=_fake_torch()
    )
    assert out == results


def test_adapter_does_not_guess_when_objectness_cannot_be_aligned() -> None:
    adapter = Owlv2Adapter(device="cpu")
    adapter._model = types.SimpleNamespace(
        objectness_predictor=lambda _feats: _FakeTensor([[0.0, 0.0]])
    )
    results = [{"scores": _FakeTensor([0.6])}]
    out = adapter._with_objectness(
        results,
        image_feats=object(),
        logits=_FakeTensor([[[2.0], [2.0]]]),
        score_threshold=0.1,
        torch_mod=_fake_torch(),
    )
    assert "objectness" not in out[0]


def test_adapter_writes_objectness_onto_the_detection_of_the_same_box() -> None:
    adapter = Owlv2Adapter(device="cpu")
    out: list[OpenVocabDetection] = []
    adapter._append_post_result_detections(
        {
            "boxes": _FakeTensor([BOX, OTHER]),
            "scores": _FakeTensor([0.4, 0.2]),
            "labels": [0, 0],
            "objectness": _FakeTensor([0.75, 0.25]),
        },
        chunk=["a dog"],
        chunk_start=0,
        score_threshold=0.1,
        frame_wh=(640, 480),
        out_detections=out,
    )
    assert [(d.xyxy, d.objectness) for d in out] == [(BOX, 0.75), (OTHER, 0.25)]


class _Grounder:
    """One static box whose score never reaches the default spawn threshold."""

    estimated_vram_mb = 0

    def __init__(self, conf: float, objectness: float) -> None:
        self._det = _det(conf, objectness)
        self.thresholds: list[float] = []

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        self.thresholds.append(score_threshold)
        return [self._det] if self._det.conf >= score_threshold else []


class _Encoder:
    estimated_vram_mb = 0
    dim = 4

    def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        return np.tile(np.eye(1, 4, dtype=np.float32), (len(crops_bgr), 1))

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        return np.tile(np.eye(1, 4, dtype=np.float32), (len(texts), 1))


def _run(
    tmp_path: Path,
    grounder: _Grounder,
    *,
    enabled: bool,
    lag: int,
    frames: int = 30,
) -> list[int]:
    """Frames on which a track is emitted."""
    config = PipelineConfig.for_open_vocab(
        cam_id="cam",
        keyframe_interval=2,
        adaptive_keyframe_stride=False,
        embedding_dim=4,
        enable_cmc=False,
        enable_reid_recovery=False,
        min_crop_blur_var=0.0,
        motion_gate=MotionGateConfig(enabled=False),
        async_grounding=lag > 0,
        async_object_motion=False,
        objectness_recovery={"enabled": enabled},
    )
    index = SemanticVideoIndex(tmp_path / "idx.sqlite3", embedding_dim=4)
    frame = np.zeros((360, 480, 3), dtype=np.uint8)
    now = 0
    emitted: list[int] = []
    try:
        with (
            mock.patch.object(
                hot_path,
                "AsyncKeyframeGrounder",
                lambda inner, **_kw: FixedLagGrounder(inner, lag=max(lag, 1), clock=lambda: now),
            ),
            HotPathPipeline(
                config, grounder=grounder, encoder=_Encoder(), index=index, publish_jpeg=False
            ) as pipeline,
        ):
            for now in range(frames):
                result = pipeline.process_frame(
                    VideoFrame(frame_idx=now, ts_ms=now * 40, frame_bgr=frame, cam_id="cam"),
                    ["a dog"],
                )
                if result.tracks:
                    emitted.append(now)
    finally:
        index.close()
    return emitted


@pytest.mark.parametrize("lag", [0, 2], ids=["sync", "async"])
def test_pipeline_tracks_a_persistent_low_score_object_only_with_recovery(
    tmp_path: Path, lag: int
) -> None:
    assert _run(tmp_path / "off", _Grounder(0.12, 0.6), enabled=False, lag=lag) == []
    emitted = _run(tmp_path / "on", _Grounder(0.12, 0.6), enabled=True, lag=lag)
    assert emitted, "the recovered object never became a track"
    assert emitted[0] > 0, "a single low-score detection must not be emitted on its own"


@pytest.mark.parametrize("lag", [0, 2], ids=["sync", "async"])
def test_pipeline_does_not_track_a_persistent_low_objectness_box(tmp_path: Path, lag: int) -> None:
    assert _run(tmp_path, _Grounder(0.12, 0.05), enabled=True, lag=lag) == []


def test_pipeline_asks_the_grounder_for_the_score_floor_only_with_recovery(tmp_path: Path) -> None:
    off, on = _Grounder(0.12, 0.6), _Grounder(0.12, 0.6)
    _run(tmp_path / "off", off, enabled=False, lag=0, frames=3)
    _run(tmp_path / "on", on, enabled=True, lag=0, frames=3)
    assert set(off.thresholds) == {0.18}
    assert set(on.thresholds) == {0.10}


def test_open_vocab_defaults_are_the_configuration_confirmed_on_the_held_out_test() -> None:
    selected = json.loads(SELECTED_PATH.read_text(encoding="utf-8"))
    config = PipelineConfig.for_open_vocab(cam_id="cam")
    expected = PipelineConfig.for_open_vocab(
        cam_id="cam",
        **selected["pipeline"],
        tracker=open_vocab_tracker_preset(**selected["tracker"]),
    )
    assert config == expected
    assert config.objectness_recovery == ObjectnessRecoveryConfig(
        enabled=True, spawn_relative_objectness=0.97
    )
    assert config.keyframe_interval == 3
    assert config.tracker.min_consecutive_frames == 4


def test_harness_tracker_overrides_apply_on_top_of_the_default_tracker() -> None:
    config = common.build_pipeline_config(
        "cam", lag=0, pipeline_overrides={}, tracker_overrides={"lost_track_buffer_frames": 9}
    )
    assert config.tracker.lost_track_buffer_frames == 9
    assert config.tracker.min_consecutive_frames == 4
