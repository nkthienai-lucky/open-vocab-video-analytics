"""The OpenVINO CPU edge grounders, without OpenVINO: decoding, score mapping and the profile."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.adapters import create_open_vocab_grounder
from ov_analytics.adapters.edge_grounder import (
    CompiledPromptCpuGrounder,
    ScoreMap,
    TextConditionedCpuGrounder,
    _decode_query_scores,
    bare_class_name,
)
from ov_analytics.adapters.protocols import BaseOpenVocabGrounder
from ov_analytics.schemas import PipelineConfig

ANCHORS = [[0.0, 0.0], [0.40, 0.18], [0.60, 0.30], [1.0, 1.0]]


class _FakeRunner:
    def __init__(self, outputs: Mapping[str, np.ndarray]) -> None:
        self.outputs = dict(outputs)
        self.calls: list[dict[str, np.ndarray]] = []
        self.closed = False

    def infer(self, inputs: Mapping[str, np.ndarray], **_kwargs: Any) -> dict[str, np.ndarray]:
        self.calls.append(dict(inputs))
        return self.outputs

    def close(self) -> None:
        self.closed = True


class _FakeTokenizer:
    def __init__(self) -> None:
        self.texts: list[list[str]] = []

    def __call__(self, texts: list[str], **kwargs: Any) -> dict[str, np.ndarray]:
        self.texts.append(list(texts))
        shape = (len(texts), int(kwargs["max_length"]))
        return {"input_ids": np.ones(shape, np.int64), "attention_mask": np.ones(shape, np.int64)}


def _student(
    tmp_path: Path,
    scores: list[list[float]],
    boxes: list[list[float]],
    *,
    score_map: list[list[float]] | None = None,
    raw_scores: bool | None = None,
) -> tuple[TextConditionedCpuGrounder, _FakeRunner, _FakeRunner, _FakeTokenizer]:
    profile = {
        "detector": "detector.xml",
        "text_encoder": "text_encoder.xml",
        "input_size": 64,
        "text_template": "a photo of a {}",
        "text_max_length": 16,
        "score_map": score_map,
    }
    (tmp_path / "profile.json").write_text(json.dumps(profile))
    grounder = TextConditionedCpuGrounder(
        tmp_path, raw_scores=score_map is None if raw_scores is None else raw_scores
    )
    detector = _FakeRunner(
        {"scores": np.asarray([scores], np.float32), "boxes": np.asarray([boxes], np.float32)}
    )
    text = _FakeRunner({"text_embeds": np.ones((len(scores[0]), 512), np.float32)})
    grounder._runners[tmp_path / "detector.xml"] = detector
    grounder._runners[tmp_path / "text_encoder.xml"] = text
    tokenizer = _FakeTokenizer()
    grounder._tokenizer = tokenizer
    return grounder, detector, text, tokenizer


FRAME = np.zeros((100, 200, 3), dtype=np.uint8)


def test_decode_scales_boxes_to_the_frame_and_labels_them_with_the_prompt() -> None:
    scores = np.asarray([[0.1, 0.9], [0.05, 0.02]], np.float32)
    boxes = np.asarray([[0.5, 0.5, 0.5, 0.5], [0.2, 0.2, 0.1, 0.1]], np.float32)
    found = _decode_query_scores(scores, boxes, ["a dog", "a camel"], (200, 100), 0.3)
    assert len(found) == 1
    assert found[0].label == "a camel"
    assert found[0].prompt_index == 1
    assert found[0].xyxy == pytest.approx((50.0, 25.0, 150.0, 75.0))
    assert found[0].conf == pytest.approx(0.9)


def test_decode_clips_to_the_frame() -> None:
    scores = np.asarray([[0.9]], np.float32)
    boxes = np.asarray([[0.95, 0.5, 0.5, 0.5]], np.float32)
    found = _decode_query_scores(scores, boxes, ["a dog"], (200, 100), 0.3)
    assert found[0].xyxy == pytest.approx((140.0, 25.0, 200.0, 75.0))


def test_decode_rejects_a_prompt_count_the_model_did_not_score() -> None:
    with pytest.raises(AppError):
        _decode_query_scores(
            np.zeros((2, 3), np.float32), np.zeros((2, 4), np.float32), ["a dog"], (10, 10), 0.3
        )


@pytest.mark.parametrize(
    ("prompt", "name"),
    [
        ("a camel", "camel"),
        ("an elephant", "elephant"),
        ("The  red car", "red car"),
        ("person", "person"),
        ("anvil", "anvil"),
    ],
)
def test_bare_class_name(prompt: str, name: str) -> None:
    assert bare_class_name(prompt) == name


def test_score_map_round_trips_and_puts_the_anchors_where_they_belong() -> None:
    score_map = ScoreMap(ANCHORS)
    assert score_map.reported(0.40) == pytest.approx(0.18)
    assert score_map.reported(0.60) == pytest.approx(0.30)
    assert score_map.raw(0.18) == pytest.approx(0.40)
    for raw in (0.05, 0.45, 0.93):
        assert score_map.raw(score_map.reported(raw)) == pytest.approx(raw)


@pytest.mark.parametrize(
    "anchors",
    [
        [[0.0, 0.0]],
        [[0.0, 0.0], [0.5, 0.3], [0.4, 0.4], [1.0, 1.0]],
        [[0.0, 0.0], [0.5, 0.3], [0.6, 0.2], [1.0, 1.0]],
        [[0.1, 0.0], [1.0, 1.0]],
    ],
)
def test_score_map_rejects_anchors_that_are_not_a_monotone_map(anchors: list[list[float]]) -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        ScoreMap(anchors)


def test_student_is_a_grounder(tmp_path: Path) -> None:
    grounder, *_ = _student(tmp_path, [[0.9]], [[0.5, 0.5, 0.5, 0.5]])
    assert isinstance(grounder, BaseOpenVocabGrounder)


def test_student_formats_prompts_once_per_prompt_set(tmp_path: Path) -> None:
    grounder, detector, text, tokenizer = _student(tmp_path, [[0.9, 0.1]], [[0.5, 0.5, 0.5, 0.5]])
    grounder.ground(FRAME, ["a camel", "an umbrella"], score_threshold=0.3)
    grounder.ground(FRAME, ["a camel", "an umbrella"], score_threshold=0.3)
    assert tokenizer.texts == [["a photo of a camel", "a photo of a umbrella"]]
    assert len(text.calls) == 1
    assert len(detector.calls) == 2
    grounder.ground(FRAME, ["a goat", "a pig"], score_threshold=0.3)
    assert len(text.calls) == 2


def test_student_feeds_rgb_in_unit_range_at_the_profile_size(tmp_path: Path) -> None:
    grounder, detector, _text, _tok = _student(tmp_path, [[0.9]], [[0.5, 0.5, 0.5, 0.5]])
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[..., 0] = 255
    grounder.ground(frame, ["a dog"], score_threshold=0.3)
    pixels = detector.calls[0]["pixel_values"]
    assert pixels.shape == (1, 3, 64, 64)
    assert pixels[0, 2].min() == pytest.approx(1.0)
    assert pixels[0, 0].max() == pytest.approx(0.0)


def test_student_applies_the_profile_score_map_to_threshold_and_scores(tmp_path: Path) -> None:
    boxes = [[0.25, 0.25, 0.3, 0.3], [0.75, 0.75, 0.3, 0.3]]
    grounder, *_ = _student(tmp_path, [[0.60], [0.35]], boxes, score_map=ANCHORS)
    found = grounder.ground(FRAME, ["a dog"], score_threshold=0.18)
    assert [d.conf for d in found] == [pytest.approx(0.30)]


def test_student_raw_scores_ignores_the_profile_score_map(tmp_path: Path) -> None:
    boxes = [[0.25, 0.25, 0.3, 0.3], [0.75, 0.75, 0.3, 0.3]]
    grounder, *_ = _student(tmp_path, [[0.60], [0.35]], boxes, score_map=ANCHORS, raw_scores=True)
    found = grounder.ground(FRAME, ["a dog"], score_threshold=0.18)
    assert [d.conf for d in found] == [pytest.approx(0.60), pytest.approx(0.35)]


def test_student_unload_closes_the_runners(tmp_path: Path) -> None:
    grounder, detector, text, _tok = _student(tmp_path, [[0.9]], [[0.5, 0.5, 0.5, 0.5]])
    grounder.unload()
    assert detector.closed and text.closed


def test_student_without_an_export_says_how_to_get_one(tmp_path: Path) -> None:
    with pytest.raises(AppError, match=r"training/cpu_edge"):
        TextConditionedCpuGrounder(tmp_path / "nowhere")


@pytest.mark.parametrize("prompts", [[], ["  "], "a dog"])
def test_student_rejects_bad_prompts(tmp_path: Path, prompts: Any) -> None:
    grounder, *_ = _student(tmp_path, [[0.9]], [[0.5, 0.5, 0.5, 0.5]])
    with pytest.raises(AppError):
        grounder.ground(FRAME, prompts)


def test_compiled_grounder_refuses_a_prompt_set_that_was_not_compiled(tmp_path: Path) -> None:
    (tmp_path / "abc.json").write_text(json.dumps({"prompts": ["a dog"]}))
    grounder = CompiledPromptCpuGrounder(tmp_path)
    with pytest.raises(AppError, match="was not compiled"):
        grounder.ground(FRAME, ["a camel"])


def test_cpu_edge_profile_is_opt_in() -> None:
    edge = PipelineConfig.for_cpu_edge("cam")
    # The CPU grounder reports no objectness or margin: its base is the classic profile.
    default = PipelineConfig.for_open_vocab_classic("cam")
    assert (edge.keyframe_interval, edge.async_grounding, edge.async_embedding) == (2, True, True)
    assert (default.keyframe_interval, default.async_grounding, default.async_embedding) == (
        5,
        False,
        False,
    )
    changed = {
        key for key, value in edge.model_dump().items() if value != default.model_dump()[key]
    }
    assert changed == {
        "keyframe_interval",
        "async_grounding",
        "async_embedding",
        "max_crops_per_keyframe",
        "cmc_max_width",
    }


def test_factory_builds_the_cpu_edge_grounder_from_a_model_dir(tmp_path: Path) -> None:
    _student(tmp_path, [[0.9]], [[0.5, 0.5, 0.5, 0.5]], score_map=ANCHORS)
    grounder = create_open_vocab_grounder("cpu-edge", model_dir=tmp_path)
    assert isinstance(grounder, TextConditionedCpuGrounder)
    with pytest.raises(ValueError, match="model_dir"):
        create_open_vocab_grounder("cpu-edge")


def test_a_profile_without_a_score_map_is_refused_unless_raw_scores_are_asked_for(
    tmp_path: Path,
) -> None:
    _student(tmp_path, [[0.9]], [[0.5, 0.5, 0.5, 0.5]])
    with pytest.raises(AppError, match="apply_score_map"):
        TextConditionedCpuGrounder(tmp_path)
    TextConditionedCpuGrounder(tmp_path, raw_scores=True)
