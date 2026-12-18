"""Score handling of the opt-in OmDet-Turbo grounder, without loading the model."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.adapters import create_open_vocab_grounder, grounding_dino, omdet_support
from ov_analytics.adapters.grounding_dino import OMDET_TURBO_SCORE_ANCHORS, OmDetTurboGrounder
from ov_analytics.adapters.owlv2 import Owlv2Adapter
from ov_analytics.adapters.protocols import BaseOpenVocabGrounder
from ov_analytics.schemas import OpenVocabDetection


def test_it_is_a_grounder() -> None:
    assert isinstance(OmDetTurboGrounder(), BaseOpenVocabGrounder)


@pytest.mark.parametrize(("raw", "reported"), OMDET_TURBO_SCORE_ANCHORS)
def test_anchors_map_exactly_both_ways(raw: float, reported: float) -> None:
    grounder = OmDetTurboGrounder()
    assert grounder.calibrated(raw) == pytest.approx(reported)
    assert grounder.raw_threshold(reported) == pytest.approx(raw)


def test_the_map_is_strictly_increasing() -> None:
    grounder = OmDetTurboGrounder()
    mapped = [grounder.calibrated(float(x)) for x in np.linspace(0.0, 1.0, 501)]
    assert all(b > a for a, b in zip(mapped, mapped[1:], strict=False))


def test_threshold_goes_in_on_the_owlv2_scale_and_scores_come_out_on_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t18 = OMDET_TURBO_SCORE_ANCHORS[1][0]
    t30 = OMDET_TURBO_SCORE_ANCHORS[2][0]
    seen: list[float] = []

    def fake_ground(
        _self: Any, _frame: Any, prompts: Any, *, score_threshold: float
    ) -> list[OpenVocabDetection]:
        seen.append(score_threshold)
        return [OpenVocabDetection(xyxy=(0, 0, 9, 9), conf=t30, label=prompts[0], prompt_index=0)]

    monkeypatch.setattr(grounding_dino.HfZeroShotGrounder, "ground", fake_ground)
    out = OmDetTurboGrounder().ground(
        np.zeros((16, 16, 3), dtype=np.uint8), ["a dog"], score_threshold=0.18
    )
    assert seen == [pytest.approx(t18)]
    assert [(d.label, d.conf) for d in out] == [("a dog", pytest.approx(0.30))]


@pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan")])
def test_thresholds_outside_the_unit_interval_are_rejected(bad: float) -> None:
    with pytest.raises(AppError, match="score_threshold"):
        OmDetTurboGrounder().ground(
            np.zeros((16, 16, 3), dtype=np.uint8), ["a dog"], score_threshold=bad
        )


def test_it_is_selectable_by_name_and_owlv2_stays_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The factory now refuses early without `timm` (tests/unit/test_omdet_optional.py).
    monkeypatch.setattr(omdet_support, "omdet_missing_dependency", lambda: None)
    assert type(create_open_vocab_grounder()) is Owlv2Adapter
    assert type(create_open_vocab_grounder("omdet-turbo")) is OmDetTurboGrounder
    with pytest.raises(ValueError, match="unknown open-vocabulary grounder"):
        create_open_vocab_grounder("yolo")  # type: ignore[arg-type]
