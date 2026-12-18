"""Prompt formatting of the bake-off detectors follows each model card."""

from __future__ import annotations

import pytest

from ov_analytics.adapters.grounding_dino import omdet_class_names


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("a person", "person"),
        ("an elephant", "elephant"),
        ("the dog", "dog"),
        ("A Car", "Car"),
        ("a microwave oven", "microwave oven"),
        ("  a gun ", "gun"),
        ("antelope", "antelope"),
        ("apple", "apple"),
        ("theatre seat", "theatre seat"),
        ("remote", "remote"),
    ],
)
def test_omdet_gets_bare_class_names(prompt: str, expected: str) -> None:
    assert omdet_class_names([prompt]) == [expected]


def test_order_and_length_are_kept_so_labels_map_back_to_prompts() -> None:
    assert omdet_class_names(["a cow", "a car", "an elephant"]) == ["cow", "car", "elephant"]
