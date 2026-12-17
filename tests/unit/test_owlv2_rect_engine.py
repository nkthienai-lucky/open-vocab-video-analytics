"""Input geometry for the variable-height OWLv2 engine."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from cv_edge_sdk.inference.runner import build_sidecar_meta, write_sidecar_meta
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.adapters.owlv2 import (
    Owlv2Adapter,
    build_owlv2_rect_trt_engine,
    export_owlv2_rect_vision_onnx,
    owlv2_rect_rows,
)


@pytest.mark.parametrize(
    ("frame_hw", "margin", "expected"),
    [
        ((480, 854), 0, 34),
        ((480, 854), 4, 38),
        ((480, 910), 0, 32),
        ((480, 1152), 0, 25),
        ((1080, 1920), 0, 34),
        ((720, 960), 0, 45),
        ((480, 854), 100, 60),
        ((100, 4000), 0, 16),
        ((640, 640), 0, 60),
        ((854, 480), 0, 60),
    ],
)
def test_rows_cover_the_image_content(
    frame_hw: tuple[int, int], margin: int, expected: int
) -> None:
    assert owlv2_rect_rows(frame_hw, margin_rows=margin, min_rows=16) == expected


def test_rows_never_cut_image_pixels() -> None:
    for h in range(300, 961, 7):
        rows = owlv2_rect_rows((h, 960), margin_rows=0, min_rows=16)
        assert rows * 16 >= h


def _adapter(meta: dict[str, Any] | None, **kwargs: Any) -> Any:
    runner: Any = SimpleNamespace() if meta is None else SimpleNamespace(_meta=meta)
    return Owlv2Adapter(vision_runner=runner, **kwargs)


def test_square_engine_keeps_the_square_input() -> None:
    assert _adapter({"precision": "fp16"})._vision_input_hw((480, 854)) == (960, 960)
    assert _adapter(None)._vision_input_hw((480, 854)) == (960, 960)


def test_rect_engine_gets_a_frame_shaped_input() -> None:
    meta = {"owlv2_rect": {"min_rows": 16, "max_rows": 60}}
    assert _adapter(meta)._vision_input_hw((480, 854)) == (544, 960)
    assert _adapter(meta, rect_margin_rows=4)._vision_input_hw((480, 854)) == (608, 960)
    assert _adapter(meta)._vision_input_hw((854, 480)) == (960, 960)


@pytest.mark.parametrize("bad", [-1, 1.5, True])
def test_margin_must_be_a_non_negative_int(bad: Any) -> None:
    with pytest.raises(ValueError, match="rect_margin_rows"):
        Owlv2Adapter(rect_margin_rows=bad)


def test_export_rejects_an_impossible_row_count(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="min_rows"):
        export_owlv2_rect_vision_onnx(tmp_path / "x.onnx", min_rows=61)


def test_engine_build_refuses_a_square_export(tmp_path: Path) -> None:
    onnx_path = tmp_path / "square.onnx"
    onnx_path.write_bytes(b"not read")
    write_sidecar_meta(onnx_path, build_sidecar_meta(precision="fp32"))
    with pytest.raises(AppError, match="not a variable-height"):
        build_owlv2_rect_trt_engine(onnx_path, tmp_path / "out.engine")


def test_engine_build_reports_a_missing_export(tmp_path: Path) -> None:
    with pytest.raises(AppError, match="Missing OWLv2 ONNX"):
        build_owlv2_rect_trt_engine(tmp_path / "absent.onnx", tmp_path / "out.engine")
