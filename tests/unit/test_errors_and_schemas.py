"""Unit tests for OV_ERROR_REGISTRY, scrub_ov_secrets, and strict Pydantic schemas."""

from __future__ import annotations

import pytest
from cv_edge_sdk.observability.errors import CORE_ERROR_META
from pydantic import TypeAdapter, ValidationError

from ov_analytics.errors import OV_ERROR_META, OV_ERROR_REGISTRY, ov_error, scrub_ov_secrets
from ov_analytics.schemas import (
    MaskRLE,
    NaturalLanguageQuery,
    OpenVocabDetection,
    PipelineConfig,
    PromptSpec,
    VlmVerificationOutput,
    VramBudgetConfig,
)


def test_ov_error_registry_contains_core_and_domain_codes() -> None:
    expected = set(CORE_ERROR_META.keys()) | set(OV_ERROR_META.keys())
    assert len(CORE_ERROR_META) == 17
    assert {"CV_VRAM_001", "CV_VRAM_002"}.issubset(CORE_ERROR_META.keys())
    assert len(OV_ERROR_META) == 14
    assert OV_ERROR_REGISTRY.codes() == frozenset(expected)

    err = ov_error("CV_VRAM_001", "Budget exceeded", {"projected_mb": 7000})
    assert err.meta.severity == "P1"
    assert err.meta.retryable is True
    assert err.meta.http_status == 503


def test_scrub_ov_secrets_redacts_standalone_hf_and_sdk_secrets() -> None:
    raw = (
        "rtsp://admin:pass123@10.0.0.1/stream "
        "Authorization: Bearer abc.def.ghi "
        "token hf_AbCdEf1234567890XYZ "
        "HF_TOKEN=hf_InlineToken999 "
        "KGAT_kaggleSecret123"
    )
    scrubbed = scrub_ov_secrets(raw)
    assert "pass123" not in scrubbed
    assert "abc.def.ghi" not in scrubbed
    assert "hf_AbCdEf1234567890XYZ" not in scrubbed
    assert "hf_InlineToken999" not in scrubbed
    assert "KGAT_kaggleSecret123" not in scrubbed

    err = ov_error(
        "CV_VLM_001",
        "Failed with hf_SecretTokenXYZ",
        details={"nested": ["rtsp://u:p@host/s", {"hf": "hf_AnotherSecret99"}]},
    )
    assert "hf_SecretTokenXYZ" not in str(err)
    assert "hf_AnotherSecret99" not in str(err.details)
    assert "u:p@" not in str(err.details)


def test_prompt_spec_discriminated_union() -> None:
    adapter: TypeAdapter[PromptSpec] = TypeAdapter(PromptSpec)
    text_prompt = adapter.validate_python({"kind": "text", "text": "  red suitcase  "})
    assert text_prompt.kind == "text"
    assert text_prompt.text == "red suitcase"

    box_prompt = adapter.validate_python(
        {"kind": "box", "xyxy": [10.0, 20.0, 50.0, 80.0], "label": "bag"}
    )
    assert box_prompt.kind == "box"

    with pytest.raises(ValidationError):
        adapter.validate_python({"kind": "text", "text": "   "})


@pytest.mark.parametrize("bad_val", [True, False, float("nan"), float("inf"), float("-inf")])
def test_rejects_bool_and_non_finite_floats(bad_val: object) -> None:
    with pytest.raises(ValidationError):
        OpenVocabDetection(xyxy=(0.0, 0.0, 10.0, 10.0), conf=bad_val, label="car", prompt_index=0)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        VlmVerificationOutput(
            event_id="ev-1",
            verified=True,
            confidence=bad_val,  # type: ignore[arg-type]
            reasoning="clear event",
        )


def test_rejects_bool_for_integer_fields() -> None:
    with pytest.raises(ValidationError):
        MaskRLE(size_hw=(True, 4), counts=(4,))  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        MaskRLE(size_hw=(2, 2), counts=(True, 3))  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        VramBudgetConfig(hard_ceiling_mb=True)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        PipelineConfig(cam_id="cam-0", keyframe_interval=True)  # type: ignore[arg-type]


def test_schema_boundary_invariants() -> None:
    with pytest.raises(ValidationError):
        MaskRLE(size_hw=(4, 4), counts=(10, 5))

    with pytest.raises(ValidationError):
        NaturalLanguageQuery(query_text="forklift", min_t_ms=500, max_t_ms=100)

    with pytest.raises(ValidationError):
        VramBudgetConfig(physical_vram_mb=8151, hard_ceiling_mb=8151)

    with pytest.raises(ValidationError):
        PipelineConfig(cam_id="cam-0", siglip_logit_scale=0.0)
