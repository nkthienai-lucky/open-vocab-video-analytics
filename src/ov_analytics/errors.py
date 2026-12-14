"""Domain error registry (OV_ERROR_REGISTRY) and HF-aware secret scrubbing."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from cv_edge_sdk.observability.errors import (
    DEFAULT_ERROR_REGISTRY,
    AppError,
    ErrorMeta,
    ErrorRegistry,
)
from cv_edge_sdk.observability.logging import scrub_secrets

_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9_]+\b")

OV_ERROR_META: dict[str, ErrorMeta] = {
    "CV_GROUND_001": ErrorMeta(severity="P1", retryable=False, http_status=None),
    "CV_GROUND_002": ErrorMeta(severity="P2", retryable=True, http_status=503),
    "CV_GROUND_003": ErrorMeta(severity="P3", retryable=False, http_status=400),
    "CV_MASK_001": ErrorMeta(severity="P1", retryable=False, http_status=None),
    "CV_MASK_002": ErrorMeta(severity="P2", retryable=False, http_status=400),
    "CV_MASK_003": ErrorMeta(severity="P2", retryable=True, http_status=None),
    "CV_VLM_001": ErrorMeta(severity="P1", retryable=False, http_status=None),
    "CV_VLM_002": ErrorMeta(severity="P2", retryable=True, http_status=503),
    "CV_VLM_003": ErrorMeta(severity="P2", retryable=False, http_status=None),
    "CV_VLM_004": ErrorMeta(severity="P1", retryable=False, http_status=403),
    "CV_VRAM_001": ErrorMeta(severity="P1", retryable=True, http_status=503),
    "CV_VRAM_002": ErrorMeta(severity="P0", retryable=True, http_status=503),
    "CV_QUERY_001": ErrorMeta(severity="P3", retryable=False, http_status=400),
    "CV_QUERY_002": ErrorMeta(severity="P1", retryable=False, http_status=500),
}

OV_ERROR_REGISTRY: ErrorRegistry = DEFAULT_ERROR_REGISTRY.extend(OV_ERROR_META)


def scrub_ov_secrets(value: Any) -> Any:
    """Extend SDK secret scrubbing to redact standalone HuggingFace hf_* tokens."""
    base = scrub_secrets(value)
    if isinstance(base, str):
        return _HF_TOKEN_RE.sub("[REDACTED]", base)
    if isinstance(base, (bytes, bytearray)):
        decoded = bytes(base).decode("utf-8", errors="replace")
        return _HF_TOKEN_RE.sub("[REDACTED]", decoded)
    if isinstance(base, BaseException):
        return _HF_TOKEN_RE.sub("[REDACTED]", str(base))
    if isinstance(base, Mapping):
        return {k: scrub_ov_secrets(v) for k, v in base.items()}
    if isinstance(base, list):
        return [scrub_ov_secrets(item) for item in base]
    if isinstance(base, tuple):
        return tuple(scrub_ov_secrets(item) for item in base)
    if isinstance(base, set):
        return {scrub_ov_secrets(item) for item in base}
    if isinstance(base, frozenset):
        return frozenset(scrub_ov_secrets(item) for item in base)
    return base


def ov_error(
    code: str,
    message: str,
    details: Mapping[str, Any] | None = None,
) -> AppError:
    """Construct an AppError bound to OV_ERROR_REGISTRY with scrubbed message/details."""
    safe_msg = str(scrub_ov_secrets(message))
    safe_details = scrub_ov_secrets(dict(details)) if details is not None else None
    return AppError(
        code,
        safe_msg,
        details=safe_details,
        registry=OV_ERROR_REGISTRY,
    )
