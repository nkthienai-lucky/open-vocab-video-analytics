"""CV_MODEL_004 Precision Gate wrapper delegating to cv_edge_sdk.export.precision_gate."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from cv_edge_sdk.export.precision_gate import PrecisionGateReport, evaluate_precision_gate

from ov_analytics.errors import ov_error


@dataclass(frozen=True, slots=True)
class EmbeddingParitySummary:
    """Pairwise cosine similarity & magnitude parity metrics across reference vs candidate.

    ``max_abs_diff`` / ``mean_abs_diff`` measure deviation on L2-normalized rows, while
    ``raw_max_abs_diff`` records the maximum element-wise difference on unnormalized arrays.
    """

    num_samples: int
    embedding_dim: int
    mean_cosine_sim: float
    min_cosine_sim: float
    max_abs_diff: float
    mean_abs_diff: float
    raw_max_abs_diff: float = 0.0


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization clamped at 1e-12, returning float32."""
    arr = np.asarray(mat, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return np.asarray(arr / norms, dtype=np.float32)


def _normalize_finite_matrix(mat: np.ndarray, *, label: str) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ov_error("CV_MODEL_004", f"{label} must have shape (N>=1, D>=1), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ov_error("CV_MODEL_004", f"{label} contains NaN or Inf values")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ov_error("CV_MODEL_004", f"{label} contains zero-norm embedding row(s)")
    return arr, arr / norms


def evaluate_embedding_parity(
    model_name: str,
    ref_embs: np.ndarray,
    cand_embs: np.ndarray,
    *,
    max_cosine_drop: float = 0.005,
    candidate_backend: str = "trt_fp16",
    fallback_backend: str = "onnx_cuda",
) -> tuple[PrecisionGateReport, EmbeddingParitySummary]:
    """Compare candidate vs reference embeddings and emit SDK PrecisionGateReport (CV_MODEL_004)."""
    if (
        isinstance(max_cosine_drop, bool)
        or not math.isfinite(max_cosine_drop)
        or max_cosine_drop < 0.0
    ):
        raise ov_error(
            "CV_MODEL_004",
            f"max_cosine_drop must be finite >= 0.0, got {max_cosine_drop!r}",
        )
    ref_raw, ref_norm = _normalize_finite_matrix(ref_embs, label="ref_embs")
    cand_raw, cand_norm = _normalize_finite_matrix(cand_embs, label="cand_embs")
    if ref_raw.shape != cand_raw.shape:
        raise ov_error(
            "CV_MODEL_004",
            f"Embedding shape mismatch: ref={ref_raw.shape} vs cand={cand_raw.shape}",
        )

    cos_sims = np.clip(np.sum(ref_norm * cand_norm, axis=1), -1.0, 1.0)
    abs_diffs = np.abs(ref_norm - cand_norm)
    raw_abs_diffs = np.abs(ref_raw - cand_raw)

    min_cos = float(np.min(cos_sims))
    mean_cos = float(np.mean(cos_sims))
    max_diff = float(np.max(abs_diffs))
    mean_diff = float(np.mean(abs_diffs))
    raw_max_diff = float(np.max(raw_abs_diffs))

    report = evaluate_precision_gate(
        model_name=model_name,
        fp32_score=1.0,
        candidate_score=min_cos,
        metric_name="min_cosine_sim",
        max_drop=float(max_cosine_drop),
        candidate_backend=candidate_backend,
        fallback_backend=fallback_backend,
    )
    summary = EmbeddingParitySummary(
        num_samples=int(ref_raw.shape[0]),
        embedding_dim=int(ref_raw.shape[1]),
        mean_cosine_sim=mean_cos,
        min_cosine_sim=min_cos,
        max_abs_diff=max_diff,
        mean_abs_diff=mean_diff,
        raw_max_abs_diff=raw_max_diff,
    )
    return report, summary


def assert_precision_gate_passed(report: PrecisionGateReport) -> PrecisionGateReport:
    """Raise AppError(CV_MODEL_004) if PrecisionGateReport failed."""
    if not report.passed:
        metrics_str = ", ".join(
            f"{m.name}: ref={m.fp32_value:.4f} vs cand={m.candidate_value:.4f} "
            f"(drop={m.drop:.5f} > {m.max_allowed_drop:.5f})"
            for m in report.metrics
        )
        raise ov_error(
            "CV_MODEL_004",
            f"Precision gate failed for '{report.model_name}' "
            f"(cand={report.candidate_backend}, fallback={report.recommended_backend}): "
            f"{metrics_str}",
        )
    return report
