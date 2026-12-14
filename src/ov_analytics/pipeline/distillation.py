"""CPU-only zero-VRAM student event classifier distilled from SmolVLM2 soft labels."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ov_analytics.index.semantic_store import calibrated_sigmoid_score
from ov_analytics.schemas import VlmVerificationOutput

_logger = logging.getLogger(__name__)
FEATURE_DIM = 6


@dataclass(frozen=True, slots=True)
class EventEvalMetrics:
    """Binary event verification evaluation metrics."""

    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    event_f1: float
    false_alarm_rate: float


def compute_event_metrics(
    y_true: Sequence[bool],
    y_pred: Sequence[bool],
) -> EventEvalMetrics:
    """Compute Event F1, Precision, Recall, and False Alarm Rate with zero-denom guards."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true={len(y_true)} vs y_pred={len(y_pred)}")
    if not y_true:
        raise ValueError("y_true and y_pred must not be empty")

    tp = fp = tn = fn = 0
    for gt_raw, pred_raw in zip(y_true, y_pred, strict=True):
        gt = bool(gt_raw)
        pred = bool(pred_raw)
        if gt and pred:
            tp += 1
        elif not gt and pred:
            fp += 1
        elif gt and not pred:
            fn += 1
        else:
            tn += 1

    if tp == 0 and fp == 0 and fn == 0:
        precision = 1.0
        recall = 1.0
        event_f1 = 1.0
    else:
        precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
        recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
        event_f1 = (2.0 * float(tp)) / float(2 * tp + fp + fn)

    far = float(fp) / float(fp + tn) if (fp + tn) > 0 else 0.0
    return EventEvalMetrics(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        event_f1=event_f1,
        false_alarm_rate=far,
    )


def _l2_normalize_vec(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Embedding vector must be non-empty and finite")
    norm = float(np.linalg.norm(arr))
    return arr / max(norm, 1e-12)


def extract_clip_features(
    frame_embs: np.ndarray,
    query_emb: np.ndarray,
    *,
    logit_scale: float,
    logit_bias: float,
) -> np.ndarray:
    """Compute fixed 6-dim CLIP/SigLIP2 similarity summary features independent of D."""
    frames_arr = np.asarray(frame_embs, dtype=np.float64)
    if frames_arr.ndim != 2 or frames_arr.shape[0] < 1 or frames_arr.shape[1] < 1:
        raise ValueError(f"frame_embs must be (T>=1, D>=1), got {frames_arr.shape}")
    if not np.all(np.isfinite(frames_arr)):
        raise ValueError("frame_embs contains non-finite values")
    q_norm = _l2_normalize_vec(query_emb)
    if frames_arr.shape[1] != q_norm.shape[0]:
        raise ValueError(
            f"Embedding dim mismatch: frame_embs={frames_arr.shape[1]} vs query={q_norm.shape[0]}"
        )

    norms = np.linalg.norm(frames_arr, axis=1, keepdims=True)
    frames_norm = frames_arr / np.maximum(norms, 1e-12)
    sims = frames_norm @ q_norm

    mean_sim = float(np.mean(sims))
    max_sim = float(np.max(sims))
    min_sim = float(np.min(sims))
    std_sim = float(np.std(sims))
    cal_mean = calibrated_sigmoid_score(mean_sim, logit_scale=logit_scale, logit_bias=logit_bias)
    cal_max = calibrated_sigmoid_score(max_sim, logit_scale=logit_scale, logit_bias=logit_bias)
    return np.array(
        [mean_sim, max_sim, min_sim, std_sim, cal_mean, cal_max],
        dtype=np.float64,
    )


def teacher_output_to_soft_prob(
    output: VlmVerificationOutput,
    *,
    eps: float = 1e-4,
) -> float:
    """Map calibrated binary (verified, confidence in [0.5, 1.0]) onto [eps, 1 - eps]."""
    conf = max(0.5, min(1.0, float(output.confidence)))
    prob = conf if output.verified else (1.0 - conf)
    return max(eps, min(1.0 - eps, prob))


@dataclass(frozen=True, slots=True)
class DistillationSample:
    """Single clip-query distillation example."""

    event_id: str
    frame_embs: np.ndarray
    query_emb: np.ndarray
    teacher_output: VlmVerificationOutput


class DistilledEventStudent:
    """Zero-VRAM CPU logistic classifier distilled from SmolVLM2 soft targets."""

    def __init__(
        self,
        *,
        weights: np.ndarray,
        bias: float,
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        threshold: float,
        logit_scale: float,
        logit_bias: float,
        temperature: float = 1.0,
    ) -> None:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        mu = np.asarray(feature_mean, dtype=np.float64).reshape(-1)
        sd = np.asarray(feature_std, dtype=np.float64).reshape(-1)
        if w.shape != (FEATURE_DIM,) or mu.shape != (FEATURE_DIM,) or sd.shape != (FEATURE_DIM,):
            raise ValueError(f"Student arrays must have shape ({FEATURE_DIM},)")
        if not np.all(np.isfinite(w)) or not np.all(np.isfinite(mu)) or not np.all(np.isfinite(sd)):
            raise ValueError("Student weight/scaling arrays must be finite")
        if (
            not math.isfinite(bias)
            or not math.isfinite(threshold)
            or not math.isfinite(logit_scale)
            or logit_scale <= 0.0
            or not math.isfinite(logit_bias)
            or not math.isfinite(temperature)
            or temperature <= 0.0
        ):
            raise ValueError("Non-finite student parameters or invalid logit_scale/temperature")

        self.weights = w
        self.bias = float(bias)
        self.feature_mean = mu
        self.feature_std = np.where(sd < 1e-8, 1.0, sd)
        self.threshold = float(threshold)
        self.logit_scale = float(logit_scale)
        self.logit_bias = float(logit_bias)
        self.temperature = float(temperature)

    def predict_proba(self, frame_embs: np.ndarray, query_emb: np.ndarray) -> float:
        x = extract_clip_features(
            frame_embs,
            query_emb,
            logit_scale=self.logit_scale,
            logit_bias=self.logit_bias,
        )
        return self.predict_proba_from_features(x)

    def predict_proba_from_features(self, features: np.ndarray) -> float:
        x = np.asarray(features, dtype=np.float64).reshape(-1)
        if x.shape != (FEATURE_DIM,) or not np.all(np.isfinite(x)):
            raise ValueError(f"features must be finite shape ({FEATURE_DIM},), got {x.shape}")
        z_norm = (x - self.feature_mean) / self.feature_std
        logit = (float(np.dot(self.weights, z_norm)) + self.bias) / self.temperature
        logit = max(-60.0, min(60.0, logit))
        return 1.0 / (1.0 + math.exp(-logit))

    def predict(self, frame_embs: np.ndarray, query_emb: np.ndarray) -> bool:
        return self.predict_proba(frame_embs, query_emb) >= self.threshold

    def save(self, path: Path | str) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "feature_dim": FEATURE_DIM,
            "weights": [float(v) for v in self.weights.tolist()],
            "bias": float(self.bias),
            "feature_mean": [float(v) for v in self.feature_mean.tolist()],
            "feature_std": [float(v) for v in self.feature_std.tolist()],
            "threshold": float(self.threshold),
            "logit_scale": float(self.logit_scale),
            "logit_bias": float(self.logit_bias),
            "temperature": float(self.temperature),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> DistilledEventStudent:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ValueError(f"Unsupported student artifact version: {payload.get('version')!r}")
        if payload.get("feature_dim") != FEATURE_DIM:
            raise ValueError(
                f"Unsupported student feature_dim {payload.get('feature_dim')!r} != {FEATURE_DIM}"
            )
        return cls(
            weights=np.asarray(payload["weights"], dtype=np.float64),
            bias=float(payload["bias"]),
            feature_mean=np.asarray(payload["feature_mean"], dtype=np.float64),
            feature_std=np.asarray(payload["feature_std"], dtype=np.float64),
            threshold=float(payload["threshold"]),
            logit_scale=float(payload["logit_scale"]),
            logit_bias=float(payload["logit_bias"]),
            temperature=float(payload.get("temperature", 1.0)),
        )


class DistillationTrainer:
    """Deterministic L2-regularized soft-label KD trainer via scipy L-BFGS-B."""

    def __init__(
        self,
        *,
        l2_reg: float = 1e-2,
        temperature: float = 1.0,
        logit_scale: float = 10.0,
        logit_bias: float = -2.0,
    ) -> None:
        if l2_reg < 0.0 or not math.isfinite(l2_reg):
            raise ValueError(f"l2_reg must be finite >= 0.0, got {l2_reg!r}")
        if temperature <= 0.0 or not math.isfinite(temperature):
            raise ValueError(f"temperature must be finite > 0.0, got {temperature!r}")
        if logit_scale <= 0.0 or not math.isfinite(logit_scale) or not math.isfinite(logit_bias):
            raise ValueError("logit_scale must be > 0 and logit_bias finite")
        self.l2_reg = float(l2_reg)
        self.temperature = float(temperature)
        self.logit_scale = float(logit_scale)
        self.logit_bias = float(logit_bias)

    def fit(self, samples: Sequence[DistillationSample]) -> DistilledEventStudent:
        if len(samples) < 2:
            raise ValueError(f"DistillationTrainer.fit requires >= 2 samples, got {len(samples)}")

        feats = np.stack(
            [
                extract_clip_features(
                    s.frame_embs,
                    s.query_emb,
                    logit_scale=self.logit_scale,
                    logit_bias=self.logit_bias,
                )
                for s in samples
            ],
            axis=0,
        )
        soft_targets = np.array(
            [teacher_output_to_soft_prob(s.teacher_output) for s in samples],
            dtype=np.float64,
        )
        teacher_bools = [bool(s.teacher_output.verified) for s in samples]

        mu = np.mean(feats, axis=0)
        sd_raw = np.std(feats, axis=0)
        sd = np.where(sd_raw < 1e-8, 1.0, sd_raw)
        x_norm = (feats - mu) / sd

        inv_t = 1.0 / self.temperature
        n_samples = float(len(samples))

        def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:FEATURE_DIM]
            b = float(params[FEATURE_DIM])
            logits = (x_norm @ w + b) * inv_t
            # Exact numerically stable BCE with soft targets: logaddexp(0, z) - y * z
            bce = float(np.mean(np.logaddexp(0.0, logits) - soft_targets * logits))
            loss = bce + 0.5 * self.l2_reg * float(np.dot(w, w))

            probs = np.asarray(expit(logits), dtype=np.float64)
            diff = (probs - soft_targets) * inv_t / n_samples
            grad_w = x_norm.T @ diff + self.l2_reg * w
            grad_b = float(np.sum(diff))
            return loss, np.concatenate([grad_w, np.array([grad_b], dtype=np.float64)])

        init_params = np.zeros(FEATURE_DIM + 1, dtype=np.float64)
        unique_classes = len(set(teacher_bools))
        if unique_classes < 2:
            _logger.warning(
                "DistillationTrainer received single teacher class (%s); fitting regularized prior",
                teacher_bools[0],
            )

        res = minimize(
            _loss_and_grad,
            init_params,
            jac=True,
            method="L-BFGS-B",
        )
        if not res.success or not np.all(np.isfinite(res.x)):
            _logger.warning("L-BFGS-B terminated with success=%s (%s)", res.success, res.message)

        w_opt = np.where(np.isfinite(res.x[:FEATURE_DIM]), res.x[:FEATURE_DIM], 0.0)
        b_opt = float(res.x[FEATURE_DIM]) if math.isfinite(float(res.x[FEATURE_DIM])) else 0.0

        prelim = DistilledEventStudent(
            weights=w_opt,
            bias=b_opt,
            feature_mean=mu,
            feature_std=sd,
            threshold=0.5,
            logit_scale=self.logit_scale,
            logit_bias=self.logit_bias,
            temperature=self.temperature,
        )
        probs = [prelim.predict_proba_from_features(feats[i]) for i in range(len(samples))]

        best_thr = 0.5
        best_f1 = -1.0
        for step in range(25):
            thr = 0.25 + step * 0.025
            preds = [p >= thr for p in probs]
            metrics = compute_event_metrics(teacher_bools, preds)
            if metrics.event_f1 > best_f1 or (
                math.isclose(metrics.event_f1, best_f1) and abs(thr - 0.5) < abs(best_thr - 0.5)
            ):
                best_f1 = metrics.event_f1
                best_thr = thr

        return DistilledEventStudent(
            weights=w_opt,
            bias=b_opt,
            feature_mean=mu,
            feature_std=sd,
            threshold=best_thr,
            logit_scale=self.logit_scale,
            logit_bias=self.logit_bias,
            temperature=self.temperature,
        )
