"""Adapter Protocols for Tier 1-3 models plus deterministic CPU synthetic fixtures."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from ov_analytics.errors import ov_error
from ov_analytics.schemas import (
    OpenVocabDetection,
    PromptSpec,
    TrackMaskRecord,
    VlmVerificationOutput,
)


@runtime_checkable
class BaseOpenVocabGrounder(Protocol):
    """Contract for Tier 1a open-vocabulary object detectors."""

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]: ...


@runtime_checkable
class BaseEmbeddingEncoder(Protocol):
    """Contract for Tier 1b vision-language embedding encoders (e.g., SigLIP 2)."""

    @property
    def dim(self) -> int: ...

    def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray: ...

    def encode_text(self, texts: Sequence[str]) -> np.ndarray: ...


@runtime_checkable
class BaseVideoMaskTracker(Protocol):
    """Contract for Tier 2 referring/streaming video mask trackers (M3)."""

    def track_mask(
        self,
        frame_bgr: np.ndarray,
        prompt: PromptSpec,
        *,
        frame_idx: int,
        ts_ms: int,
        track_id: int,
    ) -> TrackMaskRecord: ...


@runtime_checkable
class BaseVideoVlm(Protocol):
    """Contract for Tier 3 async VLM event verifiers (M4)."""

    def verify_event(
        self,
        event_id: str,
        frames_bgr: Sequence[np.ndarray],
        question: str,
    ) -> VlmVerificationOutput: ...


class SyntheticGrounder:
    """Deterministic CPU color-blob grounder for M1 real-fixture MP4 integration tests."""

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        if not prompts:
            raise ov_error("CV_GROUND_003", "Prompts sequence must not be empty")

        b, g, r = cv2.split(frame_bgr)
        h, w = frame_bgr.shape[:2]
        detections: list[OpenVocabDetection] = []

        for idx, raw_prompt in enumerate(prompts):
            prompt = raw_prompt.strip()
            low = prompt.lower()
            if "red" in low:
                mask = (r > 150) & (r.astype(np.int16) - np.maximum(b, g).astype(np.int16) > 60)
            elif "blue" in low:
                mask = (b > 150) & (b.astype(np.int16) - np.maximum(r, g).astype(np.int16) > 60)
            elif "green" in low:
                mask = (g > 150) & (g.astype(np.int16) - np.maximum(r, b).astype(np.int16) > 60)
            else:
                continue

            mask_u8 = mask.astype(np.uint8) * 255
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask_u8)
            for comp_id in range(1, num_labels):
                x, y, bw, bh, area = (int(v) for v in stats[comp_id])
                if area < 64 or bw < 4 or bh < 4:
                    continue
                conf = 0.90
                if conf < score_threshold:
                    continue
                x1 = float(max(0, x))
                y1 = float(max(0, y))
                x2 = float(min(w, x + bw))
                y2 = float(min(h, y + bh))
                if x2 > x1 and y2 > y1:
                    detections.append(
                        OpenVocabDetection(
                            xyxy=(x1, y1, x2, y2),
                            conf=conf,
                            label=prompt,
                            prompt_index=idx,
                        )
                    )
        return detections


class SyntheticEmbeddingEncoder:
    """Deterministic CPU 768-dim L2-normalized color/semantic encoder for M1 tests."""

    def __init__(self, *, dim: int = 768) -> None:
        if dim < 16:
            raise ValueError(f"SyntheticEmbeddingEncoder requires dim >= 16, got {dim}")
        self._dim = int(dim)

    @property
    def dim(self) -> int:
        return self._dim

    def _l2_rows(self, mat: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        return np.asarray(mat / norms, dtype=np.float32)

    def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        if not crops_bgr:
            return np.zeros((0, self._dim), dtype=np.float32)
        rows = np.zeros((len(crops_bgr), self._dim), dtype=np.float64)
        for i, crop in enumerate(crops_bgr):
            mean_bgr = np.mean(crop.astype(np.float64), axis=(0, 1))
            b_mean, g_mean, r_mean = float(mean_bgr[0]), float(mean_bgr[1]), float(mean_bgr[2])
            # Map BGR channel strengths into orthogonal semantic bands across 768 dims.
            rows[i, 0:256] = max(0.0, r_mean - 0.5 * (g_mean + b_mean)) / 255.0 + 0.02
            rows[i, 256:512] = max(0.0, b_mean - 0.5 * (r_mean + g_mean)) / 255.0 + 0.02
            rows[i, 512:768] = max(0.0, g_mean - 0.5 * (r_mean + b_mean)) / 255.0 + 0.02
        return self._l2_rows(rows)

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        rows = np.zeros((len(texts), self._dim), dtype=np.float64)
        for i, text in enumerate(texts):
            low = text.lower()
            rows[i, :] = 0.01
            if "red" in low:
                rows[i, 0:256] = 1.0
            if "blue" in low:
                rows[i, 256:512] = 1.0
            if "green" in low:
                rows[i, 512:768] = 1.0
            if "red" not in low and "blue" not in low and "green" not in low:
                rows[i, : self._dim] = 1.0
        return self._l2_rows(rows)
