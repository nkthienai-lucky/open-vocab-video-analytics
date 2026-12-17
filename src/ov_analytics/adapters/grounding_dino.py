"""Apache-2.0 Grounding-DINO-Tiny adapter with BF16 autocast and VRAM shedding."""

from __future__ import annotations

import gc
import inspect
import math
import re
from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any

import cv2
import numpy as np
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.adapters.owlv2 import filter_and_nms_detections
from ov_analytics.errors import ov_error
from ov_analytics.runtime import VramBudgetGovernor
from ov_analytics.schemas import OpenVocabDetection

DEFAULT_GROUNDING_DINO_MODEL = "IDEA-Research/grounding-dino-tiny"
_LEADING_ARTICLE = re.compile(r"^(?:a|an|the)\s+", re.IGNORECASE)


def omdet_class_names(prompts: Sequence[str]) -> list[str]:
    """Prompts as OmDet-Turbo takes them: bare class names, `"a remote"` -> `"remote"`.

    Its model card passes `["cat", "remote"]`, unlike the Grounding DINO family, whose cards pass
    `["a cat", "a remote control"]`. With the article left in, OmDet-Turbo fires on absent classes.
    """
    return [_LEADING_ARTICLE.sub("", p.strip(), count=1) for p in prompts]


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def _match_chunk_prompt(raw_label: str, chunk_prompts: Sequence[str]) -> tuple[int, str] | None:
    cleaned = raw_label.strip().lower()
    if not cleaned:
        return None
    for idx, prompt in enumerate(chunk_prompts):
        if cleaned == prompt.strip().lower():
            return idx, prompt
    for idx, prompt in enumerate(chunk_prompts):
        p_low = prompt.strip().lower()
        if p_low in cleaned:
            return idx, prompt
        if len(cleaned) >= 3 and cleaned in p_low.split():
            return idx, prompt
    return None


class GroundingDinoAdapter:
    """Open-vocab detector wrapping IDEA-Research/grounding-dino-tiny (Apache-2.0)."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_GROUNDING_DINO_MODEL,
        device: str = "cuda:0",
        max_prompts_per_call: int = 15,
        estimated_vram_mb: int = 2100,
        governor: VramBudgetGovernor | None = None,
    ) -> None:
        if max_prompts_per_call < 1:
            raise ValueError(f"max_prompts_per_call must be >= 1, got {max_prompts_per_call}")
        self.model_id = model_id
        self.device = device
        self.max_prompts_per_call = max_prompts_per_call
        self.estimated_vram_mb = estimated_vram_mb
        self._governor = governor
        self._processor: Any = None
        self._model: Any = None
        self._last_peak_vram_mb: float | None = None

        if self._governor is not None:
            self._governor.register_shed_handler(
                "hot",
                self.unload,
                key=f"GroundingDinoAdapter:{id(self)}",
            )

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    @property
    def last_peak_vram_mb(self) -> float | None:
        return self._last_peak_vram_mb

    def load(self) -> None:
        """Lazily load Grounding DINO weights onto target device."""
        if self.is_loaded:
            return
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            target_device = (
                self.device
                if (self.device.startswith("cuda") and torch.cuda.is_available())
                else "cpu"
            )
            self.device = target_device
            try:
                processor = AutoProcessor.from_pretrained(self.model_id, local_files_only=True)
                model = AutoModelForZeroShotObjectDetection.from_pretrained(
                    self.model_id,
                    local_files_only=True,
                )
            except OSError:
                processor = AutoProcessor.from_pretrained(self.model_id)
                model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id)
            model.to(target_device)
            model.eval()
            self._processor = processor
            self._model = model
        except Exception as exc:
            if _is_cuda_oom(exc):
                if self._governor is not None:
                    self._governor.record_oom_shedding(exc)
                self.unload()
                raise ov_error("CV_VRAM_002", f"CUDA OOM loading {self.model_id}: {exc}") from exc
            raise ov_error(
                "CV_GROUND_001",
                f"Failed to load GroundingDINO '{self.model_id}': {exc}",
            ) from exc

    def unload(self) -> None:
        """Release model weights and clear CUDA cache."""
        self._model = None
        self._processor = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _validate_inputs(
        self,
        prompts: Sequence[str],
        score_threshold: float,
    ) -> list[str]:
        if (
            isinstance(score_threshold, bool)
            or not isinstance(score_threshold, (int, float))
            or not math.isfinite(score_threshold)
            or score_threshold < 0.0
            or score_threshold > 1.0
        ):
            raise ov_error(
                "CV_GROUND_003",
                f"score_threshold must be finite in [0.0, 1.0], got {score_threshold!r}",
            )
        cleaned = [p.strip() for p in prompts if isinstance(p, str) and p.strip()]
        if not cleaned:
            raise ov_error("CV_GROUND_003", "Prompts sequence must contain at least one label")
        return cleaned

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        """Run open-vocabulary detection across chunked prompt sets."""
        valid_prompts = self._validate_inputs(prompts, score_threshold)
        if frame_bgr.ndim != 3 or frame_bgr.shape[0] <= 0 or frame_bgr.shape[1] <= 0:
            raise ov_error("CV_GROUND_003", f"Invalid frame shape: {frame_bgr.shape}")

        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        detections: list[OpenVocabDetection] = []

        lease_ctx = (
            self._governor.acquire_tier("hot", self.estimated_vram_mb)
            if self._governor is not None
            else nullcontext()
        )
        try:
            with lease_ctx:
                self.load()
                import torch
                from PIL import Image

                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                use_cuda_bf16 = self.device.startswith("cuda") and torch.cuda.is_available()
                if use_cuda_bf16:
                    torch.cuda.reset_peak_memory_stats(self.device)
                post_fn = self._processor.post_process_grounded_object_detection
                sig_params = inspect.signature(post_fn).parameters

                with torch.inference_mode():
                    amp_ctx = (
                        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                        if use_cuda_bf16
                        else nullcontext()
                    )
                    for chunk_start in range(0, len(valid_prompts), self.max_prompts_per_call):
                        chunk = valid_prompts[chunk_start : chunk_start + self.max_prompts_per_call]
                        text_query = " . ".join(p.lower() for p in chunk) + " ."
                        inputs = self._processor(
                            images=pil_img,
                            text=text_query,
                            return_tensors="pt",
                        )
                        moved = {k: v.to(self.device) for k, v in inputs.items()}
                        with amp_ctx:
                            outputs = self._model(**moved)

                        post_kwargs: dict[str, Any] = {
                            "target_sizes": [(h, w)],
                            "text_threshold": float(score_threshold),
                        }
                        if "threshold" in sig_params:
                            post_kwargs["threshold"] = float(score_threshold)
                        elif "box_threshold" in sig_params:
                            post_kwargs["box_threshold"] = float(score_threshold)
                        if "input_ids" in moved and "input_ids" in sig_params:
                            post_kwargs["input_ids"] = moved["input_ids"]

                        results = post_fn(outputs, **post_kwargs)
                        if not results:
                            continue
                        res0 = results[0]
                        boxes = res0["boxes"].detach().float().cpu().numpy()
                        scores = res0["scores"].detach().float().cpu().numpy()
                        raw_labels = res0.get("text_labels", res0.get("labels", []))

                        for box, score_val, raw_lbl in zip(boxes, scores, raw_labels, strict=False):
                            score = float(score_val)
                            if score < score_threshold:
                                continue
                            matched = _match_chunk_prompt(str(raw_lbl), chunk)
                            if matched is None:
                                continue
                            local_idx, canonical_label = matched
                            x1 = max(0.0, min(float(w), float(box[0])))
                            y1 = max(0.0, min(float(h), float(box[1])))
                            x2 = max(0.0, min(float(w), float(box[2])))
                            y2 = max(0.0, min(float(h), float(box[3])))
                            if x2 <= x1 or y2 <= y1:
                                continue
                            detections.append(
                                OpenVocabDetection(
                                    xyxy=(x1, y1, x2, y2),
                                    conf=min(1.0, max(0.0, score)),
                                    label=canonical_label,
                                    prompt_index=chunk_start + local_idx,
                                )
                            )
                if use_cuda_bf16:
                    self._last_peak_vram_mb = float(
                        torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
                    )
        except AppError:
            raise
        except Exception as exc:
            if _is_cuda_oom(exc):
                if self._governor is not None:
                    self._governor.record_oom_shedding(exc)
                self.unload()
                raise ov_error("CV_VRAM_002", f"CUDA OOM in GroundingDINO: {exc}") from exc
            raise ov_error("CV_GROUND_002", f"GroundingDINO inference failed: {exc}") from exc

        return detections


class HfZeroShotGrounder:
    """Grounding-DINO-family or OmDet-Turbo checkpoint behind the grounder interface.

    Used by the detector bake-off. Every box is scored against every prompt and labelled with the
    best one, then goes through the same `filter_and_nms_detections` as OWLv2 boxes, so detectors
    differ only in the model. For the DINO family a prompt's score is the largest sigmoid over its
    own text tokens; `GroundingDinoAdapter` instead decodes phrases from a text threshold, which
    stops working at the low thresholds an operating curve needs.
    """

    def __init__(self, model_id: str, *, revision: str, device: str = "cuda:0") -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self._processor: Any = None
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            kwargs: dict[str, Any] = {"revision": self.revision}
            try:
                processor = AutoProcessor.from_pretrained(
                    self.model_id, local_files_only=True, **kwargs
                )
                model = AutoModelForZeroShotObjectDetection.from_pretrained(
                    self.model_id, local_files_only=True, **kwargs
                )
            except OSError:
                processor = AutoProcessor.from_pretrained(self.model_id, **kwargs)
                model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id, **kwargs)
            self._model = model.to(self.device).eval()
            self._processor = processor
        except Exception as exc:
            raise ov_error("CV_GROUND_001", f"Failed to load '{self.model_id}': {exc}") from exc

    def unload(self) -> None:
        self._model = None
        self._processor = None
        gc.collect()

    def _boxes_scores_labels(
        self, image: Any, prompts: Sequence[str], frame_hw: tuple[int, int], floor: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import torch

        h, w = frame_hw
        omdet = str(getattr(self._model.config, "model_type", "")).startswith("omdet")
        if omdet:
            classes = omdet_class_names(prompts)
            inputs = self._processor(images=image, text=[classes], return_tensors="pt")
        else:
            text = " ".join(f"{p.lower()}." for p in prompts)
            inputs = self._processor(images=image, text=text, return_tensors="pt")
        moved = inputs.to(self.device)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = self._model(**moved)
        if omdet:
            result = self._processor.post_process_grounded_object_detection(
                outputs,
                text_labels=[classes],
                target_sizes=[(h, w)],
                threshold=floor,
                nms_threshold=1.0,
            )[0]
            names = result.get("text_labels", result.get("classes", result.get("labels")))
            labels = [classes.index(str(name)) for name in names]
            return (
                result["boxes"].float().cpu().numpy().reshape(-1, 4),
                result["scores"].float().cpu().numpy(),
                np.asarray(labels, dtype=np.int64),
            )

        tokenizer = self._processor.tokenizer
        separator = tokenizer.convert_tokens_to_ids(".")
        special = set(tokenizer.all_special_ids)
        spans: list[tuple[int, int]] = []
        start: int | None = None
        for pos, token in enumerate(moved["input_ids"][0].tolist()):
            if token == separator:
                if start is not None:
                    spans.append((start, pos))
                start = None
            elif token not in special and start is None:
                start = pos
        if len(spans) != len(prompts):
            raise ov_error(
                "CV_GROUND_002",
                f"{len(prompts)} prompts tokenised into {len(spans)} phrases for {self.model_id}",
            )
        probs = outputs.logits[0].float().sigmoid()
        per_prompt = torch.stack([probs[:, a:b].amax(dim=1) for a, b in spans], dim=1)
        scores, labels_t = per_prompt.max(dim=1)
        keep = scores >= floor
        cx, cy, bw, bh = outputs.pred_boxes[0].float()[keep].unbind(-1)
        boxes = torch.stack(
            [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], dim=-1
        )
        return (
            boxes.cpu().numpy(),
            scores[keep].cpu().numpy(),
            labels_t[keep].cpu().numpy(),
        )

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        if not prompts:
            raise ov_error("CV_GROUND_003", "Prompts sequence must contain at least one label")
        self.load()
        from PIL import Image

        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        try:
            boxes, scores, labels = self._boxes_scores_labels(
                image, prompts, (h, w), score_threshold
            )
        except AppError:
            raise
        except Exception as exc:
            raise ov_error("CV_GROUND_002", f"{self.model_id} inference failed: {exc}") from exc

        detections: list[OpenVocabDetection] = []
        for box, score, label in zip(boxes, scores, labels, strict=True):
            x1 = max(0.0, min(float(w), float(box[0])))
            y1 = max(0.0, min(float(h), float(box[1])))
            x2 = max(0.0, min(float(w), float(box[2])))
            y2 = max(0.0, min(float(h), float(box[3])))
            if float(score) < score_threshold or x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                OpenVocabDetection(
                    xyxy=(x1, y1, x2, y2),
                    conf=min(1.0, max(0.0, float(score))),
                    label=prompts[int(label)],
                    prompt_index=int(label),
                )
            )
        return filter_and_nms_detections(detections, (w, h))


OMDET_TURBO_MODEL = "omlab/omdet-turbo-swin-tiny-hf"
OMDET_TURBO_REVISION = "0baefcd002897ce30b1f5e840591fe0e7b99d3fb"
# (OmDet-Turbo score, reported score). The two inner anchors are the OmDet thresholds at which its
# precision on the 50 dev videos equals OWLv2-base's at 0.18 and at 0.30, the two thresholds the
# open-vocabulary pipeline profiles are built around. From docs/benchmarks/infer_bakeoff_dev*.json.
OMDET_TURBO_SCORE_ANCHORS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.361, 0.18),
    (0.585, 0.30),
    (1.0, 1.0),
)


class OmDetTurboGrounder(HfZeroShotGrounder):
    """Opt-in OmDet-Turbo (Swin-T, Apache-2.0) grounder for `HotPathPipeline`.

    Scores are passed through a fixed monotone map onto OWLv2's scale, so `score_threshold` and the
    tracker thresholds of `PipelineConfig.for_open_vocab` keep their meaning. It reports no
    objectness, so objectness recovery does nothing with it. Needs `timm`, which this project does
    not depend on.
    """

    estimated_vram_mb = 800

    def __init__(self, *, device: str = "cuda:0") -> None:
        super().__init__(OMDET_TURBO_MODEL, revision=OMDET_TURBO_REVISION, device=device)
        raw, mapped = zip(*OMDET_TURBO_SCORE_ANCHORS, strict=True)
        self._raw_anchors = np.asarray(raw, dtype=np.float64)
        self._mapped_anchors = np.asarray(mapped, dtype=np.float64)

    def calibrated(self, raw_score: float) -> float:
        return float(np.interp(raw_score, self._raw_anchors, self._mapped_anchors))

    def raw_threshold(self, score_threshold: float) -> float:
        return float(np.interp(score_threshold, self._mapped_anchors, self._raw_anchors))

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        if not math.isfinite(score_threshold) or not 0.0 <= score_threshold <= 1.0:
            raise ov_error(
                "CV_GROUND_003",
                f"score_threshold must be finite in [0.0, 1.0], got {score_threshold!r}",
            )
        detections = super().ground(
            frame_bgr, prompts, score_threshold=self.raw_threshold(score_threshold)
        )
        return [d.model_copy(update={"conf": self.calibrated(d.conf)}) for d in detections]
