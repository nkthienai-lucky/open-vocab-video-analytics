"""Apache-2.0 SmolVLM2-2.2B-Instruct adapter (4-bit NF4, license & privacy gated)."""

from __future__ import annotations

import ast
import gc
import json
import math
import re
import threading
import time
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.errors import ov_error
from ov_analytics.runtime import VramBudgetGovernor
from ov_analytics.schemas import VlmVerificationOutput

DEFAULT_SMOLVLM2_MODEL = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
_JSON_PREFILL = '{"reasoning": "'

_NON_COMMERCIAL_MARKERS: tuple[str, ...] = (
    "qwen2.5-vl",
    "qwen2-vl",
    "qwen-vl",
    "internvl",
    "minicpm-v",
)
_REMOTE_ENDPOINT_MARKERS: tuple[str, ...] = (
    "http://",
    "https://",
    "ws://",
    "wss://",
    "api.openai.com",
    "openai://",
    "anthropic",
    "generativelanguage",
    "vertex",
    "bedrock",
)


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def _is_non_commercial_model(model_id: str) -> bool:
    low = model_id.lower()
    return any(marker in low for marker in _NON_COMMERCIAL_MARKERS)


def _is_remote_endpoint(model_id: str) -> bool:
    low = model_id.strip().lower()
    if any(low.startswith(prefix) for prefix in ("http://", "https://", "ws://", "wss://")):
        return True
    return any(marker in low for marker in _REMOTE_ENDPOINT_MARKERS)


def _is_bitsandbytes_nf4_config(qcfg: Any) -> bool:
    if not isinstance(qcfg, dict) or not bool(qcfg.get("load_in_4bit")):
        return False
    method = str(qcfg.get("quant_method", "bitsandbytes")).strip().lower()
    qtype = str(qcfg.get("bnb_4bit_quant_type", "nf4")).strip().lower()
    return method == "bitsandbytes" and qtype == "nf4"


def _inspect_local_model_dir(model_id: str) -> tuple[bool, bool, bool]:
    """Return `(is_local_dir, is_prequantized_nf4, is_non_commercial_local)` from config.json."""
    model_dir = Path(model_id)
    if not model_dir.is_dir():
        return (False, False, False)
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return (True, False, False)
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return (True, False, False)
    if not isinstance(raw, dict):
        return (True, False, False)

    is_nf4 = _is_bitsandbytes_nf4_config(raw.get("quantization_config"))
    markers: list[str] = []
    for sub in (raw, raw.get("text_config"), raw.get("vision_config")):
        if not isinstance(sub, dict):
            continue
        for key in ("_name_or_path", "model_type"):
            val = sub.get(key)
            if isinstance(val, str):
                markers.append(val)
        archs = sub.get("architectures")
        if isinstance(archs, list):
            markers.extend(str(a) for a in archs)
    is_nc = any(_is_non_commercial_model(m) for m in markers)
    return (True, is_nf4, is_nc)


def _is_prequantized_local_dir(model_id: str) -> bool:
    """Return True if `model_id` is a local directory containing pre-quantized bnb NF4 config."""
    return _inspect_local_model_dir(model_id)[1]


def _require_bool(val: Any, *, code: str, name: str) -> bool:
    if not isinstance(val, bool):
        raise ov_error(code, f"{name} must be bool, got {type(val).__name__}")
    return val


def _extract_first_json_object(raw_text: str) -> str:
    """Locate the first balanced JSON object inside raw VLM output text."""
    text = raw_text.strip()
    start = text.find("{")
    if start < 0:
        raise ov_error("CV_VLM_003", f"No JSON object found in VLM response: {text[:160]!r}")

    depth = 0
    quote_char: str | None = None
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if quote_char is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote_char:
                quote_char = None
            continue
        if ch in ('"', "'"):
            quote_char = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    raise ov_error("CV_VLM_003", f"Unterminated JSON object in VLM response: {text[:160]!r}")


def parse_vlm_verification_json(raw_text: str, *, event_id: str) -> VlmVerificationOutput:
    """Parse strict VlmVerificationOutput from VLM text, ignoring benign extra keys."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ov_error("CV_VLM_003", "VLM returned empty output")
    json_slice = _extract_first_json_object(raw_text)
    try:
        loaded = json.loads(json_slice)
    except json.JSONDecodeError as json_exc:
        try:
            loaded = ast.literal_eval(json_slice)
        except (SyntaxError, ValueError) as py_exc:
            raise ov_error("CV_VLM_003", f"Invalid JSON from VLM: {json_exc}") from py_exc
    if not isinstance(loaded, dict):
        raise ov_error("CV_VLM_003", f"Expected JSON object from VLM, got {type(loaded).__name__}")

    attrs_raw = loaded.get("detected_attributes", ())
    if attrs_raw is None:
        attrs: tuple[str, ...] = ()
    elif isinstance(attrs_raw, (list, tuple)):
        attrs = tuple(str(item).strip() for item in attrs_raw if str(item).strip())
    else:
        raise ov_error(
            "CV_VLM_003",
            f"detected_attributes must be list/tuple, got {type(attrs_raw).__name__}",
        )

    payload: dict[str, Any] = {
        "event_id": event_id,
        "verified": loaded.get("verified"),
        "confidence": loaded.get("confidence"),
        "reasoning": loaded.get("reasoning"),
        "detected_attributes": attrs,
    }
    try:
        return VlmVerificationOutput.model_validate(payload)
    except Exception as exc:
        raise ov_error("CV_VLM_003", f"VlmVerificationOutput schema mismatch: {exc}") from exc


def _validate_and_sample_frames(
    frames_bgr: Sequence[np.ndarray],
    *,
    max_frames: int,
    max_image_size: int,
    motion_diverse: bool = True,
) -> list[np.ndarray]:
    """Validate BGR uint8 frames, motion-diversely subsample, and resize longest edge."""
    if not frames_bgr:
        raise ov_error("CV_VLM_003", "frames_bgr must not be empty")
    n = len(frames_bgr)
    validated_bgr: list[np.ndarray] = []
    for idx, frame in enumerate(frames_bgr):
        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[0] <= 0
            or frame.shape[1] <= 0
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
        ):
            raise ov_error(
                "CV_VLM_003",
                f"Invalid frame[{idx}] (expected HxWx3 uint8)",
            )
        validated_bgr.append(frame)

    if max_frames == 1:
        indices = [n // 2]
    elif n <= max_frames:
        indices = list(range(n))
    elif motion_diverse and max_frames >= 3:
        # Anchor start/end frames, then pick the highest-motion frame inside each interior bucket.
        motion_scores = [0.0] * n
        prev_thumb = cv2.resize(
            cv2.cvtColor(validated_bgr[0], cv2.COLOR_BGR2GRAY),
            (64, 64),
            interpolation=cv2.INTER_AREA,
        )
        for i in range(1, n):
            cur_thumb = cv2.resize(
                cv2.cvtColor(validated_bgr[i], cv2.COLOR_BGR2GRAY),
                (64, 64),
                interpolation=cv2.INTER_AREA,
            )
            motion_scores[i] = float(np.mean(np.abs(cur_thumb.astype(np.float32) - prev_thumb)))
            prev_thumb = cur_thumb
        picked = {0, n - 1}
        slots = max_frames - 2
        for s in range(slots):
            b_start = 1 + (s * (n - 2)) // slots
            b_end = 1 + ((s + 1) * (n - 2)) // slots
            if b_end <= b_start:
                b_end = min(n - 1, b_start + 1)
            best_idx = max(range(b_start, b_end), key=lambda k: (motion_scores[k], -k))
            picked.add(best_idx)
        indices = sorted(picked)
    else:
        indices = sorted({int(round(i * (n - 1) / (max_frames - 1))) for i in range(max_frames)})

    sampled_rgb: list[np.ndarray] = []
    for idx in indices:
        frame = validated_bgr[idx]
        h, w = int(frame.shape[0]), int(frame.shape[1])
        long_edge = max(h, w)
        resized = frame
        if long_edge > max_image_size:
            scale = float(max_image_size) / float(long_edge)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        sampled_rgb.append(rgb)
    return sampled_rgb


def _build_verification_prompt(question: str) -> str:
    return (
        "First describe ONLY what you actually see in these video frames in 'reasoning', "
        "then judge whether the query matches what you see ('verified': true or false).\n"
        "Example (match): "
        '{"reasoning": "The frames show a red bus crossing a bridge.", '
        '"verified": true, "confidence": 0.95, "detected_attributes": ["bus", "bridge"]}\n'
        "Example (mismatch): "
        '{"reasoning": "The frames show an empty office desk, not a cat on a sofa.", '
        '"verified": false, "confidence": 0.95, "detected_attributes": ["desk", "office"]}\n'
        f"Query: {question.strip()}\n"
        "Respond with ONLY one valid double-quoted JSON object:"
    )


_INTERROGATIVE_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:is|isn't|are|aren't|was|wasn't|were|weren't|"
    r"does|doesn't|do|don't|did|didn't|"
    r"has|hasn't|have|haven't|"
    r"could|couldn't|should|shouldn't|would|wouldn't|will|won't|can't)\b"
    r"|can\s+(?:you|we|they|it|there|anyone|someone|people|a|an|the|this|that)\b"
    r")"
)


def _build_vqa_yesno_prompt(question: str) -> str:
    cleaned = question.strip().strip("\"'“”‘’").strip()
    core = cleaned.rstrip("?.! ").strip()
    if not core:
        raise ov_error("CV_VLM_003", "VLM verification question must contain non-punctuation text")
    if _INTERROGATIVE_PREFIX_RE.match(core.lower()) is not None:
        return f"Look at these video frames carefully. {core}? Answer strictly Yes or No."
    return (
        f"Look at these video frames carefully. Does this video show {core}? "
        "Answer strictly Yes or No."
    )


def _extract_yes_no_token_ids(tokenizer: Any) -> tuple[list[int], list[int]]:
    if tokenizer is None or not hasattr(tokenizer, "encode"):
        return [], []
    yes_ids: list[int] = []
    no_ids: list[int] = []
    for text in ("Yes", " Yes", "yes", " yes"):
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if (
            isinstance(encoded, list)
            and len(encoded) == 1
            and isinstance(encoded[0], int)
            and encoded[0] not in yes_ids
        ):
            yes_ids.append(encoded[0])
    for text in ("No", " No", "no", " no"):
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if (
            isinstance(encoded, list)
            and len(encoded) == 1
            and isinstance(encoded[0], int)
            and encoded[0] not in no_ids
        ):
            no_ids.append(encoded[0])
    return yes_ids, no_ids


def _logsumexp_finite(vals: list[float]) -> float:
    if any(not math.isfinite(v) and v != float("-inf") for v in vals):
        return float("nan")
    finite = [v for v in vals if math.isfinite(v)]
    if not finite:
        return float("-inf")
    m = max(finite)
    return m + math.log(sum(math.exp(v - m) for v in finite))


def _parse_yesno_and_logit_prob(
    ans_text: str,
    *,
    event_id: str,
    scores: Any = None,
    tokenizer: Any = None,
    cached_yes_no_ids: tuple[list[int], list[int]] | None = None,
    yes_threshold: float = 0.5,
) -> VlmVerificationOutput:
    """Parse Yes/No answer and calibrate confidence via logsumexp logits when available."""
    cleaned = ans_text.strip() if isinstance(ans_text, str) else ""
    lowered = cleaned.lower()
    lead = re.match(r"^\s*(yes|no)\b", lowered)
    if lead is not None:
        verdict_tok = lead.group(1)
        starts_with_verdict = True
    else:
        all_matches = re.findall(r"\b(yes|no)\b", lowered)
        if not all_matches:
            raise ov_error("CV_VLM_003", f"Expected Yes/No from VLM, got: {cleaned[:120]!r}")
        verdict_tok = all_matches[-1]
        starts_with_verdict = False

    ans_is_yes = verdict_tok == "yes"
    p_yes = 0.85 if ans_is_yes else 0.15

    yes_ids, no_ids = (
        cached_yes_no_ids if cached_yes_no_ids is not None else _extract_yes_no_token_ids(tokenizer)
    )
    calibrated = False
    verified = ans_is_yes
    confidence = 0.85
    if starts_with_verdict and scores and len(scores) > 0 and yes_ids and no_ids:
        step0 = scores[0]
        row = step0[0] if getattr(step0, "ndim", 1) > 1 else step0
        z_yes = _logsumexp_finite([float(row[tid].item()) for tid in yes_ids])
        z_no = _logsumexp_finite([float(row[tid].item()) for tid in no_ids])
        if math.isfinite(z_yes) and math.isfinite(z_no):
            diff = max(-60.0, min(60.0, z_yes - z_no))
            logit_p_yes = 1.0 / (1.0 + math.exp(-diff))
            p_yes = logit_p_yes
            verified = p_yes >= yes_threshold
            p_verdict = p_yes if verified else (1.0 - p_yes)
            confidence = min(0.999, max(0.001, p_verdict))
            calibrated = True
    if not calibrated:
        confidence = 0.85

    label = "Yes" if verified else "No"
    return VlmVerificationOutput(
        event_id=event_id,
        verified=verified,
        confidence=confidence,
        reasoning=f"VLM visual check ({label}, p_yes={p_yes:.3f}): {cleaned[:120] or label}",
        detected_attributes=(),
    )


class SmolVLM2Adapter:
    """Tier 3 async VLM verifier wrapping HuggingFaceTB/SmolVLM2-2.2B-Instruct (Apache-2.0)."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_SMOLVLM2_MODEL,
        device: str = "cuda:0",
        quantization: Literal["nf4_4bit", "bf16", "fp32"] = "nf4_4bit",
        response_format: Literal["vqa_yesno", "json"] = "vqa_yesno",
        estimated_vram_mb: int = 2200,
        max_frames: int = 8,
        max_image_size: int = 384,
        max_new_tokens: int = 112,
        allow_non_commercial_teacher: bool = False,
        privacy_mode: Literal["strict", "relaxed"] = "strict",
        use_remote_api: bool = False,
        governor: VramBudgetGovernor | None = None,
        yes_threshold: float = 0.5,
        motion_diverse_sampling: bool = True,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ov_error("CV_VLM_001", "model_id must be a non-empty string")
        if not isinstance(device, str) or not device.strip():
            raise ov_error("CV_VLM_001", "device must be a non-empty string")
        if quantization not in ("nf4_4bit", "bf16", "fp32"):
            raise ov_error("CV_VLM_001", f"Invalid quantization: {quantization!r}")
        if (
            isinstance(estimated_vram_mb, bool)
            or not isinstance(estimated_vram_mb, int)
            or estimated_vram_mb < 0
        ):
            raise ValueError(
                f"estimated_vram_mb must be non-negative int, got {estimated_vram_mb!r}"
            )
        allow_nc = _require_bool(
            allow_non_commercial_teacher,
            code="CV_VLM_001",
            name="allow_non_commercial_teacher",
        )
        if privacy_mode not in ("strict", "relaxed"):
            raise ov_error("CV_VLM_004", f"Invalid privacy_mode: {privacy_mode!r}")
        if response_format not in ("vqa_yesno", "json"):
            raise ov_error("CV_VLM_003", f"Invalid response_format: {response_format!r}")
        remote_flag = _require_bool(use_remote_api, code="CV_VLM_004", name="use_remote_api")
        if isinstance(max_frames, bool) or max_frames < 1:
            raise ValueError(f"max_frames must be >= 1, got {max_frames!r}")
        if isinstance(max_image_size, bool) or max_image_size < 32:
            raise ValueError(f"max_image_size must be >= 32, got {max_image_size!r}")
        if isinstance(max_new_tokens, bool) or max_new_tokens < 16:
            raise ValueError(f"max_new_tokens must be >= 16, got {max_new_tokens!r}")
        if (
            isinstance(yes_threshold, bool)
            or not isinstance(yes_threshold, (int, float))
            or not math.isfinite(yes_threshold)
            or not (0.0 <= float(yes_threshold) <= 1.0)
        ):
            raise ValueError(f"yes_threshold must be in [0.0, 1.0], got {yes_threshold!r}")

        clean_model_id = model_id.strip()
        if privacy_mode == "strict" and (remote_flag or _is_remote_endpoint(clean_model_id)):
            raise ov_error(
                "CV_VLM_004",
                f"Remote VLM '{clean_model_id}' blocked under PRIVACY_MODE=strict",
            )
        _, _, local_nc = _inspect_local_model_dir(clean_model_id)
        if not allow_nc and (_is_non_commercial_model(clean_model_id) or local_nc):
            raise ov_error(
                "CV_VLM_001",
                f"Non-commercial model '{clean_model_id}' blocked unless "
                "allow_non_commercial_teacher=True",
            )

        self.model_id = clean_model_id
        self.device = device
        self.quantization = quantization
        self.response_format = response_format
        self.estimated_vram_mb = estimated_vram_mb
        self.max_frames = max_frames
        self.max_image_size = max_image_size
        self.max_new_tokens = max_new_tokens
        self.allow_non_commercial_teacher = allow_non_commercial_teacher
        self.privacy_mode = privacy_mode
        self.use_remote_api = use_remote_api
        self._governor = governor
        self.yes_threshold = float(yes_threshold)
        self.motion_diverse_sampling = bool(motion_diverse_sampling)

        self._lock = threading.RLock()
        self._processor: Any = None
        self._model: Any = None
        self._compute_dtype: Any = None
        self._cached_yes_no_ids: tuple[list[int], list[int]] | None = None
        self._uses_quantized_device_map: bool = False
        self._active_quantization: str = quantization
        self._last_peak_vram_mb: float | None = None
        self._last_load_ms: float = 0.0
        self._last_infer_ms: float = 0.0

        if self._governor is not None:
            self._governor.register_shed_handler(
                "vlm",
                self.unload,
                key=f"SmolVLM2Adapter:{id(self)}",
            )

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None and self._processor is not None

    @property
    def last_peak_vram_mb(self) -> float | None:
        return self._last_peak_vram_mb

    @property
    def active_quantization(self) -> str:
        return self._active_quantization

    @property
    def last_load_ms(self) -> float:
        return self._last_load_ms

    @property
    def last_infer_ms(self) -> float:
        return self._last_infer_ms

    def _assert_runtime_gates(self) -> None:
        if self.privacy_mode == "strict" and (
            self.use_remote_api or _is_remote_endpoint(self.model_id)
        ):
            raise ov_error(
                "CV_VLM_004",
                f"Remote VLM '{self.model_id}' blocked under PRIVACY_MODE=strict",
            )
        _, _, local_nc = _inspect_local_model_dir(self.model_id)
        if not self.allow_non_commercial_teacher and (
            _is_non_commercial_model(self.model_id) or local_nc
        ):
            raise ov_error(
                "CV_VLM_001",
                f"Non-commercial model '{self.model_id}' blocked by license gate",
            )

    def load(self) -> None:
        """Lazily load SmolVLM2 processor + model (4-bit NF4 on CUDA, local_files_only first)."""
        with self._lock:
            self._assert_runtime_gates()
            if self._model is not None and self._processor is not None:
                return
            t_load0 = time.perf_counter()
            try:
                import torch
                from transformers import AutoModelForImageTextToText, AutoProcessor

                use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
                target_device = self.device if use_cuda else "cpu"
                compute_dtype = (
                    torch.bfloat16
                    if (use_cuda and self.quantization in ("nf4_4bit", "bf16"))
                    else torch.float32
                )
                self.device = target_device
                self._compute_dtype = compute_dtype

                local_path_like = self.model_id.startswith(("/", "./", "../", "~"))
                is_local_dir, prequantized_local, _ = _inspect_local_model_dir(self.model_id)
                local_source = is_local_dir or local_path_like or Path(self.model_id).exists()
                load_attempts = (True,) if local_source else (True, False)
                last_exc: Exception | None = None
                processor: Any = None
                model: Any = None

                if prequantized_local and (not use_cuda or self.quantization != "nf4_4bit"):
                    raise ov_error(
                        "CV_VLM_001",
                        f"Pre-quantized NF4 directory '{self.model_id}' requires CUDA and "
                        f"quantization='nf4_4bit' (got device={target_device!r}, "
                        f"quantization={self.quantization!r})",
                    )

                quant_cfg: Any = None
                use_bnb = use_cuda and self.quantization == "nf4_4bit"
                if use_bnb and prequantized_local:
                    self._active_quantization = "nf4_4bit"
                elif use_bnb:
                    from transformers import BitsAndBytesConfig

                    quant_cfg = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        llm_int8_skip_modules=["vision_model", "connector"],
                    )
                    self._active_quantization = "nf4_4bit"
                elif not use_cuda or self.quantization == "fp32":
                    self._active_quantization = "fp32"
                else:
                    self._active_quantization = "bf16"

                use_quant_device_map = quant_cfg is not None or (use_bnb and prequantized_local)
                for local_only in load_attempts:
                    try:
                        processor = AutoProcessor.from_pretrained(
                            self.model_id,
                            local_files_only=local_only,
                        )
                        model_kwargs: dict[str, Any] = {
                            "dtype": compute_dtype,
                            "local_files_only": local_only,
                            "attn_implementation": "sdpa",
                        }
                        if quant_cfg is not None:
                            model_kwargs["quantization_config"] = quant_cfg
                            model_kwargs["device_map"] = {"": target_device}
                        elif use_quant_device_map:
                            model_kwargs["device_map"] = {"": target_device}
                        try:
                            model = AutoModelForImageTextToText.from_pretrained(
                                self.model_id,
                                **model_kwargs,
                            )
                        except (TypeError, ValueError):
                            model_kwargs.pop("attn_implementation", None)
                            model = AutoModelForImageTextToText.from_pretrained(
                                self.model_id,
                                **model_kwargs,
                            )
                        if not use_quant_device_map:
                            model = model.to(target_device)
                        model.eval()
                        break
                    except OSError as exc:
                        last_exc = exc

                if model is None or processor is None:
                    assert last_exc is not None
                    raise last_exc

                img_proc = getattr(processor, "image_processor", None)
                if img_proc is not None:
                    if hasattr(img_proc, "do_image_splitting"):
                        img_proc.do_image_splitting = False
                    if hasattr(img_proc, "size") and isinstance(img_proc.size, dict):
                        img_proc.size = {"longest_edge": self.max_image_size}

                self._processor = processor
                self._model = model
                self._cached_yes_no_ids = _extract_yes_no_token_ids(
                    getattr(processor, "tokenizer", None)
                )
                self._uses_quantized_device_map = use_quant_device_map
                self._last_load_ms = (time.perf_counter() - t_load0) * 1000.0
            except AppError:
                raise
            except Exception as exc:
                if _is_cuda_oom(exc):
                    if self._governor is not None:
                        self._governor.record_oom_shedding(exc)
                    self.unload()
                    raise ov_error(
                        "CV_VRAM_002", f"CUDA OOM loading VLM '{self.model_id}': {exc}"
                    ) from exc
                raise ov_error(
                    "CV_VLM_001", f"Failed to load VLM '{self.model_id}': {exc}"
                ) from exc

    def save_prequantized(self, save_dir: Path | str) -> Path:
        """Persist loaded (e.g. pre-quantized NF4) model and processor to local NVMe directory."""
        if not isinstance(save_dir, (str, Path)):
            raise TypeError(f"save_dir must be str or Path, got {type(save_dir).__name__}")
        raw_dir = str(save_dir).strip()
        if not raw_dir or _is_remote_endpoint(raw_dir):
            raise ValueError(f"save_dir must be a non-blank local path, got {save_dir!r}")
        out_dir = Path(raw_dir)
        lease_ctx = (
            self._governor.acquire_tier("vlm", self.estimated_vram_mb)
            if self._governor is not None
            else nullcontext()
        )
        with lease_ctx, self._lock:
            self.load()
            assert self._model is not None and self._processor is not None
            out_dir.mkdir(parents=True, exist_ok=True)
            self._model.save_pretrained(str(out_dir))
            self._processor.save_pretrained(str(out_dir))
            return out_dir

    def unload(self) -> None:
        """Idempotently release VLM model/processor weights and CUDA allocator cache."""
        with self._lock:
            self._model = None
            self._processor = None
            self._compute_dtype = None
            self._cached_yes_no_ids = None
            self._uses_quantized_device_map = False
            self._last_infer_ms = 0.0
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def verify_event(
        self,
        event_id: str,
        frames_bgr: Sequence[np.ndarray],
        question: str,
    ) -> VlmVerificationOutput:
        """Verify an open-vocab video event clip and emit strict VlmVerificationOutput."""
        with self._lock:
            self._last_infer_ms = 0.0
        self._assert_runtime_gates()
        if not isinstance(event_id, str) or not event_id.strip():
            raise ov_error("CV_VLM_003", "event_id must be a non-blank string")
        if not isinstance(question, str) or not question.strip():
            raise ov_error("CV_VLM_003", "question must be a non-blank string")
        clean_event_id = event_id.strip()

        sampled_rgb = _validate_and_sample_frames(
            frames_bgr,
            max_frames=self.max_frames,
            max_image_size=self.max_image_size,
            motion_diverse=self.motion_diverse_sampling,
        )

        lease_ctx = (
            self._governor.acquire_tier("vlm", self.estimated_vram_mb)
            if self._governor is not None
            else nullcontext()
        )
        try:
            with lease_ctx, self._lock:
                self.load()
                t_infer0 = time.perf_counter()
                import torch
                from PIL import Image

                use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
                if use_cuda:
                    torch.cuda.reset_peak_memory_stats(self.device)

                pil_frames = [Image.fromarray(rgb) for rgb in sampled_rgb]
                content: list[dict[str, Any]] = [{"type": "image"} for _ in pil_frames]
                prompt_text = (
                    _build_vqa_yesno_prompt(question)
                    if self.response_format == "vqa_yesno"
                    else _build_verification_prompt(question)
                )
                content.append({"type": "text", "text": prompt_text})
                messages = [{"role": "user", "content": content}]

                text_prompt = self._processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if self.response_format == "json":
                    text_prompt = text_prompt + _JSON_PREFILL

                inputs = self._processor(
                    text=[text_prompt],
                    images=[pil_frames],
                    padding=True,
                    return_tensors="pt",
                )
                target_dtype = self._compute_dtype
                moved_inputs: dict[str, Any] = {}
                for key, val in dict(inputs).items():
                    if hasattr(val, "to"):
                        if torch.is_floating_point(val) and target_dtype is not None:
                            moved_inputs[key] = val.to(self.device, dtype=target_dtype)
                        else:
                            moved_inputs[key] = val.to(self.device)
                    else:
                        moved_inputs[key] = val

                input_ids = moved_inputs.get("input_ids")
                prompt_len = int(input_ids.shape[1]) if input_ids is not None else 0

                with torch.inference_mode():
                    if self.response_format == "vqa_yesno":
                        gen_out = self._model.generate(
                            **moved_inputs,
                            max_new_tokens=2,
                            do_sample=False,
                            return_dict_in_generate=True,
                            output_scores=True,
                        )
                    else:
                        gen_out = self._model.generate(
                            **moved_inputs,
                            max_new_tokens=self.max_new_tokens,
                            do_sample=False,
                        )

                if hasattr(gen_out, "sequences"):
                    seq_tensor = gen_out.sequences
                    gen_scores = getattr(gen_out, "scores", None)
                else:
                    seq_tensor = gen_out
                    gen_scores = None

                if hasattr(seq_tensor, "__getitem__") and prompt_len > 0:
                    trimmed_ids = [out_seq[prompt_len:] for out_seq in seq_tensor]
                else:
                    trimmed_ids = seq_tensor

                decoded = self._processor.batch_decode(
                    trimmed_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                self._last_infer_ms = (time.perf_counter() - t_infer0) * 1000.0
                if use_cuda:
                    self._last_peak_vram_mb = float(
                        torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
                    )

                raw_answer = str(decoded[0]) if decoded else ""
                if self.response_format == "vqa_yesno":
                    return _parse_yesno_and_logit_prob(
                        raw_answer,
                        event_id=clean_event_id,
                        scores=gen_scores,
                        tokenizer=getattr(self._processor, "tokenizer", None),
                        cached_yes_no_ids=self._cached_yes_no_ids,
                        yes_threshold=self.yes_threshold,
                    )
                if raw_answer and not raw_answer.lstrip().startswith(("{", "```")):
                    raw_answer = _JSON_PREFILL + raw_answer
                return parse_vlm_verification_json(raw_answer, event_id=clean_event_id)
        except AppError:
            raise
        except Exception as exc:
            if _is_cuda_oom(exc):
                if self._governor is not None:
                    self._governor.record_oom_shedding(exc)
                self.unload()
                raise ov_error(
                    "CV_VRAM_002", f"CUDA OOM during SmolVLM2 verify_event: {exc}"
                ) from exc
            raise ov_error("CV_VLM_001", f"SmolVLM2 verify_event failed: {exc}") from exc
