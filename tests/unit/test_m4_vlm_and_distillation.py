"""CPU-verifiable unit tests for SmolVLM2Adapter, AsyncVlmWorker, SQLite, and Distillation."""

from __future__ import annotations

import json
import math
import sys
import threading
import types
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.adapters import BaseVideoVlm, SmolVLM2Adapter
from ov_analytics.adapters.smolvlm2 import _build_vqa_yesno_prompt, parse_vlm_verification_json
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline import (
    AsyncVlmWorker,
    DistillationSample,
    DistillationTrainer,
    DistilledEventStudent,
    compute_event_metrics,
    extract_clip_features,
    teacher_output_to_soft_prob,
)
from ov_analytics.runtime.vram_governor import VramBudgetGovernor
from ov_analytics.schemas import VlmVerificationOutput, VramBudgetConfig


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)
        self.moved_dtypes: list[Any] = []
        self.moved_devices: list[str] = []

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._arr.shape)

    @property
    def dtype(self) -> Any:
        return self._arr.dtype

    def to(self, device: str, *, dtype: Any = None) -> _FakeTensor:
        self.moved_devices.append(device)
        if dtype is not None:
            self.moved_dtypes.append(dtype)
        return self

    def __getitem__(self, item: Any) -> Any:
        return self._arr[item]


class _FakeVlmProcessor:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.image_processor = types.SimpleNamespace(
            do_image_splitting=True,
            size={"longest_edge": 1024},
        )

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        self.calls.append({"messages": messages, "tokenize": tokenize})
        return "PROMPT"

    def __call__(
        self,
        *,
        text: list[str],
        images: list[list[Any]],
        padding: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, _FakeTensor]:
        self.calls.append({"text": text, "num_images": len(images[0])})
        return {
            "input_ids": _FakeTensor(np.array([[1, 2, 3]], dtype=np.int64)),
            "pixel_values": _FakeTensor(np.zeros((1, len(images[0]), 3, 16, 16), dtype=np.float32)),
        }

    def batch_decode(
        self,
        trimmed_ids: Any,
        *,
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = False,
    ) -> list[str]:
        return [self._responses.pop(0) if self._responses else ""]


class _FakeVlmModel:
    def __init__(self, *, raise_exc: Exception | None = None) -> None:
        self.raise_exc = raise_exc
        self.generate_calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> np.ndarray:
        if self.raise_exc is not None:
            raise self.raise_exc
        self.generate_calls.append(kwargs)
        return np.array([[1, 2, 3, 9, 10, 11]], dtype=np.int64)


def _install_fake_torch_and_pil(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: False,
        reset_peak_memory_stats=lambda _dev: None,
        max_memory_allocated=lambda _dev: 0,
        empty_cache=lambda: None,
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: nullcontext()  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.is_floating_point = (  # type: ignore[attr-defined]
        lambda obj: bool(getattr(obj, "dtype", None) == np.float32)
    )

    fake_img_mod = types.ModuleType("PIL.Image")
    fake_img_mod.fromarray = lambda arr: arr  # type: ignore[attr-defined]
    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = fake_img_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_img_mod)


def test_smolvlm2_protocol_license_privacy_and_vram_gates() -> None:
    tight_gov = VramBudgetGovernor(VramBudgetConfig(hard_ceiling_mb=2000, vlm_tier_mb=2200))
    adapter = SmolVLM2Adapter(governor=tight_gov)
    assert isinstance(adapter, BaseVideoVlm)
    assert not adapter.is_loaded
    assert adapter.estimated_vram_mb == 2200

    # Non-commercial teacher rejected by default (CV_VLM_001).
    with pytest.raises(AppError) as exc_nc:
        SmolVLM2Adapter(model_id="Qwen/Qwen2.5-VL-3B-Instruct")
    assert exc_nc.value.code_str == "CV_VLM_001"

    # Explicit research override permitted cleanly.
    allowed_nc = SmolVLM2Adapter(
        model_id="Qwen/Qwen2.5-VL-3B-Instruct",
        allow_non_commercial_teacher=True,
    )
    assert "Qwen" in allowed_nc.model_id

    # Invalid quantization / device / estimated_vram_mb rejected cleanly in __init__.
    with pytest.raises(AppError) as exc_q:
        SmolVLM2Adapter(quantization="int8")  # type: ignore[arg-type]
    assert exc_q.value.code_str == "CV_VLM_001"
    with pytest.raises(AppError) as exc_dev:
        SmolVLM2Adapter(device="   ")
    assert exc_dev.value.code_str == "CV_VLM_001"
    with pytest.raises(ValueError):
        SmolVLM2Adapter(estimated_vram_mb=-1)
    with pytest.raises(ValueError):
        SmolVLM2Adapter(estimated_vram_mb=True)  # type: ignore[arg-type]

    # PRIVACY_MODE=strict blocks remote/cloud VLM endpoints (CV_VLM_004).
    with pytest.raises(AppError) as exc_priv:
        SmolVLM2Adapter(model_id="https://api.openai.com/v1/chat", privacy_mode="strict")
    assert exc_priv.value.code_str == "CV_VLM_004"

    with pytest.raises(AppError) as exc_remote_flag:
        SmolVLM2Adapter(use_remote_api=True, privacy_mode="strict")
    assert exc_remote_flag.value.code_str == "CV_VLM_004"

    # VramBudgetGovernor blocks tier "vlm" before weights load (CV_VRAM_001).
    frames = [np.zeros((32, 32, 3), dtype=np.uint8)]
    with pytest.raises(AppError) as exc_vram:
        adapter.verify_event("ev-vram-01", frames, "Is a bicycle jumping?")
    assert exc_vram.value.code_str == "CV_VRAM_001"
    assert not adapter.is_loaded


def test_parse_vlm_verification_json_variants() -> None:
    fenced = """Here is my answer:
```json
{
  "verified": true,
  "confidence": 0.91,
  "reasoning": "A dog leaps over agility hurdles.",
  "detected_attributes": ["dog", "hurdle", "outdoor"],
  "extra_llm_field": "ignored"
}
```"""
    parsed = parse_vlm_verification_json(fenced, event_id="ev-json-1")
    assert parsed.event_id == "ev-json-1"
    assert parsed.verified is True
    assert parsed.confidence == pytest.approx(0.91)
    assert parsed.detected_attributes == ("dog", "hurdle", "outdoor")

    # Single-quoted Python dict fallback supported cleanly for small models.
    single_quoted = (
        "{'verified': False, 'confidence': 0.85, "
        "'reasoning': 'No dog visible', 'detected_attributes': ['car']}"
    )
    parsed_sq = parse_vlm_verification_json(single_quoted, event_id="ev-sq")
    assert parsed_sq.verified is False
    assert parsed_sq.confidence == pytest.approx(0.85)
    assert parsed_sq.detected_attributes == ("car",)

    for bad_raw in (
        "",
        "no json here",
        '{"verified": true, "confidence": 0.9',
        '{"verified": "yes", "confidence": 0.9, "reasoning": "bad bool"}',
        '{"verified": false, "confidence": 1.5, "reasoning": "bad conf"}',
        "[1, 2, 3]",
        "__import__('os').system('echo bad')",
    ):
        with pytest.raises(AppError) as exc:
            parse_vlm_verification_json(bad_raw, event_id="ev-bad")
        assert exc.value.code_str == "CV_VLM_003"


def test_smolvlm2_verify_event_multi_image_shedding_and_oom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_torch_and_pil(monkeypatch)
    gov = VramBudgetGovernor(VramBudgetConfig())  # hard_ceiling_mb=6656
    shed_called = {"count": 0}
    gov.register_shed_handler(
        "mask", lambda: shed_called.__setitem__("count", shed_called["count"] + 1)
    )

    # Simulate hot (1500) + mask (1600) resident -> vlm (3600) forces mask shed (6700 > 6656).
    with gov.acquire_tier("hot", 1500), gov.acquire_tier("mask", 1600):
        pass
    assert gov.resident_mb_for("mask") == 1600

    proc = _FakeVlmProcessor(
        [
            '{"verified": true, "confidence": 0.87, '
            '"reasoning": "person riding bmx", "detected_attributes": ["bmx"]}'
        ]
    )
    model = _FakeVlmModel()
    adapter = SmolVLM2Adapter(
        device="cpu",
        response_format="json",
        estimated_vram_mb=3600,
        max_frames=4,
        max_image_size=64,
        governor=gov,
    )
    adapter._processor = proc
    adapter._model = model
    adapter._compute_dtype = "bfloat16"

    # 10 oversized frames subsampled cleanly to 4, resized <= 64, 4 image placeholders emitted.
    frames = [np.full((128, 96, 3), i * 10, dtype=np.uint8) for i in range(10)]
    out = adapter.verify_event("ev-1", frames, "A cyclist rides a BMX bike.")
    assert out.verified is True
    assert out.confidence == pytest.approx(0.87)
    assert shed_called["count"] == 1
    assert gov.resident_mb_for("mask") == 0
    assert proc.calls[1]["num_images"] == 4
    msg_content = proc.calls[0]["messages"][0]["content"]
    assert sum(1 for item in msg_content if item.get("type") == "image") == 4

    # Assistant prefill continuation (model generates remainder after '{"reasoning": "')
    prefill_proc = _FakeVlmProcessor(
        ['empty road", "verified": false, "confidence": 0.89, "detected_attributes": []}']
    )
    adapter._processor = prefill_proc
    prefill_out = adapter.verify_event("ev-prefill", frames[:2], "A dog walking.")
    assert prefill_proc.calls[1]["text"][0].endswith('{"reasoning": "')
    assert prefill_out.verified is False
    assert prefill_out.confidence == pytest.approx(0.89)
    assert prefill_out.reasoning == "empty road"

    # VQA Yes/No mode with binary softmax logit calibration + non-Yes/No error check.
    class _FakeTokenizer:
        @staticmethod
        def encode(text: str, *, add_special_tokens: bool = False) -> list[int]:
            mapping = {
                "Yes": [1],
                " Yes": [2],
                "yes": [1],
                " yes": [2],
                "No": [3],
                " No": [4],
                "no": [3],
                " no": [4],
            }
            return mapping.get(text, [0])

    class _FakeLogitModel:
        def __init__(self, scores_vec: np.ndarray, out_seq: np.ndarray) -> None:
            self._scores_vec = scores_vec
            self._out_seq = out_seq

        def generate(self, **kwargs: Any) -> Any:
            return types.SimpleNamespace(
                sequences=self._out_seq,
                scores=(np.array([self._scores_vec], dtype=np.float32),),
            )

    yn_proc = _FakeVlmProcessor(["Yes.", "No.", "Maybe unclear."])
    yn_proc.tokenizer = _FakeTokenizer()  # type: ignore[attr-defined]
    yn_adapter = SmolVLM2Adapter(device="cpu", response_format="vqa_yesno")
    yn_adapter._processor = yn_proc
    yn_adapter._model = _FakeLogitModel(
        np.array([0.0, 4.0, 2.0, 1.0, 0.5], dtype=np.float32),
        np.array([[1, 2, 3, 1]], dtype=np.int64),
    )
    yn_yes = yn_adapter.verify_event("ev-yn-1", frames[:2], "bicycles outdoors")
    assert yn_yes.verified is True
    z_yes_1 = math.log(math.exp(4.0) + math.exp(2.0))
    z_no_1 = math.log(math.exp(1.0) + math.exp(0.5))
    assert yn_yes.confidence == pytest.approx(1.0 / (1.0 + math.exp(-(z_yes_1 - z_no_1))), rel=1e-4)

    yn_adapter._model = _FakeLogitModel(
        np.array([0.0, 0.5, 0.2, 3.5, 1.0], dtype=np.float32),
        np.array([[1, 2, 3, 3]], dtype=np.int64),
    )
    yn_no = yn_adapter.verify_event("ev-yn-2", frames[:2], "swan on water")
    assert yn_no.verified is False
    z_yes_2 = math.log(math.exp(0.5) + math.exp(0.2))
    z_no_2 = math.log(math.exp(3.5) + math.exp(1.0))
    assert yn_no.confidence == pytest.approx(1.0 / (1.0 + math.exp(-(z_no_2 - z_yes_2))), rel=1e-4)

    with pytest.raises(AppError) as exc_bad_yn:
        yn_adapter.verify_event("ev-yn-3", frames[:2], "something")
    assert exc_bad_yn.value.code_str == "CV_VLM_003"

    # max_frames == 1 on multi-frame clips must not ZeroDivisionError.
    one_frame_adapter = SmolVLM2Adapter(device="cpu", response_format="vqa_yesno", max_frames=1)
    one_frame_proc = _FakeVlmProcessor(["Yes."])
    one_frame_adapter._processor = one_frame_proc
    one_frame_adapter._model = _FakeVlmModel()
    one_frame_out = one_frame_adapter.verify_event("ev-1f", frames[:4], "bicycles")
    assert one_frame_out.verified is True
    assert one_frame_proc.calls[1]["num_images"] == 1

    # NaN logits & non-leading prefix text fall back cleanly to decoded verdict.
    nan_proc = _FakeVlmProcessor(["No.", "Answer: No"])
    nan_proc.tokenizer = _FakeTokenizer()  # type: ignore[attr-defined]
    yn_adapter._processor = nan_proc
    yn_adapter._model = _FakeLogitModel(
        np.array([0.0, float("nan"), 1.0, 2.0, 0.5], dtype=np.float32),
        np.array([[1, 2, 3, 3]], dtype=np.int64),
    )
    nan_no = yn_adapter.verify_event("ev-nan", frames[:2], "cat")
    assert nan_no.verified is False
    assert nan_no.confidence == pytest.approx(0.85)

    yn_adapter._model = _FakeLogitModel(
        np.array([0.0, 9.0, 9.0, 0.1, 0.1], dtype=np.float32),
        np.array([[1, 2, 3, 3]], dtype=np.int64),
    )
    prefix_no = yn_adapter.verify_event("ev-prefix", frames[:2], "cat")
    assert prefix_no.verified is False
    assert prefix_no.confidence == pytest.approx(0.85)

    # Fenced JSON under _JSON_PREFILL must not get double-prefixed with '{"reasoning": "'.
    fence_proc = _FakeVlmProcessor(
        [
            '```json\n{"verified": true, "confidence": 0.9, '
            '"reasoning": "fenced", "detected_attributes": []}\n```'
        ]
    )
    adapter._processor = fence_proc
    adapter._model = _FakeVlmModel()
    fence_out = adapter.verify_event("ev-fence", frames[:2], "fenced")
    assert fence_out.verified is True and fence_out.reasoning == "fenced"

    # CUDA OOM triggers record_oom_shedding -> SHEDDING + CV_VRAM_002.
    adapter._model = _FakeVlmModel(raise_exc=RuntimeError("CUDA out of memory during generate"))
    with pytest.raises(AppError) as exc_oom:
        adapter.verify_event("ev-oom", frames[:2], "test")
    assert exc_oom.value.code_str == "CV_VRAM_002"
    assert gov.state == "SHEDDING"
    assert not adapter.is_loaded


def test_async_vlm_worker_sqlite_roundtrip_backpressure_and_stop(tmp_path: Path) -> None:
    started = threading.Event()
    gate = threading.Event()

    class _SlowVlm:
        def verify_event(
            self,
            event_id: str,
            frames_bgr: Any,
            question: str,
        ) -> VlmVerificationOutput:
            started.set()
            gate.wait(timeout=2.0)
            return VlmVerificationOutput(
                event_id=event_id,
                verified=True,
                confidence=0.88,
                reasoning=f"Confirmed: {question}",
                detected_attributes=("confirmed",),
            )

    idx = SemanticVideoIndex(tmp_path / "vlm.db", embedding_dim=768, gallery_backend="python")
    worker = AsyncVlmWorker(_SlowVlm(), index=idx, max_queue_size=1, created_ts_fn=lambda: 12345)

    frames = [np.zeros((24, 24, 3), dtype=np.uint8)]
    with pytest.raises(AppError) as exc_stopped:
        worker.submit("ev-before-start", frames, "question?")
    assert exc_stopped.value.code_str == "CV_VLM_002"

    worker.start()
    try:
        # 1st task picked up by worker (blocks on gate), 2nd occupies queue(maxsize=1), 3rd drops!
        f1 = worker.submit("ev-1", frames, "q1")
        assert started.wait(timeout=1.0)
        f2 = worker.submit("ev-2", frames, "q2")
        with pytest.raises(AppError) as exc_full:
            worker.submit("ev-3", frames, "q3")
        assert exc_full.value.code_str == "CV_VLM_002"
        assert worker.dropped_count == 1

        gate.set()
        r1 = f1.result(timeout=2.0)
        r2 = f2.result(timeout=2.0)
        assert r1.verified is True and r2.event_id == "ev-2"
        assert worker.completed_count == 2
        assert idx.vlm_verification_count() == 2

        fetched = idx.get_vlm_verification("ev-1")
        assert fetched is not None
        assert fetched.verified is True
        assert isinstance(fetched.verified, bool)
        assert fetched.detected_attributes == ("confirmed",)
        assert idx.get_vlm_verification("missing") is None

        # Corrupted SQLite rows fail cleanly with CV_VLM_003.
        with idx._lock, idx._db.transaction():
            idx._db.execute(
                "INSERT INTO vlm_verifications "
                "(event_id, verified, confidence, reasoning, attrs_json, created_ts_ms) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("ev-corrupt-ver", 2, 0.9, "bad", "[]", 1),
            )
            idx._db.execute(
                "INSERT INTO vlm_verifications "
                "(event_id, verified, confidence, reasoning, attrs_json, created_ts_ms) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("ev-corrupt-attrs", 1, 0.9, "bad", "{not json", 1),
            )
        with pytest.raises(AppError) as exc_cv1:
            idx.get_vlm_verification("ev-corrupt-ver")
        assert exc_cv1.value.code_str == "CV_VLM_003"
        with pytest.raises(AppError) as exc_cv2:
            idx.get_vlm_verification("ev-corrupt-attrs")
        assert exc_cv2.value.code_str == "CV_VLM_003"
    finally:
        worker.stop()
        idx.close()


def test_async_vlm_worker_stop_fails_unstarted_futures_and_retries_vram() -> None:
    started = threading.Event()
    blocker = threading.Event()

    class _BlockingVlm:
        def verify_event(
            self,
            event_id: str,
            frames_bgr: Any,
            question: str,
        ) -> VlmVerificationOutput:
            started.set()
            blocker.wait(timeout=5.0)
            return VlmVerificationOutput(
                event_id=event_id,
                verified=False,
                confidence=0.9,
                reasoning="done",
            )

    worker = AsyncVlmWorker(_BlockingVlm(), max_queue_size=2)
    frames = [np.zeros((16, 16, 3), dtype=np.uint8)]
    worker.start()
    f1 = worker.submit("ev-run", frames, "q1")
    assert started.wait(timeout=1.0)
    f2 = worker.submit("ev-queued", frames, "q2")

    worker.stop(timeout_sec=0.05)
    with pytest.raises(AppError) as exc_leftover:
        f2.result(timeout=1.0)
    assert exc_leftover.value.code_str == "CV_VLM_002"
    # Restart while old thread is still alive must fail cleanly instead of double-spawning.
    with pytest.raises(AppError) as exc_alive:
        worker.start()
    assert exc_alive.value.code_str == "CV_VLM_002"

    blocker.set()
    f1.result(timeout=2.0)

    # CV_VRAM_001 transient retry succeeds on 2nd attempt.
    attempts = {"n": 0}

    class _FlakyVramVlm:
        def verify_event(
            self,
            event_id: str,
            frames_bgr: Any,
            question: str,
        ) -> VlmVerificationOutput:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise AppError("CV_VRAM_001", "Transient VRAM hold")
            return VlmVerificationOutput(
                event_id=event_id,
                verified=True,
                confidence=0.9,
                reasoning="recovered",
            )

    with AsyncVlmWorker(
        _FlakyVramVlm(),
        vram_retry_attempts=1,
        vram_retry_delay_sec=0.0,
    ) as retry_worker:
        res = retry_worker.submit("ev-retry", frames, "q").result(timeout=2.0)
        assert res.verified is True and attempts["n"] == 2


def test_smolvlm2_load_fallback_and_load_oom(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_torch_and_pil(monkeypatch)
    seen_local_only: list[bool] = []

    class _LoadedModel:
        def to(self, _dev: str) -> _LoadedModel:
            return self

        def eval(self) -> None:
            return None

    class _FakeAutoProc:
        @staticmethod
        def from_pretrained(_mid: str, *, local_files_only: bool = False) -> Any:
            seen_local_only.append(local_files_only)
            if local_files_only:
                raise OSError("not in cache")
            return _FakeVlmProcessor(["Yes."])

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(_mid: str, **_kwargs: Any) -> _LoadedModel:
            return _LoadedModel()

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoProcessor = _FakeAutoProc  # type: ignore[attr-defined]
    fake_tf.AutoModelForImageTextToText = _FakeAutoModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    adapter = SmolVLM2Adapter(device="cpu", quantization="fp32")
    adapter.load()
    assert seen_local_only == [True, False]
    assert adapter.active_quantization == "fp32"
    assert adapter._processor.image_processor.do_image_splitting is False

    # Load-time CUDA OOM emits CV_VRAM_002 + SHEDDING.
    class _OomAutoModel:
        @staticmethod
        def from_pretrained(_mid: str, **_kwargs: Any) -> Any:
            raise RuntimeError("CUDA out of memory while loading weights")

    fake_tf.AutoModelForImageTextToText = _OomAutoModel  # type: ignore[attr-defined]
    gov = VramBudgetGovernor(VramBudgetConfig())
    oom_adapter = SmolVLM2Adapter(device="cpu", governor=gov)
    with pytest.raises(AppError) as exc_oom:
        oom_adapter.load()
    assert exc_oom.value.code_str == "CV_VRAM_002"
    assert gov.state == "SHEDDING"


def test_distillation_trainer_student_save_load_and_metrics(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    q = np.zeros(64, dtype=np.float64)
    q[0] = 1.0

    samples: list[DistillationSample] = []
    for i in range(16):
        is_pos = i % 2 == 0
        f_embs = rng.normal(0.0, 0.05, size=(6, 64))
        f_embs[:, 0] += 0.9 if is_pos else -0.4
        teacher = VlmVerificationOutput(
            event_id=f"tr-{i}",
            verified=is_pos,
            confidence=0.92 if is_pos else 0.90,
            reasoning="synthetic",
        )
        samples.append(
            DistillationSample(
                event_id=f"tr-{i}",
                frame_embs=f_embs,
                query_emb=q,
                teacher_output=teacher,
            )
        )

    assert teacher_output_to_soft_prob(samples[0].teacher_output) == pytest.approx(0.92)
    assert teacher_output_to_soft_prob(samples[1].teacher_output) == pytest.approx(0.10)

    trainer = DistillationTrainer(l2_reg=1e-2, logit_scale=10.0, logit_bias=-2.0)
    student = trainer.fit(samples)

    y_true = [s.teacher_output.verified for s in samples]
    y_pred = [student.predict(s.frame_embs, s.query_emb) for s in samples]
    metrics = compute_event_metrics(y_true, y_pred)
    assert metrics.event_f1 >= 0.95
    assert metrics.false_alarm_rate == 0.0

    model_path = tmp_path / "student.json"
    student.save(model_path)
    loaded = DistilledEventStudent.load(model_path)
    for s in samples[:4]:
        p1 = student.predict_proba(s.frame_embs, s.query_emb)
        p2 = loaded.predict_proba(s.frame_embs, s.query_emb)
        assert abs(p1 - p2) <= 1e-6

    # Single-frame feature extraction yields std == 0 without NaN.
    feat_one = extract_clip_features(
        samples[0].frame_embs[:1],
        q,
        logit_scale=10.0,
        logit_bias=-2.0,
    )
    assert feat_one.shape == (6,)
    assert math.isclose(float(feat_one[3]), 0.0)
    assert np.all(np.isfinite(feat_one))

    # Version / feature_dim / NaN guards on DistilledEventStudent.
    bad_payload = json.loads(model_path.read_text())
    bad_payload["version"] = 99
    bad_path = tmp_path / "bad_student.json"
    bad_path.write_text(json.dumps(bad_payload))
    with pytest.raises(ValueError, match="version"):
        DistilledEventStudent.load(bad_path)

    with pytest.raises(ValueError, match="finite"):
        DistilledEventStudent(
            weights=np.full(6, float("nan")),
            bias=0.0,
            feature_mean=np.zeros(6),
            feature_std=np.ones(6),
            threshold=0.5,
            logit_scale=10.0,
            logit_bias=-2.0,
        )

    # Single-class & zero-variance feature fit must remain finite without throwing.
    single_cls = [
        DistillationSample(
            event_id=f"sc-{i}",
            frame_embs=np.ones((2, 64), dtype=np.float64),
            query_emb=q,
            teacher_output=VlmVerificationOutput(
                event_id=f"sc-{i}",
                verified=True,
                confidence=0.9,
                reasoning="same",
            ),
        )
        for i in range(4)
    ]
    sc_student = trainer.fit(single_cls)
    assert math.isfinite(sc_student.predict_proba(single_cls[0].frame_embs, q))

    # Zero-denominator event metric edge cases.
    all_tn = compute_event_metrics([False, False], [False, False])
    assert all_tn.event_f1 == 1.0 and all_tn.false_alarm_rate == 0.0
    all_fp = compute_event_metrics([False, False], [True, False])
    assert all_fp.event_f1 == 0.0 and all_fp.false_alarm_rate == 0.5


def test_vqa_yesno_prompt_handles_interrogatives_and_noun_phrases() -> None:
    for q in (
        "Is a person performing sports in this clip?",
        '"Isn\'t a cow standing on the road?"',
        "Doesn't the car turn left?",
        "Should we alert operators?",
        "Can a person enter the gate?",
    ):
        prompt = _build_vqa_yesno_prompt(q)
        assert "Does this video show" not in prompt, f"Unexpected prefix doubling for {q}: {prompt}"

    for noun_q in (
        "a brown bear walking outdoors",
        "can of soda",
        "can on a table",
    ):
        prompt = _build_vqa_yesno_prompt(noun_q)
        assert f"Does this video show {noun_q}?" in prompt

    with pytest.raises(AppError) as exc_empty:
        _build_vqa_yesno_prompt("???")
    assert exc_empty.value.code_str == "CV_VLM_003"
