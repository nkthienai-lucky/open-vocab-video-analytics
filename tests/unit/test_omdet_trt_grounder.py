"""OmDet-Turbo on TensorRT: prompts, score map, chunking, thread safety, governor, fallbacks.

Nothing here needs a GPU, `timm`, TensorRT or the weights: the engine call is replaced.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cv_edge_sdk.inference.runner import sha256_file
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.adapters import Owlv2Adapter, create_open_vocab_grounder, omdet_trt
from ov_analytics.adapters.grounding_dino import (
    OMDET_TURBO_MODEL,
    OMDET_TURBO_REVISION,
    OMDET_TURBO_SCORE_ANCHORS,
)
from ov_analytics.adapters.omdet_trt import (
    MAX_LABELS,
    OmdetTurboTrtGrounder,
    calibrated_score,
    engine_fingerprint_problem,
    omdet_trt_unavailable_reason,
    raw_threshold,
    split_labels,
)
from ov_analytics.adapters.protocols import BaseOpenVocabGrounder
from ov_analytics.errors import ov_error
from ov_analytics.schemas import OpenVocabDetection, PipelineConfig

FRAME = np.zeros((48, 64, 3), dtype=np.uint8)


@pytest.mark.parametrize("n", [1, 2, 63, 64, 65, 100, 128, 129, 500])
def test_chunks_cover_every_label_once_and_respect_the_cap(n: int) -> None:
    ranges = split_labels(n)
    assert ranges[0][0] == 0
    assert ranges[-1][1] == n
    assert all(b[0] == a[1] for a, b in zip(ranges, ranges[1:], strict=False))
    sizes = [stop - start for start, stop in ranges]
    assert max(sizes) <= MAX_LABELS
    assert max(sizes) - min(sizes) <= 1
    assert len(ranges) == -(-n // MAX_LABELS)


def test_no_labels_no_chunks() -> None:
    assert split_labels(0) == []


@pytest.mark.parametrize(("raw", "reported"), OMDET_TURBO_SCORE_ANCHORS)
def test_the_score_map_is_the_shared_one(raw: float, reported: float) -> None:
    assert calibrated_score(raw) == pytest.approx(reported)
    assert raw_threshold(reported) == pytest.approx(raw)


def test_detection_schema_carries_the_raw_score_and_defaults_to_none() -> None:
    plain = OpenVocabDetection(xyxy=(0, 0, 9, 9), conf=0.5, label="dog", prompt_index=0)
    assert plain.raw_conf is None
    with_raw = OpenVocabDetection(
        xyxy=(0, 0, 9, 9), conf=0.3, label="dog", prompt_index=0, raw_conf=0.585
    )
    assert OpenVocabDetection(**with_raw.model_dump()).raw_conf == 0.585
    with pytest.raises(ValueError, match="raw_conf"):
        OpenVocabDetection(xyxy=(0, 0, 9, 9), conf=0.3, label="dog", prompt_index=0, raw_conf=1.5)


def test_it_is_a_grounder() -> None:
    assert isinstance(OmdetTurboTrtGrounder(), BaseOpenVocabGrounder)


# -- the grounder with the engine call replaced -------------------------------------------------


class _Governor:
    def __init__(self) -> None:
        self.shed: list[tuple[str, str]] = []
        self.leases: list[tuple[str, int | None]] = []

    def register_shed_handler(self, tier: str, handler: Any, *, key: str) -> None:
        self.shed.append((tier, key))
        self.handler = handler

    @contextmanager
    def acquire_tier(self, tier: str, estimated_mb: int | None = None) -> Iterator[None]:
        self.leases.append((tier, estimated_mb))
        yield

    def record_oom_shedding(self, _exc: BaseException) -> None:
        self.oom = True


def _stubbed(
    monkeypatch: pytest.MonkeyPatch,
    *,
    hits: dict[int, list[tuple[float, int, tuple[float, float, float, float]]]] | None = None,
    **kwargs: Any,
) -> tuple[OmdetTurboTrtGrounder, list[list[str]]]:
    """A grounder whose engine call reports `hits[chunk_index]` as (score, label, cxcywh)."""
    grounder = OmdetTurboTrtGrounder(**kwargs)
    seen: list[list[str]] = []

    def fake_chunk(_self: Any, _frame: Any, names: Sequence[str]) -> Any:
        seen.append(list(names))
        rows = (hits or {}).get(len(seen) - 1, [])
        scores = np.array([r[0] for r in rows], dtype=np.float32)
        labels = np.array([r[1] for r in rows], dtype=np.int64)
        boxes = np.array([r[2] for r in rows], dtype=np.float32).reshape(-1, 4)
        return scores, labels, boxes

    monkeypatch.setattr(OmdetTurboTrtGrounder, "_ground_chunk", fake_chunk)
    monkeypatch.setattr(OmdetTurboTrtGrounder, "load", lambda _self: None)
    return grounder, seen


def test_the_text_tower_gets_bare_names_and_labels_keep_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grounder, seen = _stubbed(monkeypatch, hits={0: [(0.9, 1, (0.5, 0.5, 0.4, 0.4))]})
    out = grounder.ground(FRAME, ["a person", "an old dog", "The car"], score_threshold=0.18)
    assert seen == [["person", "old dog", "car"]]
    assert [(d.label, d.prompt_index) for d in out] == [("an old dog", 1)]


def test_conf_is_on_the_reported_scale_and_the_raw_score_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = OMDET_TURBO_SCORE_ANCHORS[2][0]
    grounder, _ = _stubbed(monkeypatch, hits={0: [(raw, 0, (0.5, 0.5, 0.4, 0.4))]})
    (det,) = grounder.ground(FRAME, ["dog"], score_threshold=0.18)
    assert det.conf == pytest.approx(0.30)
    assert det.raw_conf == pytest.approx(raw)
    assert det.objectness is None
    x1, y1, x2, y2 = det.xyxy
    assert (x1, y1, x2, y2) == pytest.approx((64 * 0.3, 48 * 0.3, 64 * 0.7, 48 * 0.7))


def test_scores_at_or_below_the_threshold_are_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    t18 = OMDET_TURBO_SCORE_ANCHORS[1][0]
    hits = {0: [(t18 - 0.01, 0, (0.5, 0.5, 0.4, 0.4)), (t18 + 0.01, 0, (0.2, 0.2, 0.2, 0.2))]}
    grounder, _ = _stubbed(monkeypatch, hits=hits)
    out = grounder.ground(FRAME, ["dog"], score_threshold=0.18)
    assert [round(d.raw_conf or 0.0, 3) for d in out] == [round(t18 + 0.01, 3)]


def test_a_large_prompt_set_is_split_over_several_engine_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts = [f"a class{i}" for i in range(130)]
    hits = {
        0: [(0.9, 0, (0.3, 0.3, 0.2, 0.2))],
        1: [(0.9, 0, (0.7, 0.7, 0.2, 0.2))],
        2: [(0.9, 42, (0.5, 0.5, 0.5, 0.5))],
    }
    grounder, seen = _stubbed(monkeypatch, hits=hits)
    out = grounder.ground(FRAME, prompts, score_threshold=0.18)
    assert [len(chunk) for chunk in seen] == [44, 43, 43]
    assert sum(seen, []) == [f"class{i}" for i in range(130)]
    # label indices are local to a chunk; the detection reports the index into `prompts`
    assert sorted(d.prompt_index for d in out) == [0, 44, 87 + 42]
    assert all(d.label == prompts[d.prompt_index] for d in out)


@pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan")])
def test_bad_thresholds_are_rejected_before_any_work(
    monkeypatch: pytest.MonkeyPatch, bad: float
) -> None:
    grounder, seen = _stubbed(monkeypatch)
    with pytest.raises(AppError, match="score_threshold"):
        grounder.ground(FRAME, ["dog"], score_threshold=bad)
    assert seen == []


def test_bad_prompts_and_frames_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    grounder, seen = _stubbed(monkeypatch)
    with pytest.raises(AppError, match="at least one label"):
        grounder.ground(FRAME, [])
    with pytest.raises(AppError, match="empty after removing the article"):
        grounder.ground(FRAME, ["   "])
    with pytest.raises(AppError, match="uint8"):
        grounder.ground(FRAME.astype(np.float32), ["dog"])
    assert seen == []


def test_calls_from_several_threads_never_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    grounder = OmdetTurboTrtGrounder()
    monkeypatch.setattr(OmdetTurboTrtGrounder, "load", lambda _self: None)
    inside = 0
    peak = 0
    guard = threading.Lock()

    def slow_chunk(_self: Any, _frame: Any, names: Sequence[str]) -> Any:
        nonlocal inside, peak
        with guard:
            inside += 1
            peak = max(peak, inside)
        time.sleep(0.01)
        with guard:
            inside -= 1
        return np.zeros(0, np.float32), np.zeros(0, np.int64), np.zeros((0, 4), np.float32)

    monkeypatch.setattr(OmdetTurboTrtGrounder, "_ground_chunk", slow_chunk)
    threads = [
        threading.Thread(target=lambda: [grounder.ground(FRAME, ["dog"]) for _ in range(5)])
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak == 1


def test_governor_gets_a_hot_lease_per_call_and_a_shed_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gov = _Governor()
    grounder, _ = _stubbed(monkeypatch, governor=gov, estimated_vram_mb=777)
    assert [tier for tier, _key in gov.shed] == ["hot"]
    grounder.ground(FRAME, ["dog"])
    grounder.ground(FRAME, ["dog"])
    assert gov.leases == [("hot", 777), ("hot", 777)]
    # shedding the tier unloads the grounder
    gov.handler()
    assert not grounder.is_loaded


def test_cuda_out_of_memory_is_reported_to_the_governor(monkeypatch: pytest.MonkeyPatch) -> None:
    gov = _Governor()
    grounder = OmdetTurboTrtGrounder(governor=gov)
    monkeypatch.setattr(OmdetTurboTrtGrounder, "load", lambda _self: None)

    def boom(_self: Any, _frame: Any, _names: Sequence[str]) -> Any:
        raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")

    monkeypatch.setattr(OmdetTurboTrtGrounder, "_ground_chunk", boom)
    with pytest.raises(AppError) as info:
        grounder.ground(FRAME, ["dog"])
    assert info.value.code_str == "CV_VRAM_002"
    assert getattr(gov, "oom", False)


def test_bad_chunk_size_is_rejected() -> None:
    for bad in (0, MAX_LABELS + 1, True, 1.5):
        with pytest.raises(ValueError, match="max_labels_per_call"):
            OmdetTurboTrtGrounder(max_labels_per_call=bad)  # type: ignore[arg-type]


# -- availability and fallback -------------------------------------------------------------------


def _fake_engine(tmp_path: Path, **meta_overrides: Any) -> Path:
    engine = tmp_path / "omdet.engine"
    engine.write_bytes(b"not a real engine")
    meta: dict[str, Any] = {
        "schema_version": 1,
        "model_id": OMDET_TURBO_MODEL,
        "model_revision": OMDET_TURBO_REVISION,
        "max_labels": MAX_LABELS,
        "engine_sha256": sha256_file(engine),
        "trt_version": "0",
        "sm_capability": "sm_00",
    }
    meta.update(meta_overrides)
    engine.with_name(engine.name + ".meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return engine


def test_a_missing_engine_is_a_one_line_reason(tmp_path: Path) -> None:
    reason = engine_fingerprint_problem(tmp_path / "nope.engine")
    assert reason is not None
    assert "does not exist" in reason
    assert "\n" not in reason


def test_a_missing_sidecar_is_refused(tmp_path: Path) -> None:
    engine = tmp_path / "e.engine"
    engine.write_bytes(b"x")
    reason = engine_fingerprint_problem(engine)
    assert reason is not None
    assert "sidecar" in reason


def test_changed_engine_bytes_are_refused(tmp_path: Path) -> None:
    engine = _fake_engine(tmp_path)
    engine.write_bytes(b"tampered")
    reason = engine_fingerprint_problem(engine)
    assert reason is not None
    assert "SHA-256" in reason


def test_an_engine_from_other_weights_is_refused(tmp_path: Path) -> None:
    engine = _fake_engine(tmp_path, model_revision="0" * 40)
    reason = engine_fingerprint_problem(engine)
    assert reason is not None
    assert "other weights" in reason


def test_an_engine_with_a_smaller_label_profile_is_refused(tmp_path: Path) -> None:
    engine = _fake_engine(tmp_path, max_labels=25)
    reason = engine_fingerprint_problem(engine)
    assert reason is not None
    assert "fewer than" in reason


def test_missing_timm_is_the_first_reason(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(omdet_trt, "omdet_missing_dependency", lambda: "needs timm")
    assert omdet_trt_unavailable_reason(tmp_path / "x.engine") == "needs timm"


def test_missing_tensorrt_is_a_reason(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(omdet_trt, "omdet_missing_dependency", lambda: None)
    real = omdet_trt.importlib.util.find_spec
    monkeypatch.setattr(
        omdet_trt.importlib.util,
        "find_spec",
        lambda name, *a, **k: None if name == "tensorrt" else real(name, *a, **k),
    )
    reason = omdet_trt_unavailable_reason(tmp_path / "x.engine")
    assert reason is not None
    assert "tensorrt" in reason


def test_missing_engine_and_missing_weights_are_reasons_in_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    torch = pytest.importorskip("torch")

    monkeypatch.setattr(omdet_trt, "omdet_missing_dependency", lambda: None)
    monkeypatch.setattr(omdet_trt.importlib.util, "find_spec", lambda *_a, **_k: object())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    reason = omdet_trt_unavailable_reason(tmp_path / "x.engine")
    assert reason is not None
    assert "does not exist" in reason
    monkeypatch.setattr(omdet_trt, "engine_fingerprint_problem", lambda *_a, **_k: None)
    monkeypatch.setattr(omdet_trt, "omdet_unavailable_reason", lambda **_k: "weights missing")
    assert omdet_trt_unavailable_reason(tmp_path / "x.engine") == "weights missing"
    assert omdet_trt_unavailable_reason(tmp_path / "x.engine", check_weights=False) is None


def _one_warning_line(capsys: pytest.CaptureFixture[str]) -> str:
    captured = capsys.readouterr()
    lines = [ln for ln in (captured.out + captured.err).splitlines() if ln.strip()]
    assert len(lines) == 1
    return lines[0]


def test_the_factory_falls_back_to_owlv2_with_one_warning(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(omdet_trt, "omdet_trt_unavailable_reason", lambda *_a, **_k: "no engine")
    grounder = create_open_vocab_grounder("omdet-turbo-trt")
    assert type(grounder) is Owlv2Adapter
    line = _one_warning_line(capsys)
    assert "no engine" in line
    assert "OWLv2" in line


def test_the_factory_returns_a_loaded_trt_grounder_when_everything_is_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(omdet_trt, "omdet_trt_unavailable_reason", lambda *_a, **_k: None)
    monkeypatch.setattr(OmdetTurboTrtGrounder, "load", lambda _self: None)
    assert type(create_open_vocab_grounder("omdet-turbo-trt")) is OmdetTurboTrtGrounder
    assert type(create_open_vocab_grounder()) is Owlv2Adapter


@pytest.mark.parametrize(
    "failure",
    [
        ov_error("CV_MODEL_002", "Cannot deserialise omdet.engine"),
        ov_error("CV_MODEL_002", "Cannot create a TensorRT execution context"),
        RuntimeError("CUDA out of memory. Tried to allocate 300 MiB"),
        ValueError("text tower failed"),
    ],
)
def test_a_failure_while_loading_is_a_fallback_not_a_crash(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: Exception,
) -> None:
    """A corrupt engine, no context, out of memory: found by the factory, not on the first frame."""
    monkeypatch.setattr(omdet_trt, "omdet_trt_unavailable_reason", lambda *_a, **_k: None)
    unloaded: list[bool] = []

    def boom(_self: Any) -> None:
        raise failure

    monkeypatch.setattr(OmdetTurboTrtGrounder, "load", boom)
    monkeypatch.setattr(OmdetTurboTrtGrounder, "unload", lambda _self: unloaded.append(True))
    assert type(create_open_vocab_grounder("omdet-turbo-trt")) is Owlv2Adapter
    assert unloaded == [True]
    line = _one_warning_line(capsys)
    assert "OWLv2" in line


def test_the_live_demo_helper_returns_none_with_one_warning_when_unavailable(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`ops/demo_server.py` builds its detector with this helper and uses OWLv2 on None."""
    monkeypatch.setattr(omdet_trt, "omdet_trt_unavailable_reason", lambda *_a, **_k: "no timm")
    assert omdet_trt.load_omdet_trt_or_none(estimated_vram_mb=600, governor=None) is None
    assert "no timm" in _one_warning_line(capsys)


def test_the_live_demo_helper_hands_the_governor_and_estimate_to_the_grounder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gov = _Governor()
    monkeypatch.setattr(omdet_trt, "omdet_trt_unavailable_reason", lambda *_a, **_k: None)
    monkeypatch.setattr(OmdetTurboTrtGrounder, "load", lambda _self: None)
    grounder = omdet_trt.load_omdet_trt_or_none(estimated_vram_mb=321, governor=gov)  # type: ignore[arg-type]
    assert grounder is not None
    assert grounder.estimated_vram_mb == 321
    assert [tier for tier, _key in gov.shed] == ["hot"]


def test_the_demo_server_selects_through_that_helper() -> None:
    source = (Path(__file__).resolve().parents[2] / "ops" / "demo_server.py").read_text()
    assert "load_omdet_trt_or_none(" in source
    assert 'LIVE_DETECTOR_DEFAULT = "owlv2"' in source


def test_omdet_reports_neither_objectness_nor_margins_so_it_gets_the_classic_profile() -> None:
    """Recovery and vocabulary competition read what OWLv2 reports; OmDet-Turbo reports neither."""
    from ops.demo_server import live_profile

    omdet = OmdetTurboTrtGrounder()
    assert not hasattr(omdet, "enable_objectness")
    assert not hasattr(omdet, "enable_vocab_competition")
    for classic in (False, True):
        cfg = live_profile(omdet, classic=classic)("cam")
        assert not cfg.objectness_recovery.enabled
        assert not cfg.vocab_competition.enabled
        assert (
            cfg.tracker.min_consecutive_frames
            == PipelineConfig.for_open_vocab_classic("cam").tracker.min_consecutive_frames
        )
    owl = Owlv2Adapter()
    assert live_profile(owl, classic=False) == PipelineConfig.for_open_vocab
    assert live_profile(owl, classic=True) == PipelineConfig.for_open_vocab_classic
    # the detections OmDet gives carry neither, whatever the profile asks for
    det = OpenVocabDetection(xyxy=(0, 0, 9, 9), conf=0.5, label="dog", prompt_index=0, raw_conf=0.6)
    assert det.objectness is None
    assert det.margin is None


def test_a_directory_as_model_dir_means_the_default_engine_name_inside_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[Path | None] = []

    def fake(**kwargs: Any) -> None:
        seen.append(kwargs["engine_path"])

    import ov_analytics.adapters as adapters

    monkeypatch.setattr(adapters, "load_omdet_trt_or_none", fake)
    create_open_vocab_grounder("omdet-turbo-trt", model_dir=tmp_path)
    create_open_vocab_grounder("omdet-turbo-trt", model_dir=tmp_path / "x.engine")
    assert seen == [tmp_path / omdet_trt.DEFAULT_OMDET_TRT_ENGINE.name, tmp_path / "x.engine"]


def test_availability_never_downloads_the_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bool] = []
    monkeypatch.setattr(omdet_trt, "omdet_missing_dependency", lambda: None)
    monkeypatch.setattr(omdet_trt, "engine_fingerprint_problem", lambda *_a, **_k: None)
    monkeypatch.setattr(omdet_trt.importlib.util, "find_spec", lambda *_a, **_k: object())
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def reason(**kwargs: Any) -> str:
        seen.append(bool(kwargs["allow_download"]))
        return "weights not cached"

    monkeypatch.setattr(omdet_trt, "omdet_unavailable_reason", reason)
    assert omdet_trt_unavailable_reason() == "weights not cached"
    assert seen == [False]


def test_the_engine_hash_is_computed_once_per_file_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    engine = _fake_engine(tmp_path)
    calls: list[Path] = []
    real = omdet_trt.sha256_file
    monkeypatch.setattr(omdet_trt, "sha256_file", lambda p: calls.append(p) or real(p))
    omdet_trt._SHA_CACHE.clear()
    for _ in range(3):
        assert omdet_trt._engine_sha256(engine) == real(engine)
    assert len(calls) == 1
    engine.write_bytes(b"changed")
    assert omdet_trt._engine_sha256(engine) == real(engine)


def test_load_refuses_with_the_reason_instead_of_crashing_in_tensorrt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        omdet_trt, "omdet_trt_unavailable_reason", lambda *_a, **_k: "no engine here"
    )
    with pytest.raises(AppError, match="no engine here"):
        OmdetTurboTrtGrounder(engine_path=tmp_path / "x.engine").load()
