"""The objectness head only runs when something that reads it has asked for it."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from eval.davis_quality_common import CachedGrounder
from ov_analytics.adapters.owlv2 import Owlv2Adapter
from ov_analytics.adapters.protocols import SyntheticEmbeddingEncoder
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline.hot_path import HotPathPipeline
from ov_analytics.pipeline.multi_stream import BatchedGrounderProxy
from ov_analytics.schemas import OpenVocabDetection, PipelineConfig


def _stubbed_adapter(monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> tuple[Any, list[int]]:
    adapter: Any = Owlv2Adapter(device="cpu", **kwargs)
    adapter._processor = SimpleNamespace(
        image_processor=SimpleNamespace(size={"height": 32, "width": 32})
    )
    adapter._model = SimpleNamespace(class_predictor=lambda *_a: (object(), None))
    calls: list[int] = []

    def spy(results: Any, **_kwargs: Any) -> Any:
        calls.append(1)
        return results

    monkeypatch.setattr(adapter, "_with_objectness", spy)
    monkeypatch.setattr(adapter, "_run_vision_tensor_locked", lambda **_kw: (object(), object()))
    embeds = SimpleNamespace(shape=(2, 1, 4))
    monkeypatch.setattr(adapter, "_get_cached_text_features", lambda _chunk: (embeds, object()))
    monkeypatch.setattr(adapter, "_append_post_result_detections", lambda *_a, **_kw: None)
    return adapter, calls


def _infer_one(adapter: Any) -> None:
    torch_stub = SimpleNamespace(
        tensor=lambda *_a, **_kw: None, cuda=SimpleNamespace(is_available=lambda: False)
    )
    adapter._infer_one_locked(
        np.zeros((24, 32, 3), dtype=np.uint8),
        ["a dog"],
        score_threshold=0.18,
        supports_decoupled=True,
        output_cls=lambda **kw: SimpleNamespace(**kw),
        post_fn=lambda **_kw: [{}],
        has_text_labels=False,
        torch_mod=torch_stub,
        pil_image_cls=None,
    )


def test_objectness_head_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, calls = _stubbed_adapter(monkeypatch)
    _infer_one(adapter)
    assert calls == []


def test_objectness_head_runs_after_it_is_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, calls = _stubbed_adapter(monkeypatch)
    adapter.enable_objectness()
    _infer_one(adapter)
    assert calls == [1]


def test_objectness_head_can_be_requested_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, calls = _stubbed_adapter(monkeypatch, compute_objectness=True)
    _infer_one(adapter)
    assert calls == [1]


@pytest.mark.parametrize("enabled", [False, True])
def test_batched_path_follows_the_same_switch(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    adapter, calls = _stubbed_adapter(monkeypatch, compute_objectness=enabled)
    torch_stub = SimpleNamespace(
        tensor=lambda *_a, **_kw: None, cuda=SimpleNamespace(is_available=lambda: False)
    )
    frames = [np.zeros((24, 32, 3), dtype=np.uint8)] * 2
    adapter._infer_batch_locked(
        frames,
        ["a dog"],
        score_threshold=0.18,
        output_cls=lambda **kw: SimpleNamespace(**kw),
        post_fn=lambda **_kw: [{}, {}],
        has_text_labels=False,
        torch_mod=torch_stub,
        pil_image_cls=None,
    )
    assert calls == ([1] if enabled else [])


class _Grounder:
    def __init__(self) -> None:
        self.enabled = False

    def enable_objectness(self) -> None:
        self.enabled = True

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        return []


@pytest.mark.parametrize("recovery", [False, True])
def test_pipeline_asks_for_objectness_only_when_recovery_is_on(
    tmp_path: Path, recovery: bool
) -> None:
    grounder = _Grounder()
    config = PipelineConfig.for_open_vocab("cam", objectness_recovery={"enabled": recovery})
    index = SemanticVideoIndex(tmp_path / "index.sqlite3")
    try:
        with HotPathPipeline(
            config,
            grounder=grounder,
            encoder=SyntheticEmbeddingEncoder(),
            index=index,
            publish_jpeg=False,
        ):
            assert grounder.enabled is recovery
    finally:
        index.close()


def test_search_profile_asks_for_objectness_through_the_batching_proxy(tmp_path: Path) -> None:
    inner = _Grounder()
    index = SemanticVideoIndex(tmp_path / "index.sqlite3")
    try:
        with HotPathPipeline(
            PipelineConfig.for_open_vocab_search("cam"),
            grounder=BatchedGrounderProxy(inner),
            encoder=SyntheticEmbeddingEncoder(),
            index=index,
            publish_jpeg=False,
        ):
            assert inner.enabled
    finally:
        index.close()


def test_cached_grounder_keys_objectness_detections_separately(tmp_path: Path) -> None:
    built: list[dict[str, Any]] = []

    class _Adapter(_Grounder):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__()
            built.append(kwargs)

        def unload(self) -> None:
            return None

    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    cached = CachedGrounder(
        kwargs={}, device="cpu", cache_path=tmp_path / "d.sqlite3", factory=_Adapter
    )
    try:
        cached.ground(frame, ["a dog"])
        cached.enable_objectness()
        cached.ground(frame, ["a dog"])
        assert cached.misses == 2
        assert cached._adapter.enabled
        cached.ground(frame, ["a dog"])
        assert cached.hits == 1
    finally:
        cached.close()


class _GroundOnlyWrapper:
    """A wrapper that forwards `ground()` and nothing else."""

    def __init__(self, inner: _Grounder) -> None:
        self._inner = inner

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        return self._inner.ground(frame_bgr, prompts, score_threshold=score_threshold)


@pytest.mark.parametrize(
    ("recovery", "wrapped", "warned"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_pipeline_warns_when_recovery_cannot_reach_the_objectness_switch(
    tmp_path: Path, recovery: bool, wrapped: bool, warned: bool
) -> None:
    warnings: list[str] = []
    logger: Any = SimpleNamespace(
        warning=lambda msg, **_kw: warnings.append(msg),
        info=lambda *_a, **_kw: None,
        error=lambda *_a, **_kw: None,
        debug=lambda *_a, **_kw: None,
    )
    grounder: Any = _GroundOnlyWrapper(_Grounder()) if wrapped else _Grounder()
    index = SemanticVideoIndex(tmp_path / "index.sqlite3")
    try:
        with HotPathPipeline(
            PipelineConfig.for_open_vocab("cam", objectness_recovery={"enabled": recovery}),
            grounder=grounder,
            encoder=SyntheticEmbeddingEncoder(),
            index=index,
            publish_jpeg=False,
            logger=logger,
        ):
            pass
    finally:
        index.close()
    assert any("enable_objectness" in msg for msg in warnings) is warned
