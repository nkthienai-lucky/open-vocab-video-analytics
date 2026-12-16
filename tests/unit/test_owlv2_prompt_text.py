"""What the OWLv2 text tower is asked to encode: templating, cache keys and the token limit."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ov_analytics.adapters.owlv2 import Owlv2Adapter

_POSITIONS = 16


class _Tensor:
    def __init__(self, values: np.ndarray) -> None:
        self._values = values
        self.shape = values.shape

    def to(self, *_args: object, **_kwargs: object) -> _Tensor:
        return self

    def reshape(self, *shape: int) -> _Tensor:
        return _Tensor(self._values.reshape(shape))

    def __getitem__(self, idx: Any) -> Any:
        return self._values[idx]


class _Processor:
    """One token per word plus BOS/EOS, like a tokenizer with a 16-token text tower behind it."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.tokenizer = _Tokenizer()

    def __call__(
        self, *, text: list[list[str]], return_tensors: str, truncation: bool = False
    ) -> dict[str, _Tensor]:
        texts = text[0]
        self.calls.append(list(texts))
        lengths = [len(t.split()) + 2 for t in texts]
        width = max(lengths)
        if truncation:
            width = min(width, _POSITIONS)
        return {"input_ids": _Tensor(np.ones((len(texts), width), dtype=np.int64))}


class _Tokenizer:
    model_max_length = _POSITIONS

    def __call__(self, text: str) -> dict[str, list[int]]:
        return {"input_ids": [1] * (len(text.split()) + 2)}


class _TextTower:
    def get_text_features(self, *, input_ids: _Tensor, attention_mask: Any) -> _Tensor:
        if input_ids.shape[-1] > _POSITIONS:
            raise IndexError("index out of range in self")  # position embedding lookup
        return _Tensor(np.ones((input_ids.shape[0], 4), dtype=np.float32))


@pytest.fixture
def one_template(monkeypatch: pytest.MonkeyPatch) -> None:
    """One text per prompt, so the stub tensors do not need the template-averaging math."""
    monkeypatch.setattr("ov_analytics.adapters.owlv2._OWLV2_PROMPT_TEMPLATES", ("a photo of a {}",))


def _adapter(**kwargs: Any) -> tuple[Owlv2Adapter, _Processor]:
    adapter = Owlv2Adapter(device="cpu", **kwargs)
    processor = _Processor()
    adapter._processor = processor
    adapter._model = SimpleNamespace(owlv2=_TextTower())
    return adapter, processor


@pytest.mark.parametrize(
    ("prompt", "subject"),
    [
        ("a car", "car"),
        ("an elephant", "elephant"),
        ("The red bus", "red bus"),
        ("car", "car"),
        ("antelope", "antelope"),
        ("theatre curtain", "theatre curtain"),
        ("a", "a"),
    ],
)
def test_leading_article_is_stripped_before_templating(prompt: str, subject: str) -> None:
    adapter, _ = _adapter(strip_leading_article=True)
    assert adapter._texts_for_chunk([prompt]) == [
        f"a photo of a {subject}",
        f"a camera view of a {subject}",
    ]


def test_without_the_option_the_prompt_is_templated_verbatim() -> None:
    adapter, _ = _adapter(strip_leading_article=False)
    assert adapter._texts_for_chunk(["a car"])[0] == "a photo of a a car"


def test_raw_prompts_are_never_rewritten() -> None:
    adapter, _ = _adapter(strip_leading_article=True, enable_prompt_ensembling=False)
    assert adapter._texts_for_chunk(["a car"]) == ["a car"]


@pytest.mark.usefixtures("one_template")
def test_cache_is_keyed_on_the_encoded_text() -> None:
    adapter, processor = _adapter(strip_leading_article=True)
    adapter._get_cached_text_features(["a car"])
    adapter._get_cached_text_features(["car"])
    assert len(processor.calls) == 1

    adapter.strip_leading_article = False
    adapter._get_cached_text_features(["a car"])
    assert processor.calls[-1][0] == "a photo of a a car"
    assert len(processor.calls) == 2


def test_labels_keep_the_prompt_as_given() -> None:
    class _Array:
        def __init__(self, values: Any) -> None:
            self._values = np.asarray(values, dtype=np.float32)

        def detach(self) -> _Array:
            return self

        def float(self) -> _Array:
            return self

        def cpu(self) -> _Array:
            return self

        def numpy(self) -> np.ndarray:
            return self._values

    adapter, _ = _adapter(strip_leading_article=True)
    out: list[Any] = []
    adapter._append_post_result_detections(
        {"boxes": _Array([[1, 1, 30, 30]]), "scores": _Array([0.9]), "labels": [0]},
        chunk=["a car"],
        chunk_start=0,
        score_threshold=0.1,
        frame_wh=(64, 64),
        out_detections=out,
    )
    assert [d.label for d in out] == ["a car"]


@pytest.mark.usefixtures("one_template")
@pytest.mark.parametrize("ensembling", [True, False])
def test_prompt_over_the_token_limit_is_truncated_instead_of_failing(ensembling: bool) -> None:
    adapter, _ = _adapter(enable_prompt_ensembling=ensembling)
    long_prompt = " ".join(f"word{i}" for i in range(40))
    embeds, _mask = adapter._get_cached_text_features([long_prompt, "a car"])
    assert embeds.shape == (1, 2, 4)


def test_truncation_is_reported_once_per_text(monkeypatch: pytest.MonkeyPatch) -> None:
    messages: list[str] = []
    monkeypatch.setattr(
        "ov_analytics.adapters.owlv2.get_logger",
        lambda *_a, **_kw: SimpleNamespace(warning=messages.append),
    )
    adapter, _ = _adapter(enable_prompt_ensembling=False)
    long_prompt = " ".join(f"word{i}" for i in range(40))
    adapter._get_cached_text_features([long_prompt])
    adapter._text_cache.clear()
    adapter._get_cached_text_features([long_prompt])
    adapter._get_cached_text_features(["a car"])
    assert len(messages) == 1
    assert "42 tokens" in messages[0]
