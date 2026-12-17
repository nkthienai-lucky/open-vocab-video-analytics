"""When the single-copy grounding path is used, and what happens when it cannot be."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ov_analytics.adapters import owlv2
from ov_analytics.adapters.owlv2 import Owlv2Adapter
from ov_analytics.adapters.owlv2_fast import FastGroundingOutput

FRAME = np.zeros((48, 64, 3), dtype=np.uint8)
CUDA_TORCH = SimpleNamespace(
    cuda=SimpleNamespace(is_available=lambda: True),
    float32="float32",
    tensor=lambda *_a, **_kw: object(),
)


def _adapter(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fast_path: bool = True,
    runner: Any = None,
    device: str = "cuda:0",
) -> Any:
    if runner is None:
        runner = SimpleNamespace(_engine=object())
    adapter: Any = Owlv2Adapter(device=device, vision_runner=runner, fast_path=fast_path)
    adapter._processor = SimpleNamespace(
        image_processor=SimpleNamespace(size={"height": 960, "width": 960})
    )
    adapter._model = SimpleNamespace(objectness_predictor=None)
    monkeypatch.setattr(adapter, "_get_cached_text_features", lambda _chunk: (object(), object()))
    monkeypatch.setattr(owlv2, "_preprocess_owlv2_bgr_to_cuda_tensor", lambda *_a, **_kw: object())
    return adapter


def _fast(adapter: Any, torch_mod: Any = CUDA_TORCH) -> Any:
    return adapter._infer_one_fast_locked(
        FRAME, ["a dog", "a car"], score_threshold=0.18, torch_mod=torch_mod
    )


class _Executor:
    def __init__(self, output: FastGroundingOutput | Exception) -> None:
        self._output = output
        self.closed = False
        self.calls: list[dict[str, Any]] = []

    def run(self, *_args: Any, **kwargs: Any) -> FastGroundingOutput:
        self.calls.append(kwargs)
        if isinstance(self._output, Exception):
            raise self._output
        return self._output

    def close(self) -> None:
        self.closed = True


def test_not_used_unless_switched_on(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _fast(_adapter(monkeypatch, fast_path=False)) is None


def test_not_used_without_a_tensorrt_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _fast(_adapter(monkeypatch, runner=SimpleNamespace())) is None


def test_not_used_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _fast(_adapter(monkeypatch, device="cpu")) is None
    no_gpu = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    assert _fast(_adapter(monkeypatch), no_gpu) is None


def test_executor_rows_become_clipped_labelled_detections(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _adapter(monkeypatch)
    adapter._fast_executor = _Executor(
        FastGroundingOutput(
            scores=np.array([0.5, 0.25, 0.1796875], dtype=np.float32),
            prompt_indices=np.array([1, 0, 0]),
            boxes_xyxy=np.array(
                [[-3.0, 5.0, 40.0, 60.0], [10.0, 10.0, 20.0, 30.0], [1.0, 1.0, 9.0, 9.0]],
                dtype=np.float32,
            ),
            objectness=None,
        )
    )
    detections = _fast(adapter)
    # The last row passed a bf16 comparison but is under the threshold as a float.
    assert [(d.label, d.prompt_index, d.xyxy, d.conf) for d in detections] == [
        ("a car", 1, (0.0, 5.0, 40.0, 48.0), 0.5),
        ("a dog", 0, (10.0, 10.0, 20.0, 30.0), 0.25),
    ]
    assert all(d.objectness is None for d in detections)


def test_objectness_values_are_attached_when_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _adapter(monkeypatch)
    adapter._model = SimpleNamespace(objectness_predictor=object())
    adapter.enable_objectness()
    executor = _Executor(
        FastGroundingOutput(
            scores=np.array([0.5]),
            prompt_indices=np.array([0]),
            boxes_xyxy=np.array([[1.0, 2.0, 30.0, 40.0]]),
            objectness=np.array([0.75]),
        )
    )
    adapter._fast_executor = executor
    assert [d.objectness for d in _fast(adapter)] == [0.75]
    assert executor.calls[0]["with_objectness"] is True


def test_a_failing_executor_disables_the_path_for_good(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = _adapter(monkeypatch)
    executor = _Executor(RuntimeError("graph capture failed"))
    adapter._fast_executor = executor
    assert _fast(adapter) is None
    assert executor.closed
    assert adapter._fast_executor is None
    assert _fast(adapter) is None
    assert len(executor.calls) == 1


def test_out_of_memory_is_not_mistaken_for_a_capture_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _adapter(monkeypatch)
    adapter._fast_executor = _Executor(RuntimeError("CUDA out of memory"))
    with pytest.raises(RuntimeError, match="out of memory"):
        _fast(adapter)
    assert not adapter._fast_path_failed


def test_fp32_boxes_need_the_fast_path() -> None:
    with pytest.raises(ValueError, match="fast path only"):
        Owlv2Adapter(box_precision="fp32", fast_path=False)


def test_cuda_graph_capture_is_opt_in() -> None:
    assert Owlv2Adapter().fast_path is True
    assert Owlv2Adapter().cuda_graph is False
    assert Owlv2Adapter(cuda_graph=True).cuda_graph is True
    with pytest.raises(ValueError, match="needs fast_path"):
        Owlv2Adapter(fast_path=False, cuda_graph=True)
