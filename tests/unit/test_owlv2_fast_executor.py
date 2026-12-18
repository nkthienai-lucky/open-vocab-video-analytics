"""Resource handling of the OWLv2 grounding executor, against a stand-in for torch and TensorRT."""

from __future__ import annotations

import gc
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ov_analytics.adapters import owlv2_fast
from ov_analytics.adapters.owlv2_fast import Owlv2GraphExecutor


class _Tensor:
    """Absorbs every tensor operation the executor performs."""

    def __init__(self, shape: tuple[int, ...] = (1,)) -> None:
        self.shape = shape

    def __getattr__(self, _name: str) -> Any:
        return lambda *_a, **_kw: _Tensor()

    def data_ptr(self) -> int:
        return 0

    def unbind(self, _dim: int) -> tuple[_Tensor, ...]:
        return tuple(_Tensor() for _ in range(4))

    def numpy(self) -> np.ndarray:
        return np.zeros((0, 7), dtype=np.float32)

    def __getitem__(self, _key: Any) -> _Tensor:
        return _Tensor()

    def __gt__(self, _other: Any) -> _Tensor:
        return _Tensor()

    def _binary(self, _other: Any) -> _Tensor:
        return _Tensor()

    __add__ = __sub__ = __mul__ = __rmul__ = _binary


class _Stream:
    cuda_stream = 0

    def __init__(self) -> None:
        self.synchronisations = 0

    def wait_stream(self, _other: Any) -> None:
        return None

    def synchronize(self) -> None:
        self.synchronisations += 1


class _Cuda:
    def __init__(self) -> None:
        self.stream_obj = _Stream()
        self.graphs = 0

    def Stream(self, device: str) -> _Stream:  # noqa: N802 - mirrors torch.cuda.Stream
        return self.stream_obj

    def stream(self, _stream: Any) -> Any:
        return nullcontext()

    def current_stream(self, _device: str) -> _Stream:
        return _Stream()

    def synchronize(self, _device: str | None = None) -> None:
        raise AssertionError("device-wide synchronize breaks captures open in other threads")

    def CUDAGraph(self) -> Any:  # noqa: N802 - mirrors torch.cuda.CUDAGraph
        self.graphs += 1
        return SimpleNamespace(replay=lambda: None)

    def graph(self, _graph: Any, **_kwargs: Any) -> Any:
        return nullcontext()


class _Torch:
    float32 = "float32"
    int64 = "int64"
    uint8 = "uint8"

    def __init__(self) -> None:
        self.cuda = _Cuda()

    def zeros(self, shape: Any, **_kw: Any) -> _Tensor:
        return _Tensor((shape,) if isinstance(shape, int) else tuple(shape))

    empty = ones = zeros

    def max(self, _tensor: Any, dim: int) -> Any:
        return SimpleNamespace(values=_Tensor(), indices=_Tensor())

    def sigmoid(self, _tensor: Any) -> _Tensor:
        return _Tensor()

    def stack(self, _tensors: Any, dim: int) -> _Tensor:
        return _Tensor()

    def cat(self, _tensors: Any, dim: int) -> _Tensor:
        return _Tensor()


class _Context:
    def update_device_memory_size_for_shapes(self) -> int:
        return 4096

    def set_device_memory(self, _address: int, _size: int) -> None:
        return None

    def set_input_shape(self, _name: str, _shape: Any) -> bool:
        return True

    def set_tensor_address(self, _name: str, _address: int) -> None:
        return None

    def get_tensor_shape(self, _name: str) -> tuple[int, ...]:
        return (1, 4, 4)

    def execute_async_v3(self, _stream: int) -> bool:
        return True


class _Engine:
    def __init__(self) -> None:
        self.contexts = 0

    def create_execution_context(self, strategy: str) -> _Context:
        # A context that allocates its own activation memory keeps it for as long as it lives.
        assert strategy == "user_managed"
        self.contexts += 1
        return _Context()


class _Runner:
    """A runner whose `close` is an ordinary method, as the real TensorRT runner's is."""

    def __init__(self) -> None:
        self._engine = _Engine()
        self._trt = SimpleNamespace(
            ExecutionContextAllocationStrategy=SimpleNamespace(USER_MANAGED="user_managed")
        )
        self.input_names = ("pixel_values",)
        self.output_names = ("image_feats", "pred_boxes")
        self._output_dtypes = {"image_feats": "float32", "pred_boxes": "float32"}
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


def _executor_on(runner: Any, torch_mod: _Torch, *, cuda_graph: bool = False) -> Owlv2GraphExecutor:
    return Owlv2GraphExecutor(
        torch_mod=torch_mod,
        runner=runner,
        model=SimpleNamespace(class_predictor=lambda *_a: (_Tensor(), None)),
        device="cuda:0",
        compute_dtype="bfloat16",
        box_dtype="bfloat16",
        use_cuda_graph=cuda_graph,
    )


def _executor(*, cuda_graph: bool = False) -> tuple[Owlv2GraphExecutor, _Torch, _Engine]:
    torch_mod, runner = _Torch(), _Runner()
    executor = _executor_on(runner, torch_mod, cuda_graph=cuda_graph)
    return executor, torch_mod, runner._engine


def _run(executor: Owlv2GraphExecutor, prompts: int, rows: int = 60) -> None:
    executor.run(
        _Tensor((1, 3, rows * 16, 960)),
        _Tensor((1, prompts, 512)),
        _Tensor((1, prompts)),
        frame_hw=(480, 854),
        score_threshold=0.18,
        with_objectness=False,
    )


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_prompt_counts_share_one_tensorrt_context(cuda_graph: bool) -> None:
    executor, _torch_mod, engine = _executor(cuda_graph=cuda_graph)
    for count in range(1, 16):
        _run(executor, count)
    assert engine.contexts == 1


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_cycling_through_more_than_six_prompt_counts_builds_each_head_once(
    monkeypatch: pytest.MonkeyPatch, cuda_graph: bool
) -> None:
    executor, _torch_mod, _engine = _executor(cuda_graph=cuda_graph)
    built: list[int] = []
    original = executor._new_head

    def counting(shape: Any, query_embeds: Any, query_mask: Any, with_objectness: bool) -> Any:
        built.append(query_embeds.shape[1])
        return original(shape, query_embeds, query_mask, with_objectness)

    monkeypatch.setattr(executor, "_new_head", counting)
    for _ in range(3):
        for count in range(9, 16):
            _run(executor, count)
    assert built == list(range(9, 16))


def test_each_input_shape_gets_its_own_context() -> None:
    executor, _torch_mod, engine = _executor()
    for rows in (32, 34, 36):
        _run(executor, 15, rows)
        _run(executor, 7, rows)
    assert engine.contexts == 3


def test_evicting_a_shape_waits_for_the_executor_stream_only() -> None:
    executor, torch_mod, _engine = _executor()
    for rows in range(20, 20 + owlv2_fast._MAX_CACHED_SHAPES):
        _run(executor, 15, rows)
    before = torch_mod.cuda.stream_obj.synchronisations
    _run(executor, 15, 50)
    assert len(executor._shapes) == owlv2_fast._MAX_CACHED_SHAPES
    # One wait for the eviction and one while building the new shape's first head.
    assert torch_mod.cuda.stream_obj.synchronisations == before + 2


def test_evicting_a_head_waits_for_the_executor_stream_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(owlv2_fast, "_MAX_CACHED_HEADS_PER_SHAPE", 2)
    executor, _torch_mod, engine = _executor()
    for count in range(1, 9):
        _run(executor, count)
    assert engine.contexts == 1
    assert len(next(iter(executor._shapes.values())).heads) == 2


def test_close_waits_for_the_executor_stream_only() -> None:
    executor, torch_mod, _engine = _executor()
    _run(executor, 15)
    before = torch_mod.cuda.stream_obj.synchronisations
    # `_Cuda.synchronize` raises, and `close` suppresses errors, so count instead.
    calls: list[str] = []
    torch_mod.cuda.synchronize = lambda _device=None: calls.append("device")  # type: ignore[method-assign]
    executor.close()
    assert calls == []
    assert torch_mod.cuda.stream_obj.synchronisations == before + 1


def test_an_evicted_shape_hands_its_context_to_the_next_one() -> None:
    executor, _torch_mod, engine = _executor()
    for rows in range(20, 20 + owlv2_fast._MAX_CACHED_SHAPES + 5):
        _run(executor, 15, rows)
    assert engine.contexts == owlv2_fast._MAX_CACHED_SHAPES


def test_close_returns_contexts_to_the_runner_for_the_next_executor() -> None:
    executor, torch_mod, engine = _executor()
    runner = executor._runner
    for rows in (32, 34):
        _run(executor, 15, rows)
    executor.close()
    assert len(runner._ov_spare_contexts) == 2

    successor = Owlv2GraphExecutor(
        torch_mod=torch_mod,
        runner=runner,
        model=SimpleNamespace(class_predictor=lambda *_a: (_Tensor(), None)),
        device="cuda:0",
        compute_dtype="bfloat16",
        box_dtype="bfloat16",
        use_cuda_graph=False,
    )
    for rows in (32, 34):
        _run(successor, 15, rows)
    assert engine.contexts == 2


def test_close_frees_activation_memory_and_destroys_no_context() -> None:
    executor, torch_mod, _engine = _executor()
    buffers: list[weakref.ref[_Tensor]] = []
    original = torch_mod.empty

    def recording(shape: Any, **kw: Any) -> _Tensor:
        tensor = original((shape,) if isinstance(shape, int) else shape, **kw)
        if kw.get("dtype") == "uint8":
            buffers.append(weakref.ref(tensor))
        return tensor

    torch_mod.empty = recording  # type: ignore[method-assign]
    runner = executor._runner
    for rows in (32, 34):
        _run(executor, 15, rows)
    contexts = [weakref.ref(s.context) for s in executor._shapes.values()]
    gc.collect()
    assert len(buffers) == 2
    assert all(ref() is not None for ref in buffers)

    executor.close()
    gc.collect()
    assert all(ref() is None for ref in buffers)
    # Destroying a context would invalidate a capture open in another thread.
    assert all(ref() is not None for ref in contexts)
    assert len(runner._ov_spare_contexts) == 2


def test_closing_the_runner_releases_the_spare_contexts() -> None:
    executor, _torch_mod, _engine = _executor()
    runner = executor._runner
    closed: list[bool] = []
    runner.close = lambda: closed.append(True)
    for rows in (32, 34):
        _run(executor, 15, rows)
    contexts = [weakref.ref(s.context) for s in executor._shapes.values()]
    executor.close()

    runner.close()
    gc.collect()
    assert closed == [True]
    assert runner._ov_spare_contexts == []
    assert all(ref() is None for ref in contexts)


def test_a_runner_dropped_without_close_is_freed_without_the_cyclic_collector() -> None:
    # The TensorRT engine's device memory lives as long as the runner does, so a reference cycle
    # through the runner keeps it until the cyclic collector happens to run.
    gc.collect()
    gc.disable()
    try:
        torch_mod, runner = _Torch(), _Runner()
        executor = _executor_on(runner, torch_mod)
        for rows in (32, 34):
            _run(executor, 15, rows)
        executor.close()
        assert len(runner._ov_spare_contexts) == 2
        probe = weakref.ref(runner)
        del executor, runner
        assert probe() is None
    finally:
        gc.enable()


def test_closing_a_method_runner_still_releases_spares_and_closes_once() -> None:
    torch_mod, runner = _Torch(), _Runner()
    executor = _executor_on(runner, torch_mod)
    for rows in (32, 34):
        _run(executor, 15, rows)
    contexts = [weakref.ref(s.context) for s in executor._shapes.values()]
    executor.close()

    runner.close()
    gc.collect()
    assert runner.closed == 1
    assert runner._ov_spare_contexts == []
    assert all(ref() is None for ref in contexts)


class _StolenSpares(list[Any]):
    """A spares list whose last entry another adapter takes as soon as this one looks at it."""

    def __bool__(self) -> bool:
        seen = len(self) > 0
        self.clear()
        return seen

    def pop(self, index: Any = -1) -> Any:
        self.clear()
        return super().pop(index)


def test_losing_the_last_spare_to_another_adapter_creates_a_context() -> None:
    executor, _torch_mod, engine = _executor()
    executor._runner._ov_spare_contexts = _StolenSpares([_Context()])
    _run(executor, 15)
    assert engine.contexts == 1
