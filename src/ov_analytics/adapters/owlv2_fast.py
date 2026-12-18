"""One OWLv2 grounding call on a TensorRT vision engine with a single device-to-host copy.

The vision engine, the class head and the arithmetic of the HuggingFace post-processor run back to
back on one stream, and the host waits for the device once. The ordinary path in `owlv2.py` blocks
on the device a dozen times per call.

Optionally that work is captured into a CUDA graph per input shape and prompt count. Capture is
process-wide in one respect that matters: while it is in progress, `cudaDeviceSynchronize` from any
other thread fails in that thread. Graphs are therefore opt-in, for processes where nothing else
uses CUDA while a new input shape or prompt count is first seen.

This module never imports torch or TensorRT: the adapter passes them in.
"""

from __future__ import annotations

import threading
import weakref
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import numpy as np

# Each input shape owns one TensorRT execution context, which is the expensive part. A prompt count
# only adds a few small class-head buffers to it (and, with CUDA graphs, one graph).
_MAX_CACHED_SHAPES = 6
_MAX_CACHED_HEADS_PER_SHAPE = 64
_WARMUP_ITERS = 3
_SPARES_INIT_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class FastGroundingOutput:
    """Per-box results for one frame, already thresholded and on the host."""

    scores: np.ndarray
    prompt_indices: np.ndarray
    boxes_xyxy: np.ndarray
    objectness: np.ndarray | None
    # Best prompt logit minus best distractor logit, with vocabulary competition on.
    margin: np.ndarray | None = None


@dataclass(slots=True)
class _Head:
    """Class head for one prompt count, bound to the buffers of one input shape."""

    forward: Any
    query_embeds: Any
    query_mask: Any
    # Set only with CUDA graphs: the captured work and the tensors it writes.
    graph: Any
    outputs: tuple[Any, Any, Any, Any, Any] | None


@dataclass(slots=True)
class _Shape:
    """Execution context and buffers for one input shape, shared by every prompt count."""

    context: Any
    # The context's activation memory. Owned here, so it is freed with the shape while the
    # context itself is recycled.
    workspace: Any
    pixels: Any
    engine_outputs: dict[str, Any]
    scale: Any
    heads: OrderedDict[tuple[Any, ...], _Head]


def _spare_contexts(runner: Any) -> list[Any]:
    """Execution contexts of `runner`'s engine that no executor is using at the moment.

    Destroying a context invalidates a CUDA-graph capture that another thread has open, so
    contexts are recycled and only destroyed by `runner.close()`, which destroys the runner's own
    context and engine anyway. A spare is small: it does not own its activation memory.
    """
    with _SPARES_INIT_LOCK:
        spares: list[Any] | None = getattr(runner, "_ov_spare_contexts", None)
        if spares is None:
            spares = []
            runner._ov_spare_contexts = spares
        close_runner = getattr(runner, "close", None)
        if close_runner is not None and not getattr(runner, "_ov_close_releases_spares", False):
            # Neither the wrapper nor the original may hold the runner strongly: both live in the
            # runner's own `__dict__`, so a strong reference would be a cycle and a runner dropped
            # without `close()` would keep its engine until the cyclic collector ran.
            runner_ref = weakref.ref(runner)
            if getattr(close_runner, "__self__", None) is runner:
                close_runner = close_runner.__func__

                def call_original(target: Any) -> None:
                    close_runner(target)
            else:

                def call_original(target: Any) -> None:
                    close_runner()

            def close() -> None:
                target = runner_ref()
                if target is None:
                    return
                _spare_contexts(target).clear()
                call_original(target)

            runner.close = close
            runner._ov_close_releases_spares = True
        return spares


class Owlv2GraphExecutor:
    """Runs vision engine + class head + box decoding, with one TensorRT context per input shape.

    Nothing here synchronises the whole device or destroys an execution context: both invalidate a
    CUDA-graph capture that another thread has open. All work is on `_stream`, so waiting for that
    is enough, and contexts are recycled. Their activation memory is a torch tensor owned by the
    shape, so `close()` frees it without destroying anything of TensorRT's.
    """

    def __init__(
        self,
        *,
        torch_mod: Any,
        runner: Any,
        model: Any,
        device: str,
        compute_dtype: Any,
        box_dtype: Any,
        use_cuda_graph: bool,
    ) -> None:
        engine = getattr(runner, "_engine", None)
        if engine is None:
            raise ValueError("vision runner does not expose a TensorRT engine")
        self._torch = torch_mod
        self._runner = runner
        self._engine = engine
        self._model = model
        self._device = device
        self._compute_dtype = compute_dtype
        self._box_dtype = box_dtype
        self._use_cuda_graph = use_cuda_graph
        self._input_name = str(runner.input_names[0])
        self._stream = torch_mod.cuda.Stream(device=device)
        self._shapes: OrderedDict[tuple[int, ...], _Shape] = OrderedDict()

    def close(self) -> None:
        with suppress(Exception):
            self._stream.synchronize()
        if self._runner is not None:
            _spare_contexts(self._runner).extend(s.context for s in self._shapes.values())
        self._shapes.clear()
        self._model = None
        self._engine = None
        self._runner = None

    def _new_shape(self, pixel_shape: tuple[int, ...]) -> _Shape:
        torch = self._torch
        spares = _spare_contexts(self._runner)
        # Other adapters take from the same list, so it can empty between a check and a pop.
        try:
            context = spares.pop()
        except IndexError:
            strategies = self._runner._trt.ExecutionContextAllocationStrategy
            context = self._engine.create_execution_context(strategies.USER_MANAGED)
        if context is None:
            raise RuntimeError("TensorRT could not create an execution context")
        if context.set_input_shape(self._input_name, pixel_shape) is False:
            spares.append(context)
            raise RuntimeError(f"TensorRT rejected input shape {pixel_shape}")

        try:
            workspace_bytes = int(context.update_device_memory_size_for_shapes())
            workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=self._device)
        except Exception:
            spares.append(context)
            raise
        context.set_device_memory(int(workspace.data_ptr()), workspace_bytes)

        pixels = torch.zeros(pixel_shape, dtype=torch.float32, device=self._device)
        context.set_tensor_address(self._input_name, int(pixels.data_ptr()))
        outputs: dict[str, Any] = {}
        for name in self._runner.output_names:
            shape = tuple(int(d) for d in context.get_tensor_shape(name))
            buf = torch.empty(shape, dtype=self._runner._output_dtypes[name], device=self._device)
            context.set_tensor_address(name, int(buf.data_ptr()))
            outputs[name] = buf
        scale = torch.ones((1, 1, 4), dtype=torch.int64, device=self._device)
        return _Shape(
            context=context,
            workspace=workspace,
            pixels=pixels,
            engine_outputs=outputs,
            scale=scale,
            heads=OrderedDict(),
        )

    def _new_head(
        self,
        shape: _Shape,
        query_embeds: Any,
        query_mask: Any,
        with_objectness: bool,
        n_prompts: int | None = None,
    ) -> _Head:
        torch = self._torch
        context, outputs, scale = shape.context, shape.engine_outputs, shape.scale
        embeds = query_embeds.clone()
        mask = query_mask.clone()

        def forward() -> tuple[Any, Any, Any, Any, Any]:
            if context.execute_async_v3(int(self._stream.cuda_stream)) is False:
                raise RuntimeError("TensorRT execute_async_v3 returned False")
            feats = outputs["image_feats"].to(self._compute_dtype)
            pred_boxes = outputs["pred_boxes"].to(self._box_dtype)
            logits, _ = self._model.class_predictor(feats, embeds, mask)
            margin = None
            if n_prompts is not None:
                # The first `n_prompts` queries are the prompts, the rest compete with them.
                competitor = torch.max(logits[..., n_prompts:], dim=-1).values.float()
                logits = logits[..., :n_prompts]
            best = torch.max(logits, dim=-1)
            if n_prompts is not None:
                margin = (best.values.float() - competitor).clamp(-1000.0, 1000.0)
            scores = torch.sigmoid(best.values)
            cx, cy, w, h = pred_boxes.unbind(-1)
            corners = torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)
            boxes = corners * scale
            objectness = (
                torch.sigmoid(self._model.objectness_predictor(feats).float())
                if with_objectness
                else None
            )
            return scores, best.indices, boxes, objectness, margin

        current = torch.cuda.current_stream(self._device)
        self._stream.wait_stream(current)
        # TensorRT and cuBLAS finish their lazy setup on the first runs on a stream. A new context
        # needs that either way; a new prompt count only before it can be captured.
        if self._use_cuda_graph or not shape.heads:
            with torch.cuda.stream(self._stream):
                for _ in range(_WARMUP_ITERS):
                    forward()
        self._stream.synchronize()
        graph: Any = None
        captured: tuple[Any, Any, Any, Any, Any] | None = None
        if self._use_cuda_graph:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self._stream, capture_error_mode="thread_local"):
                captured = forward()
        current.wait_stream(self._stream)
        return _Head(
            forward=forward, query_embeds=embeds, query_mask=mask, graph=graph, outputs=captured
        )

    def _lookup(
        self,
        pixel_shape: tuple[int, ...],
        query_embeds: Any,
        query_mask: Any,
        with_objectness: bool,
        n_prompts: int | None,
    ) -> tuple[_Shape, _Head]:
        shape = self._shapes.get(pixel_shape)
        if shape is None:
            while len(self._shapes) >= _MAX_CACHED_SHAPES:
                self._stream.synchronize()
                _, evicted = self._shapes.popitem(last=False)
                _spare_contexts(self._runner).append(evicted.context)
            shape = self._new_shape(pixel_shape)
            self._shapes[pixel_shape] = shape
        else:
            self._shapes.move_to_end(pixel_shape)

        key = (tuple(int(d) for d in query_embeds.shape), with_objectness, n_prompts)
        head = shape.heads.get(key)
        if head is None:
            while len(shape.heads) >= _MAX_CACHED_HEADS_PER_SHAPE:
                self._stream.synchronize()
                shape.heads.popitem(last=False)
            head = (
                self._new_head(shape, query_embeds, query_mask, with_objectness)
                if n_prompts is None
                else self._new_head(
                    shape, query_embeds, query_mask, with_objectness, n_prompts=n_prompts
                )
            )
            shape.heads[key] = head
        else:
            shape.heads.move_to_end(key)
        return shape, head

    def run(
        self,
        pixel_values: Any,
        query_embeds: Any,
        query_mask: Any,
        *,
        frame_hw: tuple[int, int],
        score_threshold: float,
        with_objectness: bool,
        n_prompts: int | None = None,
    ) -> FastGroundingOutput:
        """`query_embeds` holds the prompts and, if `n_prompts` is given, the distractors after
        the first `n_prompts` rows; the result then carries each box's margin over them."""
        torch = self._torch
        pixel_shape = tuple(int(d) for d in pixel_values.shape)
        shape, head = self._lookup(
            pixel_shape, query_embeds, query_mask, with_objectness, n_prompts
        )

        shape.pixels.copy_(pixel_values)
        head.query_embeds.copy_(query_embeds)
        head.query_mask.copy_(query_mask)
        shape.scale.fill_(max(frame_hw))
        if head.graph is not None:
            assert head.outputs is not None
            head.graph.replay()
            scores, labels, boxes, objectness, margin = head.outputs
        else:
            current = torch.cuda.current_stream(self._device)
            self._stream.wait_stream(current)
            with torch.cuda.stream(self._stream):
                scores, labels, boxes, objectness, margin = head.forward()
            current.wait_stream(self._stream)

        columns = [
            scores[0, :, None].float(),
            labels[0, :, None].float(),
            boxes[0].float(),
            (scores[0, :, None] > float(score_threshold)).float(),
        ]
        if objectness is not None:
            columns.append(objectness[0].reshape(-1, 1))
        if margin is not None:
            columns.append(margin[0].reshape(-1, 1))
        host = torch.cat(columns, dim=1).cpu().numpy()

        kept = host[host[:, 6] > 0.5]
        margin_col = 7 + (objectness is not None)
        return FastGroundingOutput(
            scores=kept[:, 0],
            prompt_indices=kept[:, 1].astype(np.int64),
            boxes_xyxy=kept[:, 2:6],
            objectness=kept[:, 7] if objectness is not None else None,
            margin=kept[:, margin_col] if margin is not None else None,
        )
