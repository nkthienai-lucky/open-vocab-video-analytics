"""One OWLv2 grounding call on a TensorRT vision engine with a single device-to-host copy.

The vision engine, the class head and the arithmetic of the HuggingFace post-processor run back to
back on one stream, and the host waits for the device once. The ordinary path in `owlv2.py` blocks
on the device a dozen times per call.

Optionally that work is captured into a CUDA graph per input shape. Capture is process-wide in one
respect that matters: while it is in progress, `cudaDeviceSynchronize` from any other thread fails
in that thread. Graphs are therefore opt-in, for processes where nothing else uses CUDA while a new
input shape or prompt count is first seen.

This module never imports torch or TensorRT: the adapter passes them in.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import numpy as np

_MAX_CACHED_SHAPES = 6
_WARMUP_ITERS = 3


@dataclass(frozen=True, slots=True)
class FastGroundingOutput:
    """Per-box results for one frame, already thresholded and on the host."""

    scores: np.ndarray
    prompt_indices: np.ndarray
    boxes_xyxy: np.ndarray
    objectness: np.ndarray | None


@dataclass(slots=True)
class _Capture:
    graph: Any
    forward: Any
    context: Any
    pixels: Any
    query_embeds: Any
    query_mask: Any
    scale: Any
    scores: Any
    labels: Any
    boxes: Any
    objectness: Any
    # Buffers the graph reads or writes through raw pointers, kept alive with it.
    keep_alive: tuple[Any, ...]


class Owlv2GraphExecutor:
    """Runs vision engine + class head + box decoding, with per-shape buffers or graphs."""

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
        self._captures: OrderedDict[tuple[Any, ...], _Capture] = OrderedDict()

    def close(self) -> None:
        with suppress(Exception):
            self._torch.cuda.synchronize(self._device)
        self._captures.clear()
        self._model = None
        self._engine = None
        self._runner = None

    def _build(
        self,
        pixel_shape: tuple[int, ...],
        query_embeds: Any,
        query_mask: Any,
        with_objectness: bool,
    ) -> _Capture:
        torch = self._torch
        context = self._engine.create_execution_context()
        if context is None:
            raise RuntimeError("TensorRT could not create an execution context")
        if context.set_input_shape(self._input_name, pixel_shape) is False:
            raise RuntimeError(f"TensorRT rejected input shape {pixel_shape}")

        pixels = torch.zeros(pixel_shape, dtype=torch.float32, device=self._device)
        context.set_tensor_address(self._input_name, int(pixels.data_ptr()))
        outputs: dict[str, Any] = {}
        for name in self._runner.output_names:
            shape = tuple(int(d) for d in context.get_tensor_shape(name))
            buf = torch.empty(shape, dtype=self._runner._output_dtypes[name], device=self._device)
            context.set_tensor_address(name, int(buf.data_ptr()))
            outputs[name] = buf
        embeds = query_embeds.clone()
        mask = query_mask.clone()
        scale = torch.ones((1, 1, 4), dtype=torch.int64, device=self._device)

        def forward() -> tuple[Any, Any, Any, Any]:
            if context.execute_async_v3(int(self._stream.cuda_stream)) is False:
                raise RuntimeError("TensorRT execute_async_v3 returned False")
            feats = outputs["image_feats"].to(self._compute_dtype)
            pred_boxes = outputs["pred_boxes"].to(self._box_dtype)
            logits, _ = self._model.class_predictor(feats, embeds, mask)
            best = torch.max(logits, dim=-1)
            scores = torch.sigmoid(best.values)
            cx, cy, w, h = pred_boxes.unbind(-1)
            corners = torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)
            boxes = corners * scale
            objectness = (
                torch.sigmoid(self._model.objectness_predictor(feats).float())
                if with_objectness
                else None
            )
            return scores, best.indices, boxes, objectness

        current = torch.cuda.current_stream(self._device)
        self._stream.wait_stream(current)
        graph: Any = None
        scores = labels = boxes = objectness = None
        with torch.cuda.stream(self._stream):
            for _ in range(_WARMUP_ITERS):
                forward()
        self._stream.synchronize()
        if self._use_cuda_graph:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self._stream, capture_error_mode="thread_local"):
                scores, labels, boxes, objectness = forward()
        current.wait_stream(self._stream)
        return _Capture(
            graph=graph,
            forward=forward,
            context=context,
            pixels=pixels,
            query_embeds=embeds,
            query_mask=mask,
            scale=scale,
            scores=scores,
            labels=labels,
            boxes=boxes,
            objectness=objectness,
            keep_alive=tuple(outputs.values()),
        )

    def run(
        self,
        pixel_values: Any,
        query_embeds: Any,
        query_mask: Any,
        *,
        frame_hw: tuple[int, int],
        score_threshold: float,
        with_objectness: bool,
    ) -> FastGroundingOutput:
        torch = self._torch
        pixel_shape = tuple(int(d) for d in pixel_values.shape)
        key = (pixel_shape, tuple(int(d) for d in query_embeds.shape), with_objectness)
        capture = self._captures.get(key)
        if capture is None:
            while len(self._captures) >= _MAX_CACHED_SHAPES:
                torch.cuda.synchronize(self._device)
                self._captures.popitem(last=False)
            capture = self._build(pixel_shape, query_embeds, query_mask, with_objectness)
            self._captures[key] = capture
        else:
            self._captures.move_to_end(key)

        capture.pixels.copy_(pixel_values)
        capture.query_embeds.copy_(query_embeds)
        capture.query_mask.copy_(query_mask)
        capture.scale.fill_(max(frame_hw))
        if capture.graph is not None:
            capture.graph.replay()
            scores, labels, boxes, objectness = (
                capture.scores,
                capture.labels,
                capture.boxes,
                capture.objectness,
            )
        else:
            current = torch.cuda.current_stream(self._device)
            self._stream.wait_stream(current)
            with torch.cuda.stream(self._stream):
                scores, labels, boxes, objectness = capture.forward()
            current.wait_stream(self._stream)

        columns = [
            scores[0, :, None].float(),
            labels[0, :, None].float(),
            boxes[0].float(),
            (scores[0, :, None] > float(score_threshold)).float(),
        ]
        if objectness is not None:
            columns.append(objectness[0].reshape(-1, 1))
        host = torch.cat(columns, dim=1).cpu().numpy()

        kept = host[host[:, 6] > 0.5]
        return FastGroundingOutput(
            scores=kept[:, 0],
            prompt_indices=kept[:, 1].astype(np.int64),
            boxes_xyxy=kept[:, 2:6],
            objectness=kept[:, 7] if objectness is not None else None,
        )
