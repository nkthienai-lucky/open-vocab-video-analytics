"""OmDet-Turbo (Swin-T) on a TensorRT FP16 engine, as an open-vocabulary grounder.

The engine runs vision backbone, hybrid encoder and decoder. The label side of the model is not in
it: class and task embeddings are engine inputs, so any prompt set of 1 to `MAX_LABELS` labels runs
on the same engine. They come from the model's own text tower, which runs once per new prompt set
(on the CPU, in PyTorch) and is cached. A prompt set larger than `MAX_LABELS` is split into several
engine calls; their boxes go through one shared NMS afterwards.

The ONNX export and the engine build were first worked out on the branch `exp/owlv2-speed`
(`eval/exp_speed/omdet_export.py`, `trt_tool.py`: wrapper module, dynamic label axes, optimisation
profile); this module is that tooling, hardened, plus the runtime grounder.

Prompts are given to the text tower as the model card does: bare class names, no leading article
(`omdet_class_names`). With `a person` this model fires on classes that are not in the image
(STATUS.md section 2.12).

Scores: the engine returns class logits. The grounder reports `conf` on OWLv2's scale through the
same fixed monotone map as `OmDetTurboGrounder` (`OMDET_TURBO_SCORE_ANCHORS`), so the thresholds of
`PipelineConfig.for_open_vocab` keep their meaning, and puts the model's own sigmoid score in
`OpenVocabDetection.raw_conf`.
"""

from __future__ import annotations

import gc
import importlib.util
import math
import threading
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import Any

import numpy as np
from cv_edge_sdk.inference.runner import (
    build_sidecar_meta,
    read_sidecar_meta,
    sha256_file,
    write_sidecar_meta,
)
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.observability.logging import get_logger

from ov_analytics.adapters.grounding_dino import (
    OMDET_TURBO_MODEL,
    OMDET_TURBO_REVISION,
    OMDET_TURBO_SCORE_ANCHORS,
    omdet_class_names,
)
from ov_analytics.adapters.omdet_support import omdet_missing_dependency, omdet_unavailable_reason
from ov_analytics.adapters.owlv2 import _is_cuda_oom, filter_and_nms_detections
from ov_analytics.errors import ov_error
from ov_analytics.runtime import VramBudgetGovernor
from ov_analytics.schemas import OpenVocabDetection

MAX_LABELS = 64
# `OmDetTurboProcessor` pads and truncates every prompt, and the task sentence, to 77 tokens.
MAX_TASK_TOKENS = 77
MIN_TASK_TOKENS = 2
INPUT_SIZE = 640
DEFAULT_OMDET_TRT_ENGINE = (
    Path(__file__).resolve().parents[3] / "data" / "models" / "omdet_turbo_dyn_fp16.engine"
)
ENGINE_INPUTS = ("pixel_values", "cf", "tf", "tm")
ENGINE_OUTPUTS = ("boxes", "logits")
# Pixel values as `OmDetTurboProcessor` normalises them: 0..255 scale, RGB.
_MEAN_RGB = (123.675, 116.28, 103.53)
_STD_RGB = (58.395, 57.12, 57.375)
_TEXT_CACHE_ENTRIES = 32
_WARMUP_CALLS = 3
_LOG = "omdet_trt"


def _score_map() -> tuple[np.ndarray, np.ndarray]:
    raw, mapped = zip(*OMDET_TURBO_SCORE_ANCHORS, strict=True)
    return np.asarray(raw, dtype=np.float64), np.asarray(mapped, dtype=np.float64)


def calibrated_score(raw_score: float) -> float:
    """Raw OmDet-Turbo sigmoid score on the reported (OWLv2) scale."""
    raw, mapped = _score_map()
    return float(np.interp(raw_score, raw, mapped))


def raw_threshold(score_threshold: float) -> float:
    """Raw score that the reported-scale `score_threshold` corresponds to."""
    raw, mapped = _score_map()
    return float(np.interp(score_threshold, mapped, raw))


def split_labels(n_labels: int, max_labels: int = MAX_LABELS) -> list[tuple[int, int]]:
    """`[start, stop)` ranges of near-equal size, none larger than `max_labels`."""
    if n_labels < 1:
        return []
    n_chunks = math.ceil(n_labels / max_labels)
    base, extra = divmod(n_labels, n_chunks)
    ranges: list[tuple[int, int]] = []
    start = 0
    for i in range(n_chunks):
        stop = start + base + (1 if i < extra else 0)
        ranges.append((start, stop))
        start = stop
    return ranges


# --- Engine fingerprint ------------------------------------------------------------------------


_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def _engine_sha256(path: Path) -> str:
    """SHA-256 of an engine file, computed once per (path, mtime, size)."""
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    cached = _SHA_CACHE.get(key)
    if cached is None:
        cached = sha256_file(path)
        _SHA_CACHE[key] = cached
    return cached


def engine_fingerprint_problem(engine_path: Path | str, device: str = "cuda:0") -> str | None:
    """Why the engine at `engine_path` must not be used here, or None if its fingerprint holds.

    Checks the sidecar written by `build_omdet_trt_engine`: the engine bytes against their recorded
    SHA-256, the model revision the engine was built from, and TensorRT version and GPU
    architecture against this machine (an engine is only valid for the build it came from).
    """
    path = Path(engine_path)
    if not path.is_file():
        return f"the OmDet-Turbo engine {path} does not exist"
    try:
        meta = read_sidecar_meta(path)
    except (ValueError, OSError) as exc:
        return f"the sidecar of {path.name} is unreadable ({type(exc).__name__})"
    if not meta:
        return f"{path.name} has no sidecar metadata; rebuild it with `build_omdet_trt_engine`"
    if meta.get("model_id") != OMDET_TURBO_MODEL or meta.get("model_revision") != (
        OMDET_TURBO_REVISION
    ):
        return (
            f"{path.name} was built from other weights than "
            f"{OMDET_TURBO_MODEL}@{OMDET_TURBO_REVISION[:8]}"
        )
    if meta.get("max_labels") is None or int(meta["max_labels"]) < MAX_LABELS:
        return f"{path.name} supports fewer than {MAX_LABELS} labels"
    expected = meta.get("engine_sha256")
    if not expected or str(expected).lower() != _engine_sha256(path).lower():
        return f"{path.name} does not match the SHA-256 recorded in its sidecar"
    try:
        import tensorrt as trt
        import torch

        if str(meta.get("trt_version")) != str(trt.__version__):
            return (
                f"{path.name} was built with TensorRT {meta.get('trt_version')}, "
                f"this is {trt.__version__}"
            )
        if torch.cuda.is_available():
            index = torch.device(device).index or 0
            major, minor = torch.cuda.get_device_capability(index)
            if meta.get("sm_capability") != f"sm_{major}{minor}":
                return (
                    f"{path.name} was built for {meta.get('sm_capability')}, "
                    f"this GPU is sm_{major}{minor}"
                )
    except ImportError as exc:
        return f"TensorRT or torch is not importable ({exc.name})"
    return None


def omdet_trt_unavailable_reason(
    engine_path: Path | str | None = None,
    *,
    check_weights: bool = True,
    device: str = "cuda:0",
) -> str | None:
    """One-line reason the TensorRT OmDet-Turbo grounder cannot run here, or None if it can.

    Covers, in order: `timm` (needed to build the model object whose text tower is used),
    TensorRT, CUDA, the engine and its fingerprint, and the pinned weights in the local cache.
    Never downloads anything: weights that are not cached are a reason, not a download.
    """
    reason = omdet_missing_dependency()
    if reason is not None:
        return reason
    for module in ("tensorrt", "torch", "transformers"):
        if importlib.util.find_spec(module) is None:
            return f"OmDet-Turbo on TensorRT needs {module}, which is not installed"
    import torch

    if not torch.cuda.is_available():
        return "OmDet-Turbo on TensorRT needs a CUDA device, none is available"
    problem = engine_fingerprint_problem(engine_path or DEFAULT_OMDET_TRT_ENGINE, device)
    if problem is not None:
        return problem
    if not check_weights:
        return None
    return omdet_unavailable_reason(check_weights=True, allow_download=False)


# --- Export and engine build (offline) ---------------------------------------------------------


def export_omdet_dynamic_onnx(onnx_path: Path | str, *, opset: int = 17) -> Path:
    """ONNX of backbone + encoder + decoder with class/task embeddings as inputs. Needs `timm`."""
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    reason = omdet_missing_dependency()
    if reason is not None:
        raise ov_error("CV_GROUND_001", reason)
    kwargs: dict[str, Any] = {"revision": OMDET_TURBO_REVISION}
    processor = AutoProcessor.from_pretrained(OMDET_TURBO_MODEL, **kwargs)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(OMDET_TURBO_MODEL, **kwargs)
    model = model.float().eval()

    class _Wrapper(torch.nn.Module):  # type: ignore[misc]
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.m = inner

        def forward(self, pixel_values: Any, cf: Any, tf: Any, tm: Any) -> tuple[Any, Any]:
            feats = self.m.vision_backbone(pixel_values)
            enc = self.m.encoder(feats, return_dict=False)[-1]
            dec = self.m.decoder(enc, cf, tf, tm, return_dict=False)
            return dec[3][-1], dec[4][-1]  # last-layer boxes (cx, cy, w, h), class logits

    classes = ["person", "dog", "horse", "bicycle", "bird", "backpack", "car", "cow"]
    sample = Image.fromarray(np.full((480, 854, 3), 127, dtype=np.uint8))
    inputs = processor(images=sample, text=[classes], return_tensors="pt")
    wrapper = _Wrapper(model).eval()
    with torch.inference_mode():
        cf, tf, tm = model.get_language_embedding(
            inputs["classes_input_ids"],
            inputs["classes_attention_mask"],
            inputs["tasks_input_ids"],
            inputs["tasks_attention_mask"],
            inputs["classes_structure"],
        )
        reference = model(**inputs)
        boxes, logits = wrapper(inputs["pixel_values"], cf, tf, tm)
        if not (
            np.allclose(boxes.numpy(), reference.decoder_coord_logits.numpy(), atol=1e-4)
            and np.allclose(logits.numpy(), reference.decoder_class_logits.numpy(), atol=1e-3)
        ):
            raise ov_error("CV_MODEL_002", "OmDet-Turbo export wrapper differs from the model")
        out = Path(onnx_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            wrapper,
            (inputs["pixel_values"], cf, tf, tm),
            str(out),
            input_names=list(ENGINE_INPUTS),
            output_names=list(ENGINE_OUTPUTS),
            dynamic_axes={
                "cf": {0: "n_cls"},
                "tf": {0: "n_task"},
                "tm": {1: "n_task"},
                "logits": {2: "n_cls"},
            },
            opset_version=opset,
            dynamo=False,
            do_constant_folding=True,
        )
    write_sidecar_meta(
        out,
        {
            "model_id": OMDET_TURBO_MODEL,
            "model_revision": OMDET_TURBO_REVISION,
            "onnx_sha256": sha256_file(out),
        },
    )
    return out


def build_omdet_trt_engine(
    onnx_path: Path | str,
    engine_path: Path | str,
    *,
    max_labels: int = MAX_LABELS,
    workspace_mb: int = 2048,
) -> Path:
    """FP16 engine with a 1..`max_labels` label profile; writes the fingerprint sidecar."""
    import tensorrt as trt
    import torch

    src = Path(onnx_path)
    dst = Path(engine_path)
    if not src.is_file():
        raise ov_error("CV_MODEL_001", f"Missing OmDet-Turbo ONNX file: {src}")
    try:
        from cv_edge_sdk.inference.trt import get_trt_logger

        logger = get_trt_logger()
    except ImportError:
        logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(src)):
        msgs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise ov_error("CV_MODEL_002", f"TRT ONNX parse failed for {src}: {msgs}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_mb) * 1024 * 1024)
    config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    side = INPUT_SIZE
    profile.set_shape("pixel_values", (1, 3, side, side), (1, 3, side, side), (1, 3, side, side))
    profile.set_shape("cf", (1, 1, 512), (15, 1, 512), (max_labels, 1, 512))
    profile.set_shape("tf", (MIN_TASK_TOKENS, 1, 512), (33, 1, 512), (MAX_TASK_TOKENS, 1, 512))
    profile.set_shape("tm", (1, MIN_TASK_TOKENS), (1, 33), (1, MAX_TASK_TOKENS))
    config.add_optimization_profile(profile)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise ov_error("CV_MODEL_002", f"TensorRT build failed for {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(bytes(blob))
    cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    meta = build_sidecar_meta(
        precision="fp16",
        engine_sha256=sha256_file(dst),
        onnx_sha256=sha256_file(src),
        imgsz_hw=(side, side),
        input_name="pixel_values",
        output_names=ENGINE_OUTPUTS,
        input_shapes={
            "pixel_values": (1, 3, side, side),
            "cf": (max_labels, 1, 512),
            "tf": (MAX_TASK_TOKENS, 1, 512),
            "tm": (1, MAX_TASK_TOKENS),
        },
        sm_capability=f"sm_{cc[0]}{cc[1]}",
        trt_version=str(trt.__version__),
    )
    meta.update(
        {
            "model_id": OMDET_TURBO_MODEL,
            "model_revision": OMDET_TURBO_REVISION,
            "max_labels": int(max_labels),
            "max_task_tokens": MAX_TASK_TOKENS,
        }
    )
    write_sidecar_meta(dst, meta)
    return dst


# --- Grounder ----------------------------------------------------------------------------------


class OmdetTurboTrtGrounder:
    """Open-vocabulary grounder: OmDet-Turbo on a TensorRT FP16 engine (Apache-2.0 code, weights).

    Same contract as `Owlv2Adapter.ground`: BGR frame and prompts in, `OpenVocabDetection` list out
    after the shared filter and NMS. Thread-safe: one call at a time holds the lock; with a
    governor, each call holds a "hot" lease for `estimated_vram_mb` and the grounder unloads
    itself if the governor sheds the tier.

    Needs `timm` (the optional `omdet` extra), the pinned weights in the Hugging Face cache and an
    engine built with `build_omdet_trt_engine`; `omdet_trt_unavailable_reason` says in one line
    which of them is missing. It reports no objectness.
    """

    def __init__(
        self,
        *,
        engine_path: Path | str | None = None,
        device: str = "cuda:0",
        estimated_vram_mb: int = 600,
        governor: VramBudgetGovernor | None = None,
        max_labels_per_call: int = MAX_LABELS,
    ) -> None:
        if (
            isinstance(max_labels_per_call, bool)
            or not isinstance(max_labels_per_call, int)
            or not 1 <= max_labels_per_call <= MAX_LABELS
        ):
            raise ValueError(f"max_labels_per_call must be an int in [1, {MAX_LABELS}]")
        self.engine_path = (
            Path(engine_path) if engine_path is not None else DEFAULT_OMDET_TRT_ENGINE
        )
        self.device = device
        self.estimated_vram_mb = int(estimated_vram_mb)
        self.max_labels_per_call = max_labels_per_call
        self.model_id = OMDET_TURBO_MODEL
        self.revision = OMDET_TURBO_REVISION
        self._governor = governor
        self._lock = threading.RLock()
        self._text_model: Any = None
        self._tokenizer: Any = None
        self._runtime: Any = None
        self._engine: Any = None
        self._context: Any = None
        self._stream: Any = None
        self._mean_std: tuple[Any, Any] | None = None
        self._dtypes: dict[str, Any] = {}
        self._outputs: dict[int, tuple[Any, Any]] = {}
        self._text_cache: OrderedDict[tuple[str, ...], tuple[Any, Any, Any]] = OrderedDict()
        self._last_shapes: dict[str, tuple[int, ...]] = {}
        if governor is not None:
            governor.register_shed_handler("hot", self.unload, key=f"OmdetTurboTrt:{id(self)}")

    # -- lifecycle --------------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._engine is not None and self._text_model is not None

    def calibrated(self, raw_score: float) -> float:
        return calibrated_score(raw_score)

    def raw_threshold(self, score_threshold: float) -> float:
        return raw_threshold(score_threshold)

    def load(self) -> None:
        """Check the engine fingerprint, load the text tower on the CPU, deserialise the engine."""
        with self._lock:
            if self.is_loaded:
                return
            problem = omdet_trt_unavailable_reason(
                self.engine_path, check_weights=False, device=self.device
            )
            if problem is not None:
                raise ov_error("CV_GROUND_001", problem)
            try:
                self._load_locked()
            except AppError:
                self.unload()
                raise
            except Exception as exc:
                oom = _is_cuda_oom(exc)
                if oom and self._governor is not None:
                    self._governor.record_oom_shedding(exc)
                self.unload()
                if oom:
                    raise ov_error("CV_VRAM_002", f"CUDA OOM loading OmDet-Turbo: {exc}") from exc
                raise ov_error(
                    "CV_GROUND_001", f"Failed to load OmDet-Turbo on TensorRT: {exc}"
                ) from exc

    def _load_locked(self) -> None:
        import tensorrt as trt
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        kwargs: dict[str, Any] = {"revision": OMDET_TURBO_REVISION}
        try:
            processor = AutoProcessor.from_pretrained(
                OMDET_TURBO_MODEL, local_files_only=True, **kwargs
            )
            model = AutoModelForZeroShotObjectDetection.from_pretrained(
                OMDET_TURBO_MODEL, local_files_only=True, **kwargs
            )
        except OSError:
            processor = AutoProcessor.from_pretrained(OMDET_TURBO_MODEL, **kwargs)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(OMDET_TURBO_MODEL, **kwargs)
        model = model.float().eval()
        # Only the text tower is used; the vision side lives in the engine.
        for name in ("vision_backbone", "encoder", "decoder"):
            if hasattr(model, name):
                delattr(model, name)
        gc.collect()
        self._text_model = model
        self._tokenizer = processor.tokenizer

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if engine is None:
            raise ov_error("CV_MODEL_002", f"Cannot deserialise {self.engine_path.name}")
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        if set(names) != set(ENGINE_INPUTS) | set(ENGINE_OUTPUTS):
            raise ov_error("CV_MODEL_002", f"Unexpected engine tensors {names}")
        self._runtime = runtime
        self._engine = engine
        self._context = engine.create_execution_context()
        if self._context is None:
            raise ov_error(
                "CV_MODEL_002", "Cannot create a TensorRT execution context (out of memory?)"
            )
        self._dtypes = {
            n: {
                trt.DataType.FLOAT: torch.float32,
                trt.DataType.HALF: torch.float16,
                trt.DataType.INT64: torch.int64,
                trt.DataType.INT32: torch.int32,
            }[engine.get_tensor_dtype(n)]
            for n in names
        }
        self._stream = torch.cuda.Stream(device=self.device)
        self._mean_std = (
            torch.tensor(_MEAN_RGB, device=self.device, dtype=torch.float32).view(1, 3, 1, 1),
            torch.tensor(_STD_RGB, device=self.device, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self._last_shapes.clear()
        self._text_cache.clear()
        self._outputs.clear()
        # First calls initialise kernels and the context; keep them out of the first real frame.
        warm = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        for _ in range(_WARMUP_CALLS):
            self._ground_chunk(warm, ["person", "dog"])

    def unload(self) -> None:
        """Release the engine, its buffers and the text tower."""
        with self._lock:
            self._context = None
            self._engine = None
            self._runtime = None
            self._stream = None
            self._text_model = None
            self._tokenizer = None
            self._mean_std = None
            self._dtypes = {}
            self._outputs.clear()
            self._text_cache.clear()
            self._last_shapes.clear()
            gc.collect()
            with suppress(Exception):
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # -- inference --------------------------------------------------------------------------

    def _text_inputs(self, names: Sequence[str]) -> tuple[Any, Any, Any]:
        """Class, task and task-mask embeddings of `names` on the device, cached per prompt set."""
        import torch

        key = tuple(names)
        cached = self._text_cache.get(key)
        if cached is not None:
            self._text_cache.move_to_end(key)
            return cached
        tok_kwargs: dict[str, Any] = {
            "padding": "max_length",
            "truncation": True,
            "max_length": MAX_TASK_TOKENS,
            "return_token_type_ids": False,
            "return_tensors": "pt",
        }
        task = self._tokenizer(text=[f"Detect {', '.join(names)}."], **tok_kwargs)
        classes = self._tokenizer(text=list(names), **tok_kwargs)
        structure = torch.tensor([len(names)], dtype=torch.long)
        with torch.inference_mode():
            cf, tf, tm = self._text_model.get_language_embedding(
                classes["input_ids"],
                classes["attention_mask"],
                task["input_ids"],
                task["attention_mask"],
                structure,
            )
        value = (
            cf.to(self.device, torch.float32).contiguous(),
            tf.to(self.device, torch.float32).contiguous(),
            tm.to(self._dtypes["tm"]).to(self.device).contiguous(),
        )
        # Anything the copies above queued on the current stream must be done before the engine
        # stream reads it.
        self._stream.wait_stream(torch.cuda.current_stream(self.device))
        self._text_cache[key] = value
        while len(self._text_cache) > _TEXT_CACHE_ENTRIES:
            self._text_cache.popitem(last=False)
        return value

    def _preprocess(self, frame_bgr: np.ndarray) -> Any:
        """Resize to 640x640 (anti-aliased bilinear, as the PIL resize of the processor)."""
        import torch
        import torch.nn.functional as functional

        raw = torch.from_numpy(np.ascontiguousarray(frame_bgr)).to(self.device, non_blocking=True)
        rgb = raw.flip(-1).permute(2, 0, 1).unsqueeze(0).to(torch.float32)
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        if (h, w) != (INPUT_SIZE, INPUT_SIZE):
            rgb = functional.interpolate(
                rgb,
                size=(INPUT_SIZE, INPUT_SIZE),
                mode="bilinear",
                align_corners=False,
                antialias=h > INPUT_SIZE or w > INPUT_SIZE,
            )
        assert self._mean_std is not None
        mean, std = self._mean_std
        return ((rgb - mean) / std).contiguous()

    def _ground_chunk(
        self, frame_bgr: np.ndarray, names: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Engine call for one chunk. Returns raw scores, label indices and cx/cy/w/h boxes."""
        import torch

        n = len(names)
        cf, tf, tm = self._text_inputs(names)
        with torch.cuda.stream(self._stream):
            pixels = self._preprocess(frame_bgr)
            feeds = {"pixel_values": pixels, "cf": cf, "tf": tf, "tm": tm}
            context = self._context
            for name, tensor in feeds.items():
                shape = tuple(int(d) for d in tensor.shape)
                if self._last_shapes.get(name) != shape:
                    context.set_input_shape(name, shape)
                    self._last_shapes[name] = shape
                context.set_tensor_address(name, tensor.data_ptr())
            outs = self._outputs.get(n)
            if outs is None:
                boxes_shape = tuple(int(d) for d in context.get_tensor_shape("boxes"))
                logits_shape = tuple(int(d) for d in context.get_tensor_shape("logits"))
                if -1 in boxes_shape or -1 in logits_shape:
                    raise ov_error("CV_MODEL_002", "OmDet-Turbo engine shapes did not resolve")
                outs = (
                    torch.empty(boxes_shape, device=self.device, dtype=self._dtypes["boxes"]),
                    torch.empty(logits_shape, device=self.device, dtype=self._dtypes["logits"]),
                )
                self._outputs[n] = outs
            context.set_tensor_address("boxes", outs[0].data_ptr())
            context.set_tensor_address("logits", outs[1].data_ptr())
            if not context.execute_async_v3(self._stream.cuda_stream):
                raise ov_error("CV_GROUND_002", "OmDet-Turbo engine execution failed")
            # What `post_process_grounded_object_detection` does: every (query, class) pair is a
            # candidate, the best Q of them are kept.
            scores = outs[1][0].float().sigmoid().flatten()
            k = min(int(outs[0].shape[1]), int(scores.numel()))
            top_scores, top_idx = scores.topk(k, sorted=False)
            query = top_idx // n
            label = top_idx % n
            packed = torch.cat(
                [
                    top_scores.unsqueeze(1),
                    label.to(torch.float32).unsqueeze(1),
                    outs[0][0].float()[query],
                ],
                dim=1,
            )
            host = packed.cpu().numpy()
        return host[:, 0], host[:, 1].astype(np.int64), host[:, 2:6]

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        if not prompts:
            raise ov_error("CV_GROUND_003", "Prompts sequence must contain at least one label")
        if not math.isfinite(score_threshold) or not 0.0 <= score_threshold <= 1.0:
            raise ov_error(
                "CV_GROUND_003",
                f"score_threshold must be finite in [0.0, 1.0], got {score_threshold!r}",
            )
        if (
            not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3
            or frame_bgr.dtype != np.uint8
            or frame_bgr.shape[0] < 2
            or frame_bgr.shape[1] < 2
        ):
            raise ov_error("CV_GROUND_003", "frame_bgr must be a uint8 HxWx3 array")
        names = omdet_class_names(prompts)
        if any(not name for name in names):
            raise ov_error("CV_GROUND_003", "Prompts must not be empty after removing the article")
        lease = (
            self._governor.acquire_tier("hot", self.estimated_vram_mb)
            if self._governor is not None
            else nullcontext()
        )
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        floor = self.raw_threshold(score_threshold)
        detections: list[OpenVocabDetection] = []
        try:
            with lease, self._lock:
                self.load()
                for start, stop in split_labels(len(names), self.max_labels_per_call):
                    scores, labels, boxes = self._ground_chunk(frame_bgr, names[start:stop])
                    keep = scores > floor
                    for score, label, (cx, cy, bw, bh) in zip(
                        scores[keep], labels[keep], boxes[keep], strict=True
                    ):
                        x1 = min(float(w), max(0.0, float(cx - bw / 2) * w))
                        y1 = min(float(h), max(0.0, float(cy - bh / 2) * h))
                        x2 = min(float(w), max(0.0, float(cx + bw / 2) * w))
                        y2 = min(float(h), max(0.0, float(cy + bh / 2) * h))
                        if x2 <= x1 or y2 <= y1:
                            continue
                        raw = min(1.0, max(0.0, float(score)))
                        conf = self.calibrated(raw)
                        index = start + int(label)
                        detections.append(
                            OpenVocabDetection(
                                xyxy=(x1, y1, x2, y2),
                                conf=min(1.0, max(0.0, conf)),
                                label=prompts[index],
                                prompt_index=index,
                                raw_conf=raw,
                            )
                        )
        except AppError:
            raise
        except Exception as exc:
            if _is_cuda_oom(exc):
                if self._governor is not None:
                    self._governor.record_oom_shedding(exc)
                self.unload()
                raise ov_error("CV_VRAM_002", f"CUDA OOM in OmDet-Turbo: {exc}") from exc
            raise ov_error("CV_GROUND_002", f"OmDet-Turbo inference failed: {exc}") from exc
        return filter_and_nms_detections(detections, (w, h))


def load_omdet_trt_or_none(
    *,
    engine_path: Path | str | None = None,
    device: str = "cuda:0",
    estimated_vram_mb: int = 600,
    governor: VramBudgetGovernor | None = None,
) -> OmdetTurboTrtGrounder | None:
    """A loaded `OmdetTurboTrtGrounder`, or None after one warning line if it cannot be had.

    Covers what can be known up front (`omdet_trt_unavailable_reason`) and what only shows when the
    engine is deserialised: a corrupt engine, no execution context, CUDA out of memory, a failing
    text tower. Callers that get None use OWLv2.
    """
    reason = omdet_trt_unavailable_reason(engine_path, device=device)
    if reason is None:
        grounder = OmdetTurboTrtGrounder(
            engine_path=engine_path,
            device=device,
            estimated_vram_mb=estimated_vram_mb,
            governor=governor,
        )
        try:
            grounder.load()
        except Exception as exc:
            grounder.unload()
            reason = f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
        else:
            return grounder
    warn_and_fall_back(reason)
    return None


def warn_and_fall_back(reason: str) -> None:
    """The one line logged when the TensorRT OmDet-Turbo grounder is replaced by OWLv2."""
    get_logger(_LOG).warning(f"OmDet-Turbo on TensorRT is not available ({reason}); using OWLv2")
