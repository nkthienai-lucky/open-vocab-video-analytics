"""Lightweight Apache-2.0 Open-Vocab Edge Detector adapter (CPU & GPU edge)."""

from __future__ import annotations

import gc
import inspect
import math
import threading
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from cv_edge_sdk.inference.runner import build_sidecar_meta, sha256_file, write_sidecar_meta
from cv_edge_sdk.observability.errors import AppError

from ov_analytics.adapters.owlv2 import (
    _OWLV2_MEAN,
    _OWLV2_STD,
    _is_cuda_oom,
    _Owlv2DetectionOutputsFallback,
    _preprocess_owlv2_bgr_to_nchw,
    _validate_nms_params,
    _validate_owlv2_bgr_frame,
    _validate_owlv2_size_hw,
    filter_and_nms_detections,
)
from ov_analytics.errors import ov_error
from ov_analytics.runtime import BaseMultiTensorRunner, VramBudgetGovernor
from ov_analytics.schemas import OpenVocabDetection

DEFAULT_EDGE_GROUNDER_MODEL = "google/owlvit-base-patch32"


_OWLVIT_MEAN_255 = tuple(float(m * 255.0) for m in _OWLV2_MEAN)
_OWLVIT_STD_NCHW = _OWLV2_STD.reshape(1, 3, 1, 1)


def _preprocess_owlvit_bgr_to_nchw(
    frame_bgr: np.ndarray,
    size_hw: tuple[int, int] = (768, 768),
) -> np.ndarray:
    """Fast bilinear square resize, swap BGR->RGB, and CLIP-normalize via OpenCV DNN blob."""
    valid_bgr = _validate_owlv2_bgr_frame(frame_bgr, label="frame_bgr")
    th, tw = _validate_owlv2_size_hw(size_hw)
    src_h, src_w = int(valid_bgr.shape[0]), int(valid_bgr.shape[1])
    resized = (
        valid_bgr
        if (src_h == th and src_w == tw)
        else cv2.resize(valid_bgr, (tw, th), interpolation=cv2.INTER_LINEAR)
    )
    blob = cv2.dnn.blobFromImage(
        resized,
        scalefactor=1.0 / 255.0,
        size=(tw, th),
        mean=_OWLVIT_MEAN_255,
        swapRB=True,
        crop=False,
    )
    blob = np.asarray(blob, dtype=np.float32) / _OWLVIT_STD_NCHW
    return np.ascontiguousarray(blob, dtype=np.float32)


class EdgeOpenVocabAdapter:
    """Fast Apache-2.0 zero-shot object detector supporting CPU OpenVINO & GPU edge inference."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_EDGE_GROUNDER_MODEL,
        device: str = "cpu",
        estimated_vram_mb: int | None = None,
        governor: VramBudgetGovernor | None = None,
        vision_runner: BaseMultiTensorRunner | Any | None = None,
        use_fast_preprocess: bool = True,
        max_prompt_cache: int = 32,
        iou_nms: float = 0.55,
        class_agnostic_nms_iou: float = 0.75,
        min_box_area_px: float = 64.0,
        max_box_area_ratio: float = 0.92,
        max_detections: int = 40,
    ) -> None:
        _validate_nms_params(
            iou_nms,
            class_agnostic_nms_iou,
            min_box_area_px,
            max_box_area_ratio,
            max_detections,
        )
        default_mb = 800 if str(device).startswith("cuda") else 0
        resolved_mb = default_mb if estimated_vram_mb is None else estimated_vram_mb
        if isinstance(resolved_mb, bool) or not isinstance(resolved_mb, int) or resolved_mb < 0:
            raise ValueError(f"estimated_vram_mb must be strict int >= 0, got {resolved_mb!r}")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-blank string")
        if (
            isinstance(max_prompt_cache, bool)
            or not isinstance(max_prompt_cache, int)
            or max_prompt_cache < 1
        ):
            raise ValueError(f"max_prompt_cache must be strict int >= 1, got {max_prompt_cache!r}")

        self.model_id = model_id.strip()
        self.device = str(device)
        self.estimated_vram_mb = int(resolved_mb)
        self._governor = governor
        self._vision_runner = vision_runner
        self.use_fast_preprocess = bool(use_fast_preprocess)
        self.max_prompt_cache = int(max_prompt_cache)
        self.iou_nms = float(iou_nms)
        self.class_agnostic_nms_iou = float(class_agnostic_nms_iou)
        self.min_box_area_px = float(min_box_area_px)
        self.max_box_area_ratio = float(max_box_area_ratio)
        self.max_detections = int(max_detections)

        self._lock = threading.RLock()
        self._processor: Any = None
        self._model: Any = None
        self._post_fn: Any = None
        self._post_has_text_labels = False
        self._image_embedder_has_interp = False
        self._model_dtype: Any = None
        self._prompt_cache: OrderedDict[tuple[str, ...], tuple[Any, Any]] = OrderedDict()

        if self._governor is not None and self.estimated_vram_mb > 0:
            self._governor.register_shed_handler(
                "hot",
                self.unload,
                key=f"EdgeOpenVocabAdapter:{id(self)}",
            )

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None and self._processor is not None

    def _load_hf_pair(self, model_dtype: Any) -> tuple[Any, Any]:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        from_pretrained_params = inspect.signature(
            AutoModelForZeroShotObjectDetection.from_pretrained
        ).parameters
        dtype_kw: dict[str, Any] = (
            {"dtype": model_dtype}
            if "dtype" in from_pretrained_params
            else {"torch_dtype": model_dtype}
        )
        local_only = Path(self.model_id).exists()
        attempts = (True,) if local_only else (True, False)
        last_exc: Exception | None = None
        for lfo in attempts:
            try:
                processor = AutoProcessor.from_pretrained(self.model_id, local_files_only=lfo)
                model = AutoModelForZeroShotObjectDetection.from_pretrained(
                    self.model_id,
                    local_files_only=lfo,
                    **dtype_kw,
                )
                return processor, model
            except Exception as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    def load(self) -> None:
        """Lazily load edge zero-shot model weights onto target device."""
        with self._lock:
            try:
                if self.is_loaded:
                    if (
                        self._vision_runner is not None
                        and hasattr(self._vision_runner, "load")
                        and not getattr(self._vision_runner, "is_loaded", True)
                    ):
                        self._vision_runner.load()
                    return
                import torch

                if (
                    self._vision_runner is not None
                    and hasattr(self._vision_runner, "load")
                    and not getattr(self._vision_runner, "is_loaded", True)
                ):
                    self._vision_runner.load()

                has_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
                target_device = self.device if has_cuda else "cpu"
                self.device = target_device
                model_dtype = torch.bfloat16 if has_cuda else torch.float32
                self._model_dtype = model_dtype

                processor, model = self._load_hf_pair(model_dtype)
                model = model.to(target_device)
                model.eval()
                post_fn = getattr(processor, "post_process_grounded_object_detection", None)
                if post_fn is None:
                    post_fn = getattr(processor, "post_process_object_detection", None)
                if post_fn is None:
                    raise RuntimeError("Edge grounder processor lacks post_process helper")

                if hasattr(model, "image_embedder"):
                    self._image_embedder_has_interp = (
                        "interpolate_pos_encoding"
                        in inspect.signature(model.image_embedder).parameters
                    )
                else:
                    self._image_embedder_has_interp = False

                self._processor = processor
                self._model = model
                self._post_fn = post_fn
                self._post_has_text_labels = "text_labels" in inspect.signature(post_fn).parameters
                self._prompt_cache.clear()

                backbone = self._get_text_backbone(model)
                if (
                    self._vision_runner is not None
                    and backbone is not None
                    and hasattr(model, "class_predictor")
                ):
                    with suppress(Exception):
                        if hasattr(backbone, "vision_model"):
                            delattr(backbone, "vision_model")
                        if hasattr(model, "box_head"):
                            delattr(model, "box_head")
                        gc.collect()
                        if has_cuda:
                            torch.cuda.empty_cache()
            except AppError:
                raise
            except Exception as exc:
                if _is_cuda_oom(exc):
                    if self._governor is not None:
                        self._governor.record_oom_shedding(exc)
                    self.unload()
                    raise ov_error(
                        "CV_VRAM_002", f"CUDA OOM loading edge grounder '{self.model_id}': {exc}"
                    ) from exc
                raise ov_error(
                    "CV_GROUND_001", f"Failed to load edge grounder '{self.model_id}': {exc}"
                ) from exc

    def unload(self) -> None:
        """Release model weights & clear prompt cache idempotently."""
        with self._lock:
            self._model = None
            self._processor = None
            self._post_fn = None
            self._post_has_text_labels = False
            self._image_embedder_has_interp = False
            self._model_dtype = None
            self._prompt_cache.clear()
            gc.collect()
            if self.device.startswith("cuda"):
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    @staticmethod
    def _get_text_backbone(model: Any) -> Any | None:
        for attr in ("owlvit", "owlv2"):
            sub = getattr(model, attr, None)
            if sub is not None and hasattr(sub, "get_text_features"):
                return sub
        return None

    def _supports_decoupled_locked(self) -> bool:
        if self._model is None or not hasattr(self._model, "class_predictor"):
            return False
        if self._get_text_backbone(self._model) is None:
            return False
        if self._vision_runner is not None:
            return True
        return hasattr(self._model, "image_embedder") and hasattr(self._model, "box_predictor")

    def _extract_target_hw(self) -> tuple[int, int]:
        if self._vision_runner is not None:
            meta = getattr(self._vision_runner, "metadata", None)
            if isinstance(meta, dict):
                hw = meta.get("imgsz_hw")
                if (
                    isinstance(hw, (list, tuple))
                    and len(hw) == 2
                    and isinstance(hw[0], int)
                    and not isinstance(hw[0], bool)
                    and isinstance(hw[1], int)
                    and not isinstance(hw[1], bool)
                    and hw[0] > 0
                    and hw[1] > 0
                ):
                    return int(hw[0]), int(hw[1])
        img_proc = getattr(self._processor, "image_processor", None)
        sz = getattr(img_proc, "size", None)
        if isinstance(sz, dict):
            h_v = sz.get("height")
            w_v = sz.get("width")
            if (
                isinstance(h_v, int)
                and not isinstance(h_v, bool)
                and isinstance(w_v, int)
                and not isinstance(w_v, bool)
                and h_v > 0
                and w_v > 0
            ):
                return h_v, w_v
        elif hasattr(sz, "height") and hasattr(sz, "width"):
            h_v = getattr(sz, "height", None)
            w_v = getattr(sz, "width", None)
            if (
                isinstance(h_v, int)
                and not isinstance(h_v, bool)
                and isinstance(w_v, int)
                and not isinstance(w_v, bool)
                and h_v > 0
                and w_v > 0
            ):
                return h_v, w_v
        return (768, 768)

    def _get_cached_text_features_locked(
        self, cleaned: list[str], torch_mod: Any
    ) -> tuple[Any, Any]:
        key = tuple(cleaned)
        cached = self._prompt_cache.get(key)
        if cached is not None:
            self._prompt_cache.move_to_end(key)
            return cached

        text_inputs = self._processor(text=[cleaned], return_tensors="pt")
        input_ids = text_inputs["input_ids"].to(self.device)
        attn_mask = text_inputs.get("attention_mask")
        if attn_mask is not None:
            attn_mask = attn_mask.to(self.device)

        backbone = self._get_text_backbone(self._model)
        assert backbone is not None
        raw_embeds = backbone.get_text_features(
            input_ids=input_ids,
            attention_mask=attn_mask,
        )
        if hasattr(raw_embeds, "pooler_output") and raw_embeds.pooler_output is not None:
            query_embeds = raw_embeds.pooler_output
        elif isinstance(raw_embeds, tuple):
            query_embeds = raw_embeds[0]
        else:
            query_embeds = raw_embeds

        # OwlViTModel normalizes text_embeds before passing to class_predictor.
        if hasattr(self._model, "owlvit"):
            norms = torch_mod.linalg.norm(query_embeds, ord=2, dim=-1, keepdim=True)
            query_embeds = query_embeds / norms.clamp(min=1e-6)

        query_embeds = query_embeds.reshape(1, len(cleaned), query_embeds.shape[-1])
        if self._model_dtype is not None:
            query_embeds = query_embeds.to(dtype=self._model_dtype)
        reshaped_ids = input_ids.reshape(1, len(cleaned), input_ids.shape[-1])
        query_mask = reshaped_ids[..., 0] > 0

        self._prompt_cache[key] = (query_embeds, query_mask)
        while len(self._prompt_cache) > self.max_prompt_cache:
            self._prompt_cache.popitem(last=False)
        return query_embeds, query_mask

    def _infer_vision_locked(
        self, frame_bgr: np.ndarray, torch_mod: Any, pil_image_cls: Any
    ) -> tuple[Any, Any]:
        target_hw = self._extract_target_hw()
        use_fast = self.use_fast_preprocess and hasattr(self._processor, "image_processor")
        pv_np: np.ndarray | None = None
        pv_tensor: Any = None
        if use_fast:
            pv_np = (
                _preprocess_owlv2_bgr_to_nchw(frame_bgr, target_hw)
                if hasattr(self._model, "owlv2")
                else _preprocess_owlvit_bgr_to_nchw(frame_bgr, target_hw)
            )
        else:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = pil_image_cls.fromarray(rgb)
            pv_tensor = self._processor(images=pil_img, return_tensors="pt")["pixel_values"]

        out_dtype = self._model_dtype if self._model_dtype is not None else torch_mod.float32
        if self._vision_runner is not None:
            if pv_np is None:
                pv_np = np.ascontiguousarray(
                    pv_tensor.detach().float().cpu().numpy(), dtype=np.float32
                )
            try:
                runner_out = self._vision_runner.infer({"pixel_values": pv_np}, check_finite=False)
            except TypeError:
                runner_out = self._vision_runner.infer({"pixel_values": pv_np})
            if "image_feats" not in runner_out or "pred_boxes" not in runner_out:
                raise ov_error(
                    "CV_MODEL_002",
                    "Edge vision_runner missing 'image_feats' or 'pred_boxes'",
                )
            image_feats = torch_mod.from_numpy(np.ascontiguousarray(runner_out["image_feats"])).to(
                device=self.device, dtype=out_dtype
            )
            pred_boxes = torch_mod.from_numpy(np.ascontiguousarray(runner_out["pred_boxes"])).to(
                device=self.device, dtype=out_dtype
            )
            return image_feats, pred_boxes

        pv_src = torch_mod.from_numpy(pv_np) if pv_np is not None else pv_tensor
        pixel_values = pv_src.to(self.device, dtype=out_dtype)
        expected_sz = getattr(
            getattr(getattr(self._model, "config", None), "vision_config", None),
            "image_size",
            None,
        )
        interp_pos = isinstance(expected_sz, int) and (
            pixel_values.shape[-2] != expected_sz or pixel_values.shape[-1] != expected_sz
        )
        img_out = (
            self._model.image_embedder(
                pixel_values=pixel_values, interpolate_pos_encoding=interp_pos
            )
            if self._image_embedder_has_interp
            else self._model.image_embedder(pixel_values=pixel_values)
        )
        feature_map = img_out[0] if isinstance(img_out, tuple) else img_out
        batch_size, nh, nw, hidden_dim = feature_map.shape
        image_feats = torch_mod.reshape(feature_map, (batch_size, nh * nw, hidden_dim))
        pred_boxes = self._model.box_predictor(image_feats, feature_map, interp_pos)
        return image_feats, pred_boxes

    def export_vision_onnx(
        self,
        output_onnx: Path | str,
        *,
        opset: int = 17,
        imgsz_hw: tuple[int, int] = (768, 768),
    ) -> Path:
        """Export edge grounder image_embedder + box_predictor to single-file ONNX + sidecar."""
        th, tw = _validate_owlv2_size_hw(imgsz_hw)
        if isinstance(opset, bool) or not isinstance(opset, int) or opset < 11:
            raise ValueError(f"opset must be integer >= 11, got {opset!r}")

        import onnx
        import torch
        import torch.nn as nn

        out_path = Path(output_onnx)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        model: Any = None
        wrapper: Any = None
        dummy: Any = None
        loaded_model: Any = None
        try:
            _, model = self._load_hf_pair(torch.float32)
            model = model.to("cpu").float().eval()

            has_interp = (
                hasattr(model, "image_embedder")
                and "interpolate_pos_encoding" in inspect.signature(model.image_embedder).parameters
            )
            expected_sz = getattr(
                getattr(getattr(model, "config", None), "vision_config", None),
                "image_size",
                None,
            )
            use_interp = isinstance(expected_sz, int) and (th != expected_sz or tw != expected_sz)

            class _EdgeVisionBoxWrapper(nn.Module):  # type: ignore[misc]
                def __init__(self, inner: Any) -> None:
                    super().__init__()
                    self.inner = inner

                def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    img_out = (
                        self.inner.image_embedder(
                            pixel_values=pixel_values, interpolate_pos_encoding=use_interp
                        )
                        if has_interp
                        else self.inner.image_embedder(pixel_values=pixel_values)
                    )
                    feature_map = img_out[0] if isinstance(img_out, tuple) else img_out
                    batch_size, nh, nw, hidden_dim = feature_map.shape
                    image_feats = torch.reshape(feature_map, (batch_size, nh * nw, hidden_dim))
                    pred_boxes = self.inner.box_predictor(image_feats, feature_map, use_interp)
                    return image_feats, pred_boxes

            wrapper = _EdgeVisionBoxWrapper(model).eval()
            dummy = torch.randn(1, 3, th, tw, device="cpu", dtype=torch.float32)
            with torch.inference_mode():
                torch.onnx.export(
                    wrapper,
                    (dummy,),
                    str(out_path),
                    input_names=["pixel_values"],
                    output_names=["image_feats", "pred_boxes"],
                    opset_version=int(opset),
                    do_constant_folding=True,
                    dynamo=False,
                )

            loaded_model = onnx.load_model(str(out_path), load_external_data=True)
            onnx.save_model(loaded_model, str(out_path), save_as_external_data=False)
            for ext_file in out_path.parent.glob(f"{out_path.name}.data*"):
                ext_file.unlink(missing_ok=True)
            extra_data = out_path.with_suffix(out_path.suffix + ".data")
            if extra_data.is_file():
                extra_data.unlink()

            backbone = self._get_text_backbone(model)
            vision_params = (
                sum(p.numel() for p in backbone.vision_model.parameters())
                if backbone is not None and hasattr(backbone, "vision_model")
                else sum(p.numel() for p in model.parameters())
            )
            meta = build_sidecar_meta(
                precision="fp32",
                onnx_sha256=sha256_file(out_path),
                param_count=int(vision_params),
                imgsz_hw=(th, tw),
                input_name="pixel_values",
                output_names=("image_feats", "pred_boxes"),
                input_shapes={
                    "min": (1, 3, th, tw),
                    "opt": (1, 3, th, tw),
                    "max": (1, 3, th, tw),
                },
            )
            meta["model_id"] = self.model_id
            write_sidecar_meta(out_path, meta)
            return out_path
        finally:
            del model, wrapper, dummy, loaded_model
            gc.collect()

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        """Run open-vocab edge grounding on a single uint8 HxWx3 BGR frame."""
        _validate_owlv2_bgr_frame(frame_bgr, label="frame_bgr")
        if (
            isinstance(score_threshold, bool)
            or not isinstance(score_threshold, (int, float))
            or not math.isfinite(float(score_threshold))
            or float(score_threshold) < 0.0
            or float(score_threshold) > 1.0
        ):
            raise ov_error(
                "CV_GROUND_003",
                f"score_threshold must be finite in [0.0, 1.0], got {score_threshold!r}",
            )
        if isinstance(prompts, (str, bytes)) or not isinstance(prompts, Sequence):
            raise ov_error("CV_GROUND_003", "prompts must be a non-empty sequence of strings")
        cleaned = [p.strip() for p in prompts if isinstance(p, str) and p.strip()]
        if not cleaned or len(cleaned) != len(prompts):
            raise ov_error("CV_GROUND_003", "prompts must contain non-blank strings only")

        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        lease_ctx = (
            self._governor.acquire_tier("hot", self.estimated_vram_mb)
            if self._governor is not None and self.estimated_vram_mb > 0
            else nullcontext()
        )
        raw_dets: list[OpenVocabDetection] = []
        try:
            with lease_ctx, self._lock:
                self.load()
                import torch
                from PIL import Image

                with torch.inference_mode():
                    if self._supports_decoupled_locked():
                        image_feats, pred_boxes = self._infer_vision_locked(frame_bgr, torch, Image)
                        query_embeds, query_mask = self._get_cached_text_features_locked(
                            cleaned, torch
                        )
                        pred_logits, _ = self._model.class_predictor(
                            image_feats, query_embeds, query_mask
                        )
                        outputs: Any = _Owlv2DetectionOutputsFallback(
                            pred_boxes=pred_boxes, logits=pred_logits
                        )
                    else:
                        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        pil_img = Image.fromarray(rgb)
                        inputs = self._processor(
                            images=pil_img, text=[cleaned], return_tensors="pt"
                        )
                        moved: dict[str, Any] = {}
                        for k, v in dict(inputs).items():
                            if hasattr(v, "to"):
                                if torch.is_floating_point(v) and self._model_dtype is not None:
                                    moved[k] = v.to(device=self.device, dtype=self._model_dtype)
                                else:
                                    moved[k] = v.to(device=self.device)
                            else:
                                moved[k] = v
                        outputs = self._model(**moved)

                    post_kwargs: dict[str, Any] = {
                        "outputs": outputs,
                        "threshold": float(score_threshold),
                        "target_sizes": torch.tensor([[h, w]], device=self.device),
                    }
                    if self._post_has_text_labels:
                        post_kwargs["text_labels"] = [cleaned]
                    processed = self._post_fn(**post_kwargs)

                if processed:
                    res = processed[0]
                    boxes = res["boxes"].detach().float().cpu().numpy()
                    scores = res["scores"].detach().float().cpu().numpy()
                    raw_labels = res.get("text_labels", res.get("labels", []))
                    for idx in range(len(boxes)):
                        conf = float(scores[idx])
                        if conf < float(score_threshold):
                            continue
                        x1 = max(0.0, min(float(w), float(boxes[idx][0])))
                        y1 = max(0.0, min(float(h), float(boxes[idx][1])))
                        x2 = max(0.0, min(float(w), float(boxes[idx][2])))
                        y2 = max(0.0, min(float(h), float(boxes[idx][3])))
                        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                            continue
                        if idx >= len(raw_labels):
                            continue
                        lbl_raw = raw_labels[idx]
                        if isinstance(lbl_raw, str):
                            lbl_clean = lbl_raw.strip()
                            if lbl_clean not in cleaned:
                                continue
                            prompt_idx = cleaned.index(lbl_clean)
                            label_str = lbl_clean
                        else:
                            int_idx = int(lbl_raw)
                            if int_idx < 0 or int_idx >= len(cleaned):
                                continue
                            prompt_idx = int_idx
                            label_str = cleaned[prompt_idx]
                        raw_dets.append(
                            OpenVocabDetection(
                                xyxy=(x1, y1, x2, y2),
                                conf=min(1.0, max(0.0, conf)),
                                label=label_str,
                                prompt_index=prompt_idx,
                            )
                        )
        except AppError as exc:
            if exc.code_str == "CV_MODEL_003":
                if self._governor is not None:
                    self._governor.record_oom_shedding(exc)
                self.unload()
            raise
        except Exception as exc:
            if _is_cuda_oom(exc):
                if self._governor is not None:
                    self._governor.record_oom_shedding(exc)
                self.unload()
                raise ov_error("CV_VRAM_002", f"CUDA OOM in edge grounder: {exc}") from exc
            raise ov_error("CV_GROUND_002", f"Edge grounder inference failed: {exc}") from exc

        return filter_and_nms_detections(
            raw_dets,
            (w, h),
            iou_nms=self.iou_nms,
            class_agnostic_nms_iou=self.class_agnostic_nms_iou,
            min_box_area_px=self.min_box_area_px,
            max_box_area_ratio=self.max_box_area_ratio,
            max_detections=self.max_detections,
        )


__all__ = ["DEFAULT_EDGE_GROUNDER_MODEL", "EdgeOpenVocabAdapter", "_preprocess_owlvit_bgr_to_nchw"]
