"""The student: D-FINE (nano or small) with text-conditioned class heads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoTokenizer, DFineForObjectDetection, OwlViTModel

# Base detectors, both Apache-2.0, both with a COCO-80 head: (model id, revision).
BASES = {
    "nano": ("ustc-community/dfine-nano-coco", "066438d3d8f0da137a37b38fdf3368fd4afceced"),
    "small": ("ustc-community/dfine-small-obj2coco", "2b548d12a7623d674bb2aa2bf24022ce090b7736"),
}
TEXT_MODEL = "google/owlvit-base-patch32"
TEXT_TEMPLATE = "a photo of a {}"


def text_embeddings(names: list[str]) -> torch.Tensor:
    """L2-normalised OWL-ViT text embeddings of `names` in the student's prompt template."""
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL, local_files_only=True)
    model = OwlViTModel.from_pretrained(TEXT_MODEL, local_files_only=True).eval()
    encoded = tokenizer(
        [TEXT_TEMPLATE.format(n) for n in names],
        padding="max_length",
        max_length=16,
        truncation=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        out = model.text_model(**encoded).pooler_output
        embeds = model.text_projection(out)
    return nn.functional.normalize(embeds.float(), dim=-1).clone()


class TextHolder:
    """The prompt embeddings `[K, 512]` every head of one model scores against."""

    text: torch.Tensor


class TextHead(nn.Module):
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, holder: TextHolder) -> None:
        super().__init__()
        self.proj = nn.Linear(weight.shape[1], weight.shape[0])
        with torch.no_grad():
            self.proj.weight.copy_(weight)
            self.proj.bias.copy_(bias)
        object.__setattr__(self, "_holder", holder)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        text = self._holder.text
        out: torch.Tensor = self.proj(hidden) @ text.to(hidden.dtype).T
        return out


def _head_from_linear(linear: nn.Linear, pinv: torch.Tensor, holder: TextHolder) -> TextHead:
    # With T the COCO text embeddings and pinv its pseudo-inverse, T @ (P h + q) == W h + b.
    with torch.no_grad():
        return TextHead(pinv @ linear.weight.float(), pinv @ linear.bias.float(), holder)


def build_student(data: Path, *, num_labels: int, base: str = "nano") -> tuple[Any, TextHolder]:
    """D-FINE with text heads, initialised from the COCO checkpoint of `base`."""
    from vocabulary import COCO

    cache = str(data / "hf")
    model_id, revision = BASES[base]
    coco_model = DFineForObjectDetection.from_pretrained(
        model_id, revision=revision, cache_dir=cache
    )
    model = DFineForObjectDetection.from_pretrained(
        model_id,
        revision=revision,
        cache_dir=cache,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
    )
    coco_text = text_embeddings(COCO)
    pinv = torch.linalg.pinv(coco_text.double()).float()
    holder = TextHolder()
    holder.text = coco_text

    decoder = model.model.decoder
    heads = nn.ModuleList(
        [_head_from_linear(layer, pinv, holder) for layer in coco_model.model.decoder.class_embed]
    )
    decoder.class_embed = heads
    model.class_embed = heads
    model.model.enc_score_head = _head_from_linear(coco_model.model.enc_score_head, pinv, holder)
    if model.config.num_denoising > 0:
        with torch.no_grad():
            source = coco_model.model.denoising_class_embed.weight
            target = model.model.denoising_class_embed.weight
            target[: len(COCO)].copy_(source[: len(COCO)])
    return model, holder


class ExportWrapper(nn.Module):
    """`(pixel_values [1,3,S,S] in 0..1 RGB, text_embeds [K,512]) -> (scores [1,Q,K], boxes)`."""

    def __init__(self, model: Any, holder: TextHolder) -> None:
        super().__init__()
        self.model = model
        self._holder = holder

    def forward(
        self, pixel_values: torch.Tensor, text_embeds: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._holder.text = text_embeds
        out = self.model(pixel_values=pixel_values)
        return out.logits.sigmoid(), out.pred_boxes
