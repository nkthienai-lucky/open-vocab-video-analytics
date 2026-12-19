"""The student: D-FINE (nano or small) with text-conditioned class heads."""

from __future__ import annotations

import types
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
    """The prompt embeddings `[K, 512]` every head of one model scores against.

    With `record` set, the decoder heads append their region embeddings (before the dot product
    with the prompts) to `embeds`, in call order: the last entry is the last decoder layer.
    """

    text: torch.Tensor
    record: bool = False

    def __init__(self) -> None:
        self.embeds: list[torch.Tensor] = []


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
        embed = self.proj(hidden)
        if self._holder.record:
            self._holder.embeds.append(embed)
        out: torch.Tensor = embed @ text.to(hidden.dtype).T
        return out


class _SelectedLogits:
    """The encoder logits of every anchor, computed only for the anchors that are gathered.

    D-FINE reads `enc_score_head(memory)` in exactly two ways: `.max(-1).values` to choose its
    queries and `.gather(dim=1, index=...)` to take their logits. Materialising `[B, anchors,
    prompts]` is what makes a ~1200-name vocabulary unaffordable in training, so this object keeps
    the hidden states and the objectness and answers those two calls.
    """

    def __init__(self, head: ObjectnessSelectorHead, hidden: torch.Tensor) -> None:
        self._head = head
        self._hidden = hidden
        self._objectness = head.obj(hidden)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (*self._hidden.shape[:2], int(self._head._holder.text.shape[0]))

    def max(self, dim: int) -> Any:
        if dim not in (-1, 2):
            raise NotImplementedError("only max over the prompts is supported")
        return types.SimpleNamespace(values=self._objectness.squeeze(-1))

    def gather(self, dim: int, index: torch.Tensor) -> torch.Tensor:
        if dim != 1:
            raise NotImplementedError("only gather over the anchors is supported")
        rows = index[..., 0]
        hidden = self._hidden.gather(1, rows.unsqueeze(-1).expand(-1, -1, self._hidden.shape[-1]))
        objectness = self._objectness.gather(1, rows.unsqueeze(-1))
        text = self._head._holder.text
        t = self._head.proj(hidden) @ text.to(hidden.dtype).T
        out: torch.Tensor = t + (objectness - t.max(dim=-1, keepdim=True).values.detach())
        return out


class ObjectnessSelectorHead(nn.Module):
    """Encoder head whose best-over-prompts score is a prompt-independent objectness logit.

    D-FINE picks its decoder queries by the maximum class logit of every encoder anchor, so with
    a handful of prompts it proposes only what looks like one of them. Here the maximum over the
    prompts is replaced by `obj(h)`: row `k` of an anchor is `t_k + (o - max_j t_j)` (the shift is a
    constant per anchor, so the ranking of the prompts is untouched and the maximum is exactly
    `o`). The same queries are proposed whatever the prompts are; the encoder auxiliary loss on the
    gathered queries trains `o`. See `_SelectedLogits` for why this returns a lazy object.
    """

    def __init__(self, text_head: TextHead, hidden: int) -> None:
        super().__init__()
        self.proj = text_head.proj
        object.__setattr__(self, "_holder", text_head._holder)
        self.obj = nn.Linear(hidden, 1)
        nn.init.zeros_(self.obj.weight)
        nn.init.constant_(self.obj.bias, -3.0)

    def forward(self, hidden: torch.Tensor) -> Any:
        return _SelectedLogits(self, hidden)


def _head_from_linear(linear: nn.Linear, pinv: torch.Tensor, holder: TextHolder) -> TextHead:
    # With T the COCO text embeddings and pinv its pseudo-inverse, T @ (P h + q) == W h + b.
    with torch.no_grad():
        return TextHead(pinv @ linear.weight.float(), pinv @ linear.bias.float(), holder)


def build_student(
    data: Path, *, num_labels: int, base: str = "nano", objectness_selector: bool = False
) -> tuple[Any, TextHolder]:
    """D-FINE with text heads, initialised from the COCO checkpoint of `base`.

    `objectness_selector` swaps the encoder head for `ObjectnessSelectorHead`.
    """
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
    enc_head = _head_from_linear(coco_model.model.enc_score_head, pinv, holder)
    if objectness_selector:
        enc_head = ObjectnessSelectorHead(enc_head, model.config.d_model)
    model.model.enc_score_head = enc_head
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
