"""ViLD-style distillation of the CPU edge student from OWL-ViT v1 base/32 region embeddings.

Warm start from the phase 2.13 student. Targets (`distill_targets.py`) are human boxes and teacher
proposals, each with the teacher's region embedding in the text space of the runtime text encoder;
matched queries are trained to reproduce it (cosine loss) besides the usual D-FINE losses, and the
encoder selects its queries by a prompt-independent objectness. Checkpoints every `--ckpt-steps`
steps and at every epoch end; a run resumes from the last one, in the middle of an epoch if need be.
`python -I`.

    python -I training/cpu_edge/train_distill.py --data <repo>/data/cpu-edge --name distill_full \
        --epochs 10 --batch 32
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers.image_transforms import center_to_corners_format
from transformers.loss.loss_d_fine import DFineLoss
from transformers.loss.loss_for_object_detection import box_iou

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.append(str(HERE))
from model import BASES, build_student, text_embeddings  # noqa: E402

SIZES = (448, 512, 576, 640)
CROP_EMBED_MIN_KEPT = 0.7  # a box cut by the crop keeps its teacher embedding above this fraction
EMBED_WEIGHT = 2.0
_STATE: dict[str, Any] = {"holder": None, "embed_weight": EMBED_WEIGHT}


def _distill_loss(
    self: Any,
    outputs: dict[str, torch.Tensor],
    targets: list[dict[str, torch.Tensor]],
    indices: Any,
    num_boxes: Any,
    log: bool = True,
) -> dict[str, torch.Tensor]:
    """`RTDetrLoss.loss_labels_vfl` with a per image and class negative weight and a per target
    quality weight, plus the embedding loss on the queries matched in the last decoder layer."""
    idx = self._get_source_permutation_idx(indices)
    src_boxes = outputs["pred_boxes"][idx]
    target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices, strict=True)])
    ious, _ = box_iou(
        center_to_corners_format(src_boxes.detach()), center_to_corners_format(target_boxes)
    )
    ious = torch.diag(ious)

    src_logits = outputs["logits"]
    dtype = src_logits.dtype
    matched = torch.cat([t["class_labels"][i] for t, (_, i) in zip(targets, indices, strict=True)])
    quality_weight = torch.cat(
        [t["score_weight"][i] for t, (_, i) in zip(targets, indices, strict=True)]
    )
    target_classes = torch.full(
        src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device
    )
    target_classes[idx] = matched
    target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]
    quality = torch.zeros_like(target_classes, dtype=dtype)
    quality[idx] = (ious * quality_weight).to(dtype)
    target_score = quality.unsqueeze(-1) * target

    negative_weight = torch.stack([t["negative_weight"] for t in targets]).unsqueeze(1)
    pred_score = torch.sigmoid(src_logits.detach())
    weight = (
        self.alpha * pred_score.pow(self.gamma) * (1 - target) * negative_weight + target_score
    ).to(dtype)
    loss = F.binary_cross_entropy_with_logits(
        src_logits, target_score, weight=weight, reduction="none"
    )
    out = {"loss_vfl": loss.mean(1).sum() * src_logits.shape[1] / num_boxes}

    holder = _STATE["holder"]
    if "auxiliary_outputs" in outputs and holder is not None and holder.record:
        embeds = holder.embeds[-1]
        meta = outputs.get("denoising_meta_values")
        if meta is not None:
            embeds = embeds[:, int(meta["dn_num_split"][0]) :]
        student = embeds[idx].float()
        teacher = torch.cat([t["embeds"][i] for t, (_, i) in zip(targets, indices, strict=True)])
        has = torch.cat([t["has_embed"][i] for t, (_, i) in zip(targets, indices, strict=True)])
        cos = F.cosine_similarity(student, teacher.float(), dim=-1)
        out["loss_embed"] = ((1 - cos) * has).sum() / has.sum().clamp(min=1)
    return out


_original_init = DFineLoss.__init__


def _init_with_embed_weight(self: Any, config: Any) -> None:
    _original_init(self, config)
    self.weight_dict["loss_embed"] = _STATE["embed_weight"]


DFineLoss.loss_labels_vfl = _distill_loss
DFineLoss.__init__ = _init_with_embed_weight


def load_targets(data: Path) -> dict[str, Any]:
    path = data / "train_targets_distill.npz"
    if not path.is_file():
        raise SystemExit(f"{path} is missing; run distill_targets.py first")
    manifest_ids = [int(x) for x in (HERE / "manifest_image_ids.txt").read_text().split()]
    with np.load(path) as stored:
        out = {k: stored[k] for k in stored.files}
    if [int(i) for i in out["ids"]] != manifest_ids:
        raise SystemExit("targets were built from another image list")
    return out


def augment(
    bgr: np.ndarray, boxes: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Crop, flip, colour, blur. Returns image, boxes, indices of kept rows, embedding-valid mask."""
    h, w = bgr.shape[:2]
    rows = np.arange(len(boxes))
    valid = np.ones(len(boxes), dtype=bool)
    if rng.random() < 0.6:
        cw = int(w * rng.uniform(0.55, 1.0))
        ch = int(h * rng.uniform(0.55, 1.0))
        x0 = int(rng.integers(0, w - cw + 1))
        y0 = int(rng.integers(0, h - ch + 1))
        clipped = boxes.copy()
        clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]] - x0, 0, cw)
        clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]] - y0, 0, ch)
        before = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        after = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
        keep = (after > 0.35 * before) & (after > 16)
        if keep.any() or not len(boxes):
            bgr = bgr[y0 : y0 + ch, x0 : x0 + cw]
            valid = (after >= CROP_EMBED_MIN_KEPT * before)[keep]
            rows = rows[keep]
            boxes = clipped[keep]
            h, w = ch, cw
    if rng.random() < 0.5:
        bgr = bgr[:, ::-1]
        boxes = boxes.copy()
        boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
    if rng.random() < 0.5:
        hsv = cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= rng.uniform(0.6, 1.4)
        hsv[..., 2] = hsv[..., 2] * rng.uniform(0.6, 1.4) + rng.uniform(-20, 20)
        bgr = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.15:
        k = int(rng.integers(3, 8))
        kernel = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[k // 2, :] = 1.0 / k
        else:
            kernel[:, k // 2] = 1.0 / k
        bgr = cv2.filter2D(np.ascontiguousarray(bgr), -1, kernel)
    return bgr, boxes, rows, valid


class Dataset(torch.utils.data.Dataset):  # type: ignore[type-arg]
    def __init__(self, data: Path, targets: dict[str, Any]) -> None:
        self.root = data / "train2017"
        self.ids = [int(i) for i in targets["ids"]]
        self.offsets = targets["offsets"]
        self.rows = targets["boxes"]  # x1 y1 x2 y2 class weight
        self.embed_index = targets["embed_index"]
        self.neg = targets["negative_weights"]
        self.embeds = np.load(data / "teacher_manifest_embeds.npy", mmap_mode="r")
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, item: tuple[int, int]) -> dict[str, Any]:
        index, size = item
        image_id = self.ids[index]
        bgr = cv2.imread(str(self.root / f"{image_id:012d}.jpg"), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"cannot decode image {image_id}")
        lo, hi = int(self.offsets[index]), int(self.offsets[index + 1])
        rows = self.rows[lo:hi]
        embed_index = self.embed_index[lo:hi]
        rng = np.random.default_rng((self.epoch, image_id))
        bgr, boxes, kept, valid = augment(bgr, rows[:, :4].copy(), rng)
        rows, embed_index = rows[kept], embed_index[kept]
        has = (embed_index >= 0) & valid
        embeds = np.zeros((len(rows), 512), dtype=np.float16)
        if has.any():
            embeds[has] = self.embeds[embed_index[has]]
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(
            cv2.resize(np.ascontiguousarray(bgr), (size, size), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
        xyxy = boxes / np.asarray([w, h, w, h], dtype=np.float32)
        cxcywh = np.concatenate(
            [(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]], axis=1
        )
        return {
            "image": torch.from_numpy(rgb).permute(2, 0, 1).contiguous(),
            "class_labels": torch.from_numpy(rows[:, 4].astype(np.int64)),
            "boxes": torch.from_numpy(cxcywh.astype(np.float32)),
            "score_weight": torch.from_numpy(rows[:, 5].astype(np.float32)),
            "embeds": torch.from_numpy(embeds),
            "has_embed": torch.from_numpy(has.astype(np.float32)),
            "negative_weight": torch.from_numpy(self.neg[index].astype(np.float32)),
        }


class MultiScaleBatches(torch.utils.data.Sampler):  # type: ignore[type-arg]
    """Shuffled batches of `(index, size)`, one input size per batch, fixed by epoch and seed."""

    def __init__(self, n: int, batch: int, dataset: Dataset) -> None:
        self.n, self.batch, self.dataset = n, batch, dataset
        self.start = 0

    def __len__(self) -> int:
        return self.n // self.batch - self.start

    def __iter__(self) -> Any:
        rng = np.random.default_rng(1000 + self.dataset.epoch)
        order = rng.permutation(self.n)
        for b in range(self.n // self.batch):
            size = int(rng.choice(SIZES))
            if b >= self.start:
                yield [(int(i), size) for i in order[b * self.batch : (b + 1) * self.batch]]


def collate(items: list[dict[str, Any]]) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
    images = torch.stack([it["image"] for it in items])
    labels = [{k: v for k, v in it.items() if k != "image"} for it in items]
    return images, labels


def init_from_checkpoint(model: Any, path: Path) -> dict[str, Any]:
    """Load the phase 2.13 student; the denoising label embedding only for its 213 names."""
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    own = model.state_dict()
    loaded, skipped = [], []
    for key, value in state.items():
        if key in own and own[key].shape == value.shape:
            own[key] = value
            loaded.append(key)
        elif key in own and "denoising_class_embed" in key:
            own[key][: value.shape[0] - 1] = value[:-1]
            own[key][-1] = value[-1]
            loaded.append(key + " (rows)")
        else:
            skipped.append(key)
    model.load_state_dict(own)
    return {"loaded": len(loaded), "skipped": skipped}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--embed-weight", type=float, default=EMBED_WEIGHT)
    parser.add_argument("--init", type=Path, default=None, help="phase 2.13 final.pt")
    parser.add_argument("--ckpt-steps", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=0, help="stop early (sanity runs)")
    args = parser.parse_args()
    cv2.setNumThreads(0)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    _STATE["embed_weight"] = args.embed_weight

    split = json.loads((REPO / "eval" / "davis_quality" / "split_unseen_names.json").read_text())
    names: list[str] = split["train_names"]
    run_dir = args.data / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    targets = load_targets(args.data)
    if str(targets["names_sha256"]) != split["train_names_sha256"]:
        raise SystemExit("targets were built for another vocabulary")
    print(f"{len(targets['ids'])} images, {len(targets['boxes'])} targets, {len(names)} names",
          flush=True)

    model, holder = build_student(
        args.data, num_labels=len(names), base="nano", objectness_selector=True
    )
    init_report = None
    if args.init is not None:
        init_report = init_from_checkpoint(model, args.init)
        print(f"init {args.init}: {init_report['loaded']} tensors, skipped {init_report['skipped']}",
              flush=True)
    text_path = args.data / "train_names_text.pt"
    if text_path.is_file():
        text = torch.load(text_path, map_location="cpu", weights_only=True)
    else:
        text = text_embeddings(names)
        torch.save(text, text_path)
    model.to("cuda").train()
    holder.text = text.to("cuda")
    holder.record = args.embed_weight > 0
    _STATE["holder"] = holder

    head_params, backbone_params, other_params = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            "class_embed" in name
            or "enc_score_head" in name
            or "denoising_class_embed" in name
        ):
            head_params.append(param)
        elif ".backbone." in name:
            backbone_params.append(param)
        else:
            other_params.append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.lr * 2},
            {"params": backbone_params, "lr": args.lr * 0.5},
            {"params": other_params, "lr": args.lr},
        ],
        weight_decay=1e-4,
    )
    dataset = Dataset(args.data, targets)
    sampler = MultiScaleBatches(len(dataset), args.batch, dataset)
    steps_per_epoch = len(dataset) // args.batch
    total_steps = steps_per_epoch * args.epochs
    warmup = 300

    def schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    start_epoch, step, start_batch = 0, 0, 0
    checkpoint_path = run_dir / "checkpoint.pt"
    if checkpoint_path.is_file():
        state = torch.load(checkpoint_path, map_location="cuda", weights_only=True)
        if state["epochs"] != args.epochs or state["batch"] != args.batch:
            raise SystemExit("checkpoint was written with other --epochs or --batch")
        model.load_state_dict(state["model"])
        ema = state["ema"]
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, step, start_batch = state["epoch"], state["step"], state["batch_in_epoch"]
        print(f"resuming at epoch {start_epoch + 1}, batch {start_batch}, step {step}", flush=True)

    def save(epoch: int, batch_in_epoch: int) -> None:
        state = {
            "model": model.state_dict(),
            "ema": ema,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "batch_in_epoch": batch_in_epoch,
            "step": step,
            "epochs": args.epochs,
            "batch": args.batch,
        }
        tmp = checkpoint_path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(checkpoint_path)

    log_path = run_dir / "metrics.jsonl"
    for epoch in range(start_epoch, args.epochs):
        dataset.epoch = epoch
        sampler.start = start_batch if epoch == start_epoch else 0
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=args.workers,
            collate_fn=collate,
            prefetch_factor=4,
            persistent_workers=False,
        )
        t0 = time.perf_counter()
        running: dict[str, float] = {}
        seen = 0
        batch_in_epoch = sampler.start
        for images, labels in loader:
            x = images.to("cuda", non_blocking=True).float() / 255.0
            labels = [{k: v.to("cuda") for k, v in lab.items()} for lab in labels]
            holder.embeds.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(pixel_values=x, labels=labels)
            loss = out.loss
            holder.embeds.clear()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            scheduler.step()
            step += 1
            batch_in_epoch += 1
            decay = min(0.9995, (1 + step) / (10 + step))
            with torch.no_grad():
                live = model.state_dict()
                floats = [k for k, v in live.items() if v.dtype.is_floating_point]
                torch._foreach_lerp_([ema[k] for k in floats], [live[k] for k in floats], 1 - decay)
                for key in live:
                    if not live[key].dtype.is_floating_point:
                        ema[key].copy_(live[key])
            parts = {"loss": float(loss.detach())}
            for k in ("loss_vfl", "loss_embed", "loss_bbox", "loss_giou"):
                if k in out.loss_dict:
                    parts[k] = float(out.loss_dict[k].detach())
            for k, v in parts.items():
                running[k] = running.get(k, 0.0) + v
            seen += 1
            if seen % 50 == 0:
                rate = seen * args.batch / (time.perf_counter() - t0)
                row = {
                    "epoch": epoch + 1,
                    "batch": batch_in_epoch,
                    "step": step,
                    "img_per_s": round(rate, 1),
                    **{k: round(v / seen, 4) for k, v in running.items()},
                }
                print(json.dumps(row), flush=True)
                with log_path.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
            if step % args.ckpt_steps == 0:
                save(epoch, batch_in_epoch)
            if args.max_steps and step >= args.max_steps:
                print("stopping early (--max-steps)", flush=True)
                return
        save(epoch + 1, 0)
        start_batch = 0
        print(
            f"epoch {epoch + 1}/{args.epochs} done in {time.perf_counter() - t0:.0f} s, "
            f"mean loss {running.get('loss', 0.0) / max(1, seen):.3f}",
            flush=True,
        )

    torch.save(
        {
            "model": ema,
            "names": names,
            "names_sha256": split["train_names_sha256"],
            "args": vars(args) | {"data": str(args.data), "init": str(args.init)},
            "objectness_selector": True,
            "init_report": init_report,
        },
        run_dir / "final.pt",
    )
    print(f"saved {run_dir / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()
