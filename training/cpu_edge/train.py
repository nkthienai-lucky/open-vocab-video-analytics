"""Train the text-conditioned CPU edge student.

D-FINE-N or D-FINE-S (`--base`; Apache-2.0, COCO head) with every class head replaced by a
projection into the text
space of the OWL-ViT text encoder, so class scores are dot products with prompt embeddings. The
projection is initialised so that, prompted with the 80 COCO names, the model starts out as the
original COCO detector. Targets are COCO and LVIS human boxes merged with OmDet-Turbo
pseudo-labels, with a per-image weight on each class's negative loss term; merge_labels.py builds
them.

Checkpoints are written after every epoch and a run continues from the last one. `python -I`.

    python -I training/cpu_edge/train.py --data <repo>/data/cpu-edge --name dfine_n_text --epochs 24
"""

from __future__ import annotations

import argparse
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

sys.path.append(str(Path(__file__).resolve().parent))
from model import BASES, build_student, text_embeddings  # noqa: E402
from vocabulary import DISTILLED, TRAIN_NAMES  # noqa: E402

SIZES = (448, 512, 576, 640)


def _varifocal_loss(
    self: Any,
    outputs: dict[str, torch.Tensor],
    targets: list[dict[str, torch.Tensor]],
    indices: Any,
    num_boxes: Any,
    log: bool = True,
) -> dict[str, torch.Tensor]:
    """`RTDetrLoss.loss_labels_vfl` with the negative term scaled per image and class."""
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
    target_classes = torch.full(
        src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device
    )
    target_classes[idx] = matched
    target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]
    quality = torch.zeros_like(target_classes, dtype=dtype)
    quality[idx] = ious.to(dtype)
    target_score = quality.unsqueeze(-1) * target

    negative_weight = torch.stack([t["negative_weight"] for t in targets]).unsqueeze(1)
    pred_score = torch.sigmoid(src_logits.detach())
    weight = (
        self.alpha * pred_score.pow(self.gamma) * (1 - target) * negative_weight + target_score
    ).to(dtype)
    loss = F.binary_cross_entropy_with_logits(
        src_logits, target_score, weight=weight, reduction="none"
    )
    return {"loss_vfl": loss.mean(1).sum() * src_logits.shape[1] / num_boxes}


DFineLoss.loss_labels_vfl = _varifocal_loss


def load_targets(data: Path) -> tuple[list[int], dict[int, np.ndarray], np.ndarray]:
    """Image ids, per image rows of `x1, y1, x2, y2, class index` in pixels, negative weights."""
    path = data / "train_targets.npz"
    if not path.is_file():
        raise SystemExit(f"{path} is missing; run merge_labels.py first")
    manifest_ids = [
        int(x)
        for x in (Path(__file__).resolve().parent / "manifest_image_ids.txt").read_text().split()
    ]
    with np.load(path) as stored:
        ids = [int(i) for i in stored["ids"]]
        if ids != manifest_ids:
            raise SystemExit("train_targets.npz was built from another image list")
        offsets, boxes = stored["offsets"], stored["boxes"]
        weights = stored["negative_weights"]
    targets = {i: boxes[offsets[n] : offsets[n + 1]] for n, i in enumerate(ids)}
    return ids, targets, weights


def augment(
    bgr: np.ndarray, boxes: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    h, w = bgr.shape[:2]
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
    return bgr, boxes


class Dataset(torch.utils.data.Dataset):  # type: ignore[type-arg]
    def __init__(
        self, data: Path, ids: list[int], targets: dict[int, np.ndarray], weights: np.ndarray
    ) -> None:
        self.root = data / "train2017"
        self.ids = ids
        self.targets = targets
        self.weights = weights
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, item: tuple[int, int]) -> tuple[torch.Tensor, ...]:
        index, size = item
        image_id = self.ids[index]
        bgr = cv2.imread(str(self.root / f"{image_id:012d}.jpg"), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"cannot decode image {image_id}")
        rng = np.random.default_rng((self.epoch, image_id))
        bgr, boxes = augment(bgr, self.targets[image_id], rng)
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(
            cv2.resize(np.ascontiguousarray(bgr), (size, size), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
        xyxy = boxes[:, :4] / np.asarray([w, h, w, h], dtype=np.float32)
        cxcywh = np.concatenate(
            [(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]], axis=1
        )
        return (
            torch.from_numpy(rgb).permute(2, 0, 1).contiguous(),
            torch.from_numpy(boxes[:, 4].astype(np.int64)),
            torch.from_numpy(cxcywh.astype(np.float32)),
            torch.from_numpy(self.weights[index].copy()),
        )


class MultiScaleBatches(torch.utils.data.Sampler):  # type: ignore[type-arg]
    """Shuffled batches of `(index, size)`: one input size per batch, fixed by epoch and seed."""

    def __init__(self, n: int, batch: int, dataset: Dataset) -> None:
        self.n, self.batch, self.dataset = n, batch, dataset

    def __len__(self) -> int:
        return self.n // self.batch

    def __iter__(self) -> Any:
        rng = np.random.default_rng(1000 + self.dataset.epoch)
        order = rng.permutation(self.n)
        for b in range(len(self)):
            size = int(rng.choice(SIZES))
            yield [(int(i), size) for i in order[b * self.batch : (b + 1) * self.batch]]


def collate(items: list[Any]) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
    images = torch.stack([it[0] for it in items])
    return images, [
        {"class_labels": it[1], "boxes": it[2], "negative_weight": it[3]} for it in items
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base", choices=sorted(BASES), default="nano")
    args = parser.parse_args()
    cv2.setNumThreads(0)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    run_dir = args.data / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    ids, targets, weights = load_targets(args.data)
    n_boxes = sum(len(t) for t in targets.values())
    print(f"{len(ids)} images, {n_boxes} boxes", flush=True)

    model, _holder = build_student(args.data, num_labels=len(TRAIN_NAMES), base=args.base)
    text = text_embeddings(TRAIN_NAMES).to("cuda")
    model.to("cuda").train()
    _holder.text = text

    head_params, backbone_params, other_params = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "class_embed" in name or "enc_score_head" in name or "denoising_class_embed" in name:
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
    dataset = Dataset(args.data, ids, targets, weights)
    sampler = MultiScaleBatches(len(ids), args.batch, dataset)
    steps_per_epoch = len(sampler)
    total_steps = steps_per_epoch * args.epochs
    warmup = 500

    def schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    start_epoch, step = 0, 0
    checkpoint_path = run_dir / "checkpoint.pt"
    if checkpoint_path.is_file():
        state = torch.load(checkpoint_path, map_location="cuda", weights_only=True)
        if state["epochs"] != args.epochs or state["batch"] != args.batch:
            raise SystemExit("checkpoint was written with other --epochs or --batch")
        model.load_state_dict(state["model"])
        ema = state["ema"]
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, step = state["epoch"], state["step"]
        print(f"resuming after epoch {start_epoch}", flush=True)

    for epoch in range(start_epoch, args.epochs):
        dataset.epoch = epoch
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=args.workers,
            collate_fn=collate,
            pin_memory=True,
        )
        t0 = time.perf_counter()
        running, seen = 0.0, 0
        for images, labels in loader:
            x = images.to("cuda", non_blocking=True).float() / 255.0
            labels = [{k: v.to("cuda") for k, v in lab.items()} for lab in labels]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(pixel_values=x, labels=labels).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            scheduler.step()
            step += 1
            decay = min(0.9995, (1 + step) / (10 + step))
            with torch.no_grad():
                for key, value in model.state_dict().items():
                    if value.dtype.is_floating_point:
                        ema[key].lerp_(value, 1 - decay)
                    else:
                        ema[key].copy_(value)
            running += float(loss.detach())
            seen += 1
            if seen % 100 == 0:
                rate = seen * args.batch / (time.perf_counter() - t0)
                print(
                    f"epoch {epoch + 1} {seen}/{steps_per_epoch}  loss {running / seen:.3f}  "
                    f"{rate:.0f} img/s",
                    flush=True,
                )
        state = {
            "model": model.state_dict(),
            "ema": ema,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch + 1,
            "step": step,
            "epochs": args.epochs,
            "batch": args.batch,
        }
        tmp = checkpoint_path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(checkpoint_path)
        print(
            f"epoch {epoch + 1}/{args.epochs} done in {time.perf_counter() - t0:.0f} s, "
            f"mean loss {running / max(1, seen):.3f}",
            flush=True,
        )

    torch.save(
        {
            "model": ema,
            "names": TRAIN_NAMES,
            "distilled": DISTILLED,
            "args": vars(args) | {"data": str(args.data)},
        },
        run_dir / "final.pt",
    )
    print(f"saved {run_dir / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()
