"""Train the text-conditioned CPU edge student.

D-FINE-N (Apache-2.0, COCO weights) with every class head replaced by a projection into the text
space of the OWL-ViT text encoder, so class scores are dot products with prompt embeddings. The
projection is initialised so that, prompted with the 80 COCO names, the model starts out as the
original COCO detector. Targets are COCO human boxes for the COCO names and OmDet-Turbo
pseudo-labels for the distilled names (see vocabulary.py).

Checkpoints are written after every epoch and a run continues from the last one. `python -I`.

    python -I training/cpu_edge/train.py --data <repo>/data/cpu-edge --name dfine_n_text --epochs 24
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

sys.path.append(str(Path(__file__).resolve().parent))
from model import build_student, text_embeddings  # noqa: E402
from vocabulary import COCO, DISTILLED, TRAIN_NAMES  # noqa: E402

TEACHER_MIN_SCORE = 0.35
TEACHER_GT_OVERLAP = 0.70
SIZES = (448, 512, 576, 640)


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    out: np.ndarray = inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)
    return out


def load_targets(data: Path) -> tuple[list[int], dict[int, np.ndarray]]:
    """Image ids and, per image, rows of `x1, y1, x2, y2, class index` in pixels."""
    here = Path(__file__).resolve().parent
    ids = [int(x) for x in (here / "manifest_image_ids.txt").read_text().split()]
    wanted = set(ids)
    coco = json.loads((data / "annotations" / "instances_train2017.json").read_text())
    category_index = {c: i for i, c in enumerate(sorted(c["id"] for c in coco["categories"]))}
    assert len(category_index) == len(COCO)
    gt: dict[int, list[list[float]]] = {i: [] for i in ids}
    for ann in coco["annotations"]:
        image_id = int(ann["image_id"])
        if image_id not in wanted or ann.get("iscrowd"):
            continue
        x, y, w, h = ann["bbox"]
        if w < 2 or h < 2:
            continue
        gt[image_id].append([x, y, x + w, y + h, category_index[ann["category_id"]]])
    del coco

    targets = {i: np.asarray(gt[i], dtype=np.float32).reshape(-1, 5) for i in ids}
    seen = 0
    with (data / "teacher_labels.jsonl").open() as fh:
        for line in fh:
            row = json.loads(line)
            image_id = int(row["id"])
            if image_id not in wanted:
                continue
            seen += 1
            boxes = np.asarray(row["boxes"], dtype=np.float32).reshape(-1, 6)
            boxes = boxes[boxes[:, 4] >= TEACHER_MIN_SCORE]
            if len(boxes) and len(targets[image_id]):
                overlap = _iou_matrix(boxes[:, :4], targets[image_id][:, :4]).max(axis=1)
                boxes = boxes[overlap < TEACHER_GT_OVERLAP]
            if len(boxes):
                extra = np.concatenate([boxes[:, :4], boxes[:, 5:6] + len(COCO)], axis=1)
                targets[image_id] = np.concatenate([targets[image_id], extra], axis=0)
    if seen < len(ids):
        raise RuntimeError(f"teacher labels cover {seen} of {len(ids)} manifest images")
    return ids, targets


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
    def __init__(self, data: Path, ids: list[int], targets: dict[int, np.ndarray]) -> None:
        self.root = data / "train2017"
        self.ids = ids
        self.targets = targets
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, item: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    return images, [{"class_labels": it[1], "boxes": it[2]} for it in items]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cv2.setNumThreads(0)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    run_dir = args.data / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    ids, targets = load_targets(args.data)
    n_boxes = sum(len(t) for t in targets.values())
    n_distilled = sum(int((t[:, 4] >= len(COCO)).sum()) for t in targets.values())
    print(f"{len(ids)} images, {n_boxes} boxes, {n_distilled} from the teacher", flush=True)

    model, _holder = build_student(args.data, num_labels=len(TRAIN_NAMES))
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
    dataset = Dataset(args.data, ids, targets)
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
