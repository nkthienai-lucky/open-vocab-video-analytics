"""Dump the OWL-ViT v1 base/32 teacher's proposals and region embeddings for the distillation.

Per image: the highest-objectness boxes after class-agnostic NMS, each with the teacher's L2
normalised class embedding (512-d, the text space of the runtime text encoder), its objectness (the
maximum probability over the TRAINING names only) and the best training name. GPU, fp16, batched,
parallel JPEG decoding; the output is one compressed-free `.npz` per set, written atomically.

    python -I training/cpu_edge/distill_teacher.py --data <repo>/data/cpu-edge --set manifest
    python -I training/cpu_edge/distill_teacher.py --data <repo>/data/cpu-edge --set lvis_val
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import nms
from transformers import AutoTokenizer, OwlViTForObjectDetection

TEACHER = "google/owlvit-base-patch32"
TEMPLATE = "a photo of a {}"
SIZE = 768
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
NMS_IOU = 0.7
MIN_OBJECTNESS = 0.02
MAX_BOXES = 100
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


class Images(torch.utils.data.Dataset):  # type: ignore[type-arg]
    def __init__(self, paths: list[Path]) -> None:
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        bgr = cv2.imread(str(self.paths[index]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"cannot decode {self.paths[index]}")
        rgb = cv2.cvtColor(
            cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB
        )
        return torch.from_numpy(rgb).permute(2, 0, 1).contiguous()


def text_features(model: OwlViTForObjectDetection, names: list[str], device: str) -> torch.Tensor:
    tokenizer = AutoTokenizer.from_pretrained(TEACHER, local_files_only=True)
    out = []
    for i in range(0, len(names), 256):
        enc = tokenizer(
            [TEMPLATE.format(n) for n in names[i : i + 256]],
            padding="max_length",
            max_length=16,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            pooled = model.owlvit.text_model(**enc).pooler_output
            out.append(model.owlvit.text_projection(pooled).float())
    return torch.cat(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--set", choices=("manifest", "lvis_val"), required=True)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    cv2.setNumThreads(1)

    split = json.loads((REPO / "eval" / "davis_quality" / "split_unseen_names.json").read_text())
    names: list[str] = split["train_names"]
    if args.set == "manifest":
        ids = [int(x) for x in (HERE / "manifest_image_ids.txt").read_text().split()]
        root = args.data / "train2017"
    else:
        lvis = json.loads((REPO / "data" / "raw" / "lvis" / "lvis_v1_val.json").read_text())
        ids = sorted(int(im["id"]) for im in lvis["images"] if "/val2017/" in im["coco_url"])
        root = args.data / "val2017"
    if args.limit:
        ids = ids[: args.limit]
    out_path = args.data / f"teacher_{args.set}.npz"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists")

    device = "cuda"
    model = (
        OwlViTForObjectDetection.from_pretrained(
            TEACHER, local_files_only=True, attn_implementation="sdpa", dtype=torch.float16
        )
        .to(device)
        .eval()
    )
    text = text_features(model, names, device).half()
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1) * 255
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1) * 255

    loader = torch.utils.data.DataLoader(
        Images([root / f"{i:012d}.jpg" for i in ids]),
        batch_size=args.batch,
        num_workers=args.workers,
        prefetch_factor=4,
    )
    boxes_all: list[np.ndarray] = []
    obj_all: list[np.ndarray] = []
    cls_all: list[np.ndarray] = []
    emb_all: list[np.ndarray] = []
    counts: list[int] = []
    t0 = time.perf_counter()
    done = 0
    with torch.inference_mode():
        for pixels in loader:
            x = ((pixels.to(device, non_blocking=True).float() - mean) / std).half()
            feature_map, _ = model.image_embedder(pixel_values=x)
            b, h, w, c = feature_map.shape
            feats = feature_map.reshape(b, h * w, c)
            pred_boxes = model.box_predictor(feats, feature_map)  # cxcywh in 0..1
            query = text.unsqueeze(0).expand(b, -1, -1)
            logits, embeds = model.class_predictor(feats, query, None)
            prob = logits.float().sigmoid()
            obj, best = prob.max(-1)
            centre, size = pred_boxes[..., :2].float(), pred_boxes[..., 2:].float()
            xyxy = torch.cat([centre - size / 2, centre + size / 2], dim=-1).clamp(0, 1)
            for i in range(b):
                keep = nms(xyxy[i], obj[i], NMS_IOU)
                keep = keep[obj[i][keep] >= MIN_OBJECTNESS][:MAX_BOXES]
                boxes_all.append(xyxy[i][keep].cpu().numpy().astype(np.float32))
                obj_all.append(obj[i][keep].cpu().numpy().astype(np.float16))
                cls_all.append(best[i][keep].cpu().numpy().astype(np.int16))
                emb_all.append(embeds[i][keep].cpu().numpy().astype(np.float16))
                counts.append(int(len(keep)))
            done += b
            if (done // args.batch) % 40 == 0:
                print(
                    f"{done}/{len(ids)}  {done / (time.perf_counter() - t0):.0f} img/s", flush=True
                )
    seconds = time.perf_counter() - t0
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(
        tmp,
        ids=np.asarray(ids, dtype=np.int64),
        offsets=offsets,
        boxes=np.concatenate(boxes_all),
        objectness=np.concatenate(obj_all),
        best_name=np.concatenate(cls_all),
        embeds=np.concatenate(emb_all),
    )
    os.replace(tmp, out_path)
    print(
        f"{len(ids)} images, {offsets[-1]} boxes, {seconds:.0f} s, {len(ids) / seconds:.1f} img/s "
        f"-> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    sys.exit(main())
