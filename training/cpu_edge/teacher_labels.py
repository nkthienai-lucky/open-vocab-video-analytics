"""Pseudo-label the manifest images with the OmDet-Turbo teacher for the distilled class names.

Resumable: labels are appended to a JSONL file and images already in it are skipped. Needs `timm`;
run with `python -I` from an environment that has it.

    python -I training/cpu_edge/teacher_labels.py --data <repo>/data/cpu-edge
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import torch
from torchvision.ops import batched_nms
from transformers import AutoProcessor, OmDetTurboForObjectDetection

MODEL = "omlab/omdet-turbo-swin-tiny-hf"
REVISION = "0baefcd002897ce30b1f5e840591fe0e7b99d3fb"
SCORE_FLOOR = 0.25
NMS_IOU = 0.5
MAX_BOXES = 40


def load_vocabulary() -> Any:
    namespace: dict[str, Any] = {}
    exec((Path(__file__).resolve().parent / "vocabulary.py").read_text(), namespace)
    return namespace


class Images(torch.utils.data.Dataset):  # type: ignore[type-arg]
    def __init__(self, root: Path, ids: list[int]) -> None:
        self.root = root
        self.ids = ids

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[int, torch.Tensor, int, int]:
        image_id = self.ids[index]
        bgr = cv2.imread(str(self.root / f"{image_id:012d}.jpg"), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"cannot decode image {image_id}")
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(bgr, (640, 640)), cv2.COLOR_BGR2RGB)
        return image_id, torch.from_numpy(rgb).permute(2, 0, 1).contiguous(), h, w


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    cv2.setNumThreads(1)

    here = Path(__file__).resolve().parent
    ids = [int(x) for x in (here / "manifest_image_ids.txt").read_text().split()]
    out_path = args.data / "teacher_labels.jsonl"
    done: set[int] = set()
    if out_path.is_file():
        valid: list[str] = []
        for line in out_path.read_text().splitlines():
            try:
                done.add(int(json.loads(line)["id"]))
            except (ValueError, KeyError):
                continue
            valid.append(line)
        out_path.write_text("".join(f"{line}\n" for line in valid))
    todo = [i for i in ids if i not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(done)} labelled, {len(todo)} to do", flush=True)
    if not todo:
        return

    vocabulary = load_vocabulary()
    names = vocabulary["TRAIN_NAMES"]
    n_coco = len(vocabulary["COCO"])
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = OmDetTurboForObjectDetection.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True
    )
    model = model.to("cuda").eval()
    mean = torch.tensor(processor.image_processor.image_mean, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(processor.image_processor.image_std, device="cuda").view(1, 3, 1, 1)

    text_cache: dict[int, dict[str, Any]] = {}

    def text_inputs(batch: int) -> dict[str, Any]:
        if batch not in text_cache:
            dummy = [torch.zeros(3, 640, 640, dtype=torch.uint8)] * batch
            encoded = processor(images=dummy, text=[names] * batch, return_tensors="pt")
            encoded.pop("pixel_values")
            text_cache[batch] = {
                k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in encoded.items()
            }
        return text_cache[batch]

    loader = torch.utils.data.DataLoader(
        Images(args.data / "train2017", todo), batch_size=args.batch, num_workers=args.workers
    )
    t0 = time.perf_counter()
    n = 0
    with out_path.open("a") as fh, torch.inference_mode():
        for image_ids, pixels, hs, ws in loader:
            batch = len(image_ids)
            # This checkpoint's mean and std are on the 0..255 scale (do_rescale is false).
            x = (pixels.to("cuda").float() - mean) / std
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(pixel_values=x, **text_inputs(batch))
            # A box becomes a label only if a distilled name is the teacher's best answer for it
            # among all training names. Without the COCO names in the prompt set the teacher
            # calls giraffes and elephants "camel".
            scores, classes = outputs.decoder_class_logits.float().sigmoid().max(dim=-1)
            cxcywh = outputs.decoder_coord_logits.float()
            for i, image_id in enumerate(image_ids.tolist()):
                keep = (classes[i] >= n_coco) & (scores[i] >= SCORE_FLOOR)
                w, h = float(ws[i]), float(hs[i])
                centre, size = cxcywh[i][keep, :2], cxcywh[i][keep, 2:]
                xyxy = torch.cat([centre - size / 2, centre + size / 2], dim=1)
                xyxy = (xyxy * torch.tensor([w, h, w, h], device="cuda")).clamp(min=0)
                xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp(max=w)
                xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp(max=h)
                kept_scores, kept_classes = scores[i][keep], classes[i][keep] - n_coco
                order = batched_nms(xyxy, kept_scores, kept_classes, NMS_IOU)[:MAX_BOXES]
                rows = [
                    [
                        *[round(float(v), 1) for v in xyxy[j].tolist()],
                        round(float(kept_scores[j]), 3),
                        int(kept_classes[j]),
                    ]
                    for j in order.tolist()
                ]
                fh.write(json.dumps({"id": image_id, "boxes": rows}) + "\n")
            fh.flush()
            n += batch
            if n % (args.batch * 25) < args.batch:
                rate = n / (time.perf_counter() - t0)
                print(f"{n}/{len(todo)}  {rate:.1f} img/s", flush=True)
    print(f"done in {time.perf_counter() - t0:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
