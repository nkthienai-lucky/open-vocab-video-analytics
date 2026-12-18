"""Fetch the student's training images and write the committed training manifest.

Sources: COCO train2017 images whose Flickr licence allows commercial use (COCO licence ids
4 CC BY 2.0, 5 CC BY-SA 2.0, 7 no known copyright restrictions, 8 US government work), the COCO 2017
instance annotations and the LVIS v1 train annotations (both CC BY 4.0). Nothing else, and in
particular nothing from DAVIS: every candidate image is also compared with every DAVIS frame by
perceptual hash and dropped if it is close to one.

Resumable: files that are already on disk are not fetched again. Run with `python -I`.

    python -I training/cpu_edge/prepare_data.py --data <repo>/data/cpu-edge \
        --davis <repo>/data/raw/davis2017/DAVIS --out training/cpu_edge
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
LVIS_TRAIN_URL = "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip"
COCO_IMAGE_URL = "http://images.cocodataset.org/train2017/{:012d}.jpg"
ALLOWED_LICENSES = {
    4: "Attribution License (CC BY 2.0)",
    5: "Attribution-ShareAlike License (CC BY-SA 2.0)",
    7: "No known copyright restrictions",
    8: "United States Government Work",
}
# A 64-bit difference hash this close to any DAVIS frame counts as a near-duplicate.
MAX_DUPLICATE_HAMMING = 6


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def fetch(url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last: Exception | None = None
    for _attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as fh:
                while chunk := response.read(1 << 20):
                    fh.write(chunk)
            os.replace(part, dest)
            return dest
        except Exception as exc:
            last = exc
    raise RuntimeError(f"cannot fetch {url}: {last}")


def extract_member(archive: Path, member: str, dest: Path) -> Path:
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with zipfile.ZipFile(archive) as zf, zf.open(member) as src, part.open("wb") as fh:
        while chunk := src.read(1 << 20):
            fh.write(chunk)
    os.replace(part, dest)
    return dest


def dhash(path: Path) -> int:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"cannot decode {path}")
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def min_hamming(hashes: np.ndarray, reference: np.ndarray) -> np.ndarray:
    out = np.empty(len(hashes), dtype=np.int64)
    for start in range(0, len(hashes), 512):
        x = hashes[start : start + 512, None] ^ reference[None, :]
        out[start : start + 512] = np.bitwise_count(x).min(axis=1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--davis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    cv2.setNumThreads(1)

    downloads = args.data / "downloads"
    ann_zip = fetch(COCO_ANN_URL, downloads / "annotations_trainval2017.zip")
    lvis_zip = fetch(LVIS_TRAIN_URL, downloads / "lvis_v1_train.json.zip")
    ann_dir = args.data / "annotations"
    coco_train = extract_member(
        ann_zip, "annotations/instances_train2017.json", ann_dir / "instances_train2017.json"
    )
    extract_member(
        ann_zip, "annotations/instances_val2017.json", ann_dir / "instances_val2017.json"
    )
    extract_member(lvis_zip, "lvis_v1_train.json", ann_dir / "lvis_v1_train.json")

    images = json.loads(coco_train.read_text())["images"]
    chosen = sorted(int(im["id"]) for im in images if int(im["license"]) in ALLOWED_LICENSES)
    by_license: dict[str, int] = {}
    for im in images:
        if int(im["license"]) in ALLOWED_LICENSES:
            name = ALLOWED_LICENSES[int(im["license"])]
            by_license[name] = by_license.get(name, 0) + 1
    print(f"{len(chosen)} of {len(images)} train2017 images have an allowed licence", flush=True)

    image_dir = args.data / "train2017"
    done = 0

    def get(image_id: int) -> Path:
        return fetch(COCO_IMAGE_URL.format(image_id), image_dir / f"{image_id:012d}.jpg")

    with ThreadPoolExecutor(args.workers) as pool:
        for _ in pool.map(get, chosen):
            done += 1
            if done % 1000 == 0:
                print(f"images {done}/{len(chosen)}", flush=True)

    davis_frames = sorted((args.davis / "JPEGImages" / "480p").glob("*/*.jpg"))
    with ThreadPoolExecutor(8) as pool:
        davis = np.asarray(list(pool.map(dhash, davis_frames)), dtype=np.uint64)
        train = np.asarray(
            list(pool.map(dhash, (image_dir / f"{i:012d}.jpg" for i in chosen))), dtype=np.uint64
        )
    distance = min_hamming(train, davis)
    kept = [i for i, d in zip(chosen, distance, strict=True) if d > MAX_DUPLICATE_HAMMING]
    dropped = [
        {"image_id": i, "min_hamming": int(d)}
        for i, d in zip(chosen, distance, strict=True)
        if d <= MAX_DUPLICATE_HAMMING
    ]

    ids_path = args.out / "manifest_image_ids.txt"
    ids_path.write_text("".join(f"{i}\n" for i in kept))
    values, counts = np.unique(distance, return_counts=True)
    manifest = {
        "description": "Fine-tuning images of the CPU edge student. No other image is used to "
        "fine-tune it or to calibrate its quantisation. The initial D-FINE-N weights were trained "
        "on all of COCO train2017, including images under non-commercial licences that the "
        "filter below excludes from fine-tuning.",
        "images": {
            "source": "COCO 2017 train split, http://images.cocodataset.org/train2017/",
            "licence_filter": {str(k): v for k, v in ALLOWED_LICENSES.items()},
            "count_by_licence_before_duplicate_check": by_license,
            "count": len(kept),
            "ids_file": ids_path.name,
            "ids_sha256": sha256_file(ids_path),
        },
        "annotations": [
            {
                "name": "COCO 2017 instances (train)",
                "url": COCO_ANN_URL,
                "licence": "CC BY 4.0",
                "file": coco_train.name,
                "sha256": sha256_file(coco_train),
            },
            {
                "name": "LVIS v1 (train)",
                "url": LVIS_TRAIN_URL,
                "licence": "CC BY 4.0",
                "file": "lvis_v1_train.json",
                "sha256": sha256_file(ann_dir / "lvis_v1_train.json"),
            },
        ],
        "exclusion": {
            "rule": "no DAVIS frame and no near-duplicate of one, from any of the DAVIS-2017 "
            "trainval sequences (dev, test and excluded of split_recall.json)",
            "method": "64-bit difference hash (9x8 grayscale, INTER_AREA) of every candidate "
            "image against every DAVIS frame; an image is dropped if the smallest Hamming "
            f"distance is <= {MAX_DUPLICATE_HAMMING}",
            "davis_frames_compared": len(davis_frames),
            "davis_sequences_compared": len({p.parent.name for p in davis_frames}),
            "max_duplicate_hamming": MAX_DUPLICATE_HAMMING,
            "dropped": dropped,
            "min_hamming_histogram": {
                str(int(v)): int(c) for v, c in zip(values, counts, strict=True)
            },
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"kept {len(kept)}, dropped {len(dropped)} as near-duplicates of DAVIS frames")


if __name__ == "__main__":
    main()
