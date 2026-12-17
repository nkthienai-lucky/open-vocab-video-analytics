"""INT8 post-training quantisation of the CPU edge candidates with NNCF.

Calibration images are a seeded sample of the training manifest; no DAVIS frame is used. Needs
`nncf`, `openvino` and `opencv-python-headless` only. `python -I`.

    python -I training/cpu_edge/quantize.py --data <repo>/data/cpu-edge --target owlvit768 \
        --source <repo>/data/models/owlvit_base_patch32_vision.xml
    python -I training/cpu_edge/quantize.py --data <repo>/data/cpu-edge --target omdet640
    python -I training/cpu_edge/quantize.py --data <repo>/data/cpu-edge --target student \
        --source <repo>/data/cpu-edge/export/dfine_n_text_640
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import nncf
import numpy as np
import openvino as ov

SAMPLES = 300
SEED = 0


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def calibration_images(data: Path) -> list[np.ndarray]:
    ids = (Path(__file__).resolve().parent / "manifest_image_ids.txt").read_text().split()
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(len(ids), size=SAMPLES, replace=False)
    images = []
    for index in chosen:
        bgr = cv2.imread(str(data / "train2017" / f"{int(ids[index]):012d}.jpg"))
        if bgr is None:
            raise ValueError(f"cannot decode image {ids[index]}")
        images.append(bgr)
    return images


def _nchw(
    bgr: np.ndarray, size: int, mean: list[float], std: list[float], scale: float
) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(bgr, (size, size)), cv2.COLOR_BGR2RGB).astype(np.float32) * scale
    normed = (rgb - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(normed.transpose(2, 0, 1)[None], dtype=np.float32)


def quantise(
    source: Path, destination: Path, images: list[np.ndarray], feed: Callable[[int, Any], Any]
) -> None:
    model = ov.Core().read_model(str(source))
    dataset = nncf.Dataset(list(enumerate(images)), lambda item: feed(*item))
    quantised = nncf.quantize(
        model, dataset, subset_size=len(images), model_type=nncf.ModelType.TRANSFORMER
    )
    ov.save_model(quantised, str(destination), compress_to_fp16=False)
    print(f"wrote {destination}")


def owlvit768(data: Path, source: Path, images: list[np.ndarray]) -> None:
    destination = data / "export" / "owlvit_base_patch32_vision_int8.xml"
    destination.parent.mkdir(parents=True, exist_ok=True)
    mean = [0.48145466, 0.4578275, 0.40821073]
    std = [0.26862954, 0.26130258, 0.27577711]
    quantise(
        source,
        destination,
        images,
        lambda _i, bgr: {"pixel_values": _nchw(bgr, 768, mean, std, 1 / 255)},
    )
    meta = json.loads(source.with_name(f"{source.name}.meta.json").read_text())
    meta.update(
        precision="int8",
        xml_sha256=sha256_file(destination),
        bin_sha256=sha256_file(destination.with_suffix(".bin")),
    )
    destination.with_name(f"{destination.name}.meta.json").write_text(
        json.dumps(meta, indent=2) + "\n"
    )


def omdet640(data: Path, images: list[np.ndarray]) -> None:
    root = data / "export" / "omdet640"
    mean = [123.675, 116.28, 103.53]
    std = [58.395, 57.12, 57.375]
    for meta_path in sorted(root.glob("*.json")):
        if meta_path.name.endswith(".meta.json") or "prompts" not in json.loads(
            meta_path.read_text()
        ):
            continue
        quantise(
            meta_path.with_suffix(".xml"),
            meta_path.with_name(f"{meta_path.stem}_int8.xml"),
            images,
            lambda _i, bgr: {"pixel_values": _nchw(bgr, 640, mean, std, 1.0)},
        )


def student(source: Path, images: list[np.ndarray]) -> None:
    destination = source.with_name(f"{source.name}_int8")
    destination.mkdir(exist_ok=True)
    profile = json.loads((source / "profile.json").read_text())
    size = int(profile["input_size"])
    text = np.load(source / "train_text.npy")

    def feed(index: int, bgr: Any) -> Any:
        rng = np.random.default_rng(SEED + index)
        rows = rng.choice(len(text), size=15, replace=False)
        return {
            "pixel_values": _nchw(bgr, size, [0.0] * 3, [1.0] * 3, 1 / 255),
            "text_embeds": text[rows],
        }

    quantise(source / "detector.xml", destination / "detector.xml", images, feed)
    for name in ("text_encoder.xml", "text_encoder.bin"):
        shutil.copyfile(source / name, destination / name)
    shutil.copytree(source / "tokenizer", destination / "tokenizer", dirs_exist_ok=True)
    profile["precision"] = "int8"
    profile.pop("parity_vs_pytorch_on_one_training_image", None)
    profile["provenance"]["quantisation"] = {
        "tool": f"nncf {nncf.__version__}",
        "calibration": f"{SAMPLES} images of the training manifest, seed {SEED}",
        "fp32_detector_sha256": sha256_file(source / "detector.bin"),
    }
    (destination / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--target", choices=("owlvit768", "omdet640", "student"), required=True)
    parser.add_argument("--source", type=Path, default=None)
    args = parser.parse_args()
    if args.target != "omdet640" and args.source is None:
        parser.error(f"--source is required for {args.target}")
    images = calibration_images(args.data)
    if args.target == "owlvit768":
        owlvit768(args.data, args.source, images)
    elif args.target == "omdet640":
        omdet640(args.data, images)
    else:
        student(args.source, images)


if __name__ == "__main__":
    main()
