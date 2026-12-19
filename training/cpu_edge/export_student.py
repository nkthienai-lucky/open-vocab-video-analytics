"""Export a trained student to OpenVINO IR, one model directory per input size.

Each directory holds what `TextConditionedCpuGrounder` loads: the detector IR (image and prompt
embeddings in, scores and boxes out, any number of prompts), the text-encoder IR, the tokenizer and
`profile.json`. Parity against the PyTorch model is measured on a training image for two prompt
counts and recorded in the profile. `python -I`.

    python -I training/cpu_edge/export_student.py --data <repo>/data/cpu-edge \
        --name dfine_n_text --sizes 640 512 416
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
import torch
from transformers import AutoTokenizer, OwlViTModel

sys.path.append(str(Path(__file__).resolve().parent))
from model import (  # noqa: E402
    BASES,
    TEXT_MODEL,
    TEXT_TEMPLATE,
    ExportWrapper,
    build_student,
    text_embeddings,
)
from vocabulary import TRAIN_NAMES  # noqa: E402

MAX_LENGTH = 16


class TextEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        clip = OwlViTModel.from_pretrained(
            TEXT_MODEL, local_files_only=True, attn_implementation="eager"
        )
        self.text_model = clip.text_model
        self.projection = clip.text_projection

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        pooled = self.text_model(input_ids=input_ids, attention_mask=attention_mask).pooler_output
        return torch.nn.functional.normalize(self.projection(pooled), dim=-1)


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def to_ir(onnx_path: Path, xml: Path) -> None:
    ov.save_model(ov.convert_model(str(onnx_path)), str(xml), compress_to_fp16=False)
    onnx_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    args = parser.parse_args()

    checkpoint_path = args.data / "runs" / args.name / "final.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    selector = bool(checkpoint.get("objectness_selector", False))
    names = list(checkpoint["names"])
    if not selector and names != TRAIN_NAMES:
        raise SystemExit("checkpoint was trained on another vocabulary")
    base = str(checkpoint["args"].get("base", "nano"))
    model, holder = build_student(
        args.data, num_labels=len(names), base=base, objectness_selector=selector
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    wrapper = ExportWrapper(model, holder).eval()

    core = ov.Core()
    sample_path = sorted((args.data / "train2017").glob("*.jpg"))[0]
    bgr = cv2.imread(str(sample_path))
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL, local_files_only=True)
    text_module = TextEncoder().eval()

    for size in args.sizes:
        out_dir = args.data / "export" / f"{args.name}_{size}"
        out_dir.mkdir(parents=True, exist_ok=True)
        resized = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_LINEAR)
        pixels = cv2.dnn.blobFromImage(resized, scalefactor=1.0 / 255.0, swapRB=True)
        x = torch.from_numpy(pixels)
        text = text_embeddings(names[:15])
        onnx_path = out_dir / "detector.onnx"
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (x, text),
                str(onnx_path),
                input_names=["pixel_values", "text_embeds"],
                output_names=["scores", "boxes"],
                dynamic_axes={"text_embeds": {0: "prompts"}, "scores": {2: "prompts"}},
                opset_version=17,
                dynamo=False,
            )
        to_ir(onnx_path, out_dir / "detector.xml")

        encoded = tokenizer(
            [TEXT_TEMPLATE.format(n) for n in names[:15]],
            padding="max_length",
            max_length=MAX_LENGTH,
            truncation=True,
            return_tensors="pt",
        )
        onnx_path = out_dir / "text_encoder.onnx"
        with torch.no_grad():
            torch.onnx.export(
                text_module,
                (encoded["input_ids"], encoded["attention_mask"]),
                str(onnx_path),
                input_names=["input_ids", "attention_mask"],
                output_names=["text_embeds"],
                dynamic_axes={
                    "input_ids": {0: "prompts"},
                    "attention_mask": {0: "prompts"},
                    "text_embeds": {0: "prompts"},
                },
                opset_version=17,
                dynamo=False,
            )
        to_ir(onnx_path, out_dir / "text_encoder.xml")
        tokenizer.save_pretrained(str(out_dir / "tokenizer"))
        # Prompt embeddings for INT8 calibration, which runs without torch.
        np.save(out_dir / "train_text.npy", text_embeddings(names).numpy())

        f32 = {"INFERENCE_PRECISION_HINT": "f32"}
        detector = core.compile_model(str(out_dir / "detector.xml"), "CPU", f32)
        parity = {}
        for count in (15, 7):
            probe = text_embeddings(names[20 : 20 + count])
            with torch.no_grad():
                ref_scores, ref_boxes = wrapper(x, probe)
            result = detector({"pixel_values": pixels, "text_embeds": probe.numpy()})
            got = np.sort(result[0].max(-1)[0])[::-1][:20]
            want = np.sort(ref_scores.numpy().max(-1)[0])[::-1][:20]
            parity[f"{count}_prompts_top20_score_max_abs_diff"] = float(np.abs(got - want).max())
            best_ov = int(result[0].max(-1)[0].argmax())
            best_pt = int(ref_scores.numpy().max(-1)[0].argmax())
            parity[f"{count}_prompts_top1_box_max_abs_diff"] = float(
                np.abs(result[1][0][best_ov] - ref_boxes.numpy()[0][best_pt]).max()
            )

        profile = {
            "detector": "detector.xml",
            "text_encoder": "text_encoder.xml",
            "input_size": size,
            "text_template": TEXT_TEMPLATE,
            "text_max_length": MAX_LENGTH,
            # Raw scores do not meet the pipeline thresholds; apply_score_map.py fills this in.
            "score_map": None,
            "precision": "fp32",
            "provenance": {
                "base_model": BASES[base][0],
                "base_revision": BASES[base][1],
                "text_model": TEXT_MODEL,
                "run": args.name,
                "train_args": {k: v for k, v in checkpoint["args"].items() if k != "data"},
                "checkpoint_sha256": sha256_file(checkpoint_path),
            },
            "objectness_selector": selector,
            "n_training_names": len(names),
            "parity_vs_pytorch_on_one_training_image": parity,
        }
        (out_dir / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")
        print(size, json.dumps(parity))


if __name__ == "__main__":
    main()
