"""Export OmDet-Turbo Swin-T to OpenVINO with a prompt set compiled into the graph.

One IR per prompt set: the text features of the prompts are computed once here and become constants
of the model. Parity against the PyTorch model is measured on a training image and written next to
the IR. Run with `python -I` from an environment with `timm`.

    python -I training/cpu_edge/export_omdet.py --data <repo>/data/cpu-edge \
        --prompt-set vocabulary --prompt-set absent
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import openvino as ov
import torch
from transformers import AutoProcessor, OmDetTurboForObjectDetection

MODEL = "omlab/omdet-turbo-swin-tiny-hf"
REVISION = "0baefcd002897ce30b1f5e840591fe0e7b99d3fb"
VOCABULARY = (
    "a person", "a car", "a bicycle", "a motorcycle", "a dog", "a horse", "a cow", "a camel",
    "a goat", "a pig", "a fish", "a bird", "a box", "a backpack", "a gun",
)  # fmt: skip
ABSENT = (
    "an elephant", "a giraffe", "a zebra", "a penguin", "a piano", "a violin", "a refrigerator",
    "a microwave oven", "a pizza", "a submarine",
)  # fmt: skip
PROMPT_SETS = {"vocabulary": VOCABULARY, "absent": ABSENT}


def class_names(prompts: tuple[str, ...]) -> list[str]:
    """Bare class names, as the model card passes them (`["cat", "remote"]`)."""
    return [re.sub(r"^(?:a|an|the)\s+", "", p) for p in prompts]


def prompt_set_key(prompts: tuple[str, ...]) -> str:
    return hashlib.sha256(json.dumps(list(prompts)).encode()).hexdigest()[:16]


class Wrapper(torch.nn.Module):
    def __init__(self, model: Any, classes: torch.Tensor, tasks: torch.Tensor, mask: torch.Tensor):
        super().__init__()
        self.model = model
        self.register_buffer("classes", classes)
        self.register_buffer("tasks", tasks)
        self.register_buffer("mask", mask)

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.model.vision_backbone(pixel_values)
        encoded = self.model.encoder(features, return_dict=True)
        out = self.model.decoder(
            encoded.extracted_states, self.classes, self.tasks, self.mask, return_dict=True
        )
        return out.decoder_classes[-1].sigmoid(), out.decoder_coords[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prompt-set", action="append", choices=sorted(PROMPT_SETS), required=True)
    args = parser.parse_args()

    out_dir = args.data / "export" / "omdet640"
    out_dir.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    model = OmDetTurboForObjectDetection.from_pretrained(
        MODEL, revision=REVISION, attn_implementation="eager"
    ).eval()

    sample_path = sorted((args.data / "train2017").glob("*.jpg"))[0]
    bgr = cv2.imread(str(sample_path))
    rgb = cv2.cvtColor(cv2.resize(bgr, (640, 640)), cv2.COLOR_BGR2RGB)
    mean = np.asarray(processor.image_processor.image_mean, dtype=np.float32)
    std = np.asarray(processor.image_processor.image_std, dtype=np.float32)
    pixels = ((rgb.astype(np.float32) - mean) / std).transpose(2, 0, 1)[None].copy()

    for set_name in args.prompt_set:
        prompts = PROMPT_SETS[set_name]
        names = class_names(prompts)
        inputs = processor(images=rgb, text=[names], return_tensors="pt")
        with torch.no_grad():
            classes, tasks, mask = model.get_language_embedding(
                inputs["classes_input_ids"],
                inputs["classes_attention_mask"],
                inputs["tasks_input_ids"],
                inputs["tasks_attention_mask"],
                inputs["classes_structure"],
            )
            wrapper = Wrapper(model, classes, tasks, mask).eval()
            x = torch.from_numpy(pixels)
            ref_scores, ref_boxes = wrapper(x)
            stem = out_dir / prompt_set_key(prompts)
            onnx_path = stem.with_suffix(".onnx")
            torch.onnx.export(
                wrapper,
                (x,),
                str(onnx_path),
                input_names=["pixel_values"],
                output_names=["scores", "boxes"],
                opset_version=17,
                dynamo=False,
            )
        ir = ov.convert_model(str(onnx_path))
        xml = stem.with_suffix(".xml")
        ov.save_model(ir, str(xml), compress_to_fp16=False)
        onnx_path.unlink()
        compiled = ov.Core().compile_model(str(xml), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
        result = compiled({"pixel_values": pixels})
        scores, boxes = result[0], result[1]
        order_ref = ref_scores.numpy().max(-1)[0].argsort()[::-1][:20]
        order_ov = scores.max(-1)[0].argsort()[::-1][:20]
        meta = {
            "model": MODEL,
            "revision": REVISION,
            "prompts": list(prompts),
            "class_names": names,
            "input_size": 640,
            "parity_on_one_training_image": {
                "top20_score_max_abs_diff": float(
                    np.abs(
                        np.sort(scores.max(-1)[0])[::-1][:20]
                        - np.sort(ref_scores.numpy().max(-1)[0])[::-1][:20]
                    ).max()
                ),
                "top20_box_max_abs_diff": float(
                    np.abs(boxes[0][order_ov] - ref_boxes.numpy()[0][order_ref]).max()
                ),
            },
        }
        stem.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        print(set_name, xml.name, json.dumps(meta["parity_on_one_training_image"]))


if __name__ == "__main__":
    main()
