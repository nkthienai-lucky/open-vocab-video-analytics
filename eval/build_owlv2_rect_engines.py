"""Build the variable-height OWLv2 TensorRT engines into `data/models/`.

Engines are tied to the GPU and the TensorRT version, so they are built locally and not committed.
INT8 and FP8 are calibrated on two frames from each of 12 dev videos of `split_recall.json`.

    PYTHONPATH=src:. python -m eval.build_owlv2_rect_engines --precisions fp16 int8 fp8
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from eval import davis_quality_common as common
from ov_analytics.adapters import owlv2

MODELS = common.REPO_ROOT / "data" / "models"


def calibration_frames() -> list[np.ndarray]:
    dev = sorted(common.load_split(common.SPLIT_PATH.with_name("split_recall.json"))["dev"])
    frames: list[np.ndarray] = []
    for name in dev[::4][:12]:
        sequence = common.load_sequence(name)
        last = len(sequence.frame_paths) - 1
        frames.extend(sequence.read_frame(min(idx, last)) for idx in (5, 25))
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--precisions", nargs="+", choices=("fp16", "int8", "fp8"), default=["fp16"]
    )
    args = parser.parse_args()

    base = owlv2.export_owlv2_rect_vision_onnx(MODELS / "owlv2_vision_rect.onnx")
    for precision in args.precisions:
        t0 = time.perf_counter()
        source = base
        if precision != "fp16":
            source = owlv2.quantize_owlv2_mlp_onnx(
                base,
                MODELS / f"owlv2_vision_rect_{precision}.onnx",
                precision=precision,
                calibration_frames_bgr=calibration_frames(),
            )
        engine = owlv2.build_owlv2_rect_trt_engine(
            source,
            MODELS / f"owlv2_vision_rect_{precision}.engine",
            quantization="none" if precision == "fp16" else precision,
        )
        print(f"{precision}: {engine} in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
