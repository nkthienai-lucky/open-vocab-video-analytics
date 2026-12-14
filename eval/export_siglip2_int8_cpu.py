"""Export dynamic-INT8 CPU ONNX for SigLIP 2 Vision and check CV_MODEL_004 parity."""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import cv2
import numpy as np
from cv_edge_sdk.inference.runner import sha256_file, write_sidecar_meta

from ov_analytics.runtime import Siglip2EdgeVisionEncoder
from ov_analytics.runtime.precision_gate import evaluate_embedding_parity


def _load_davis_crops(limit: int = 64) -> list[np.ndarray]:
    paths = sorted(glob.glob("data/raw/davis2017/DAVIS/JPEGImages/480p/*/*.jpg"))[:limit]
    crops: list[np.ndarray] = []
    for p in paths:
        img = cv2.imread(p)
        if img is not None:
            crops.append(cv2.resize(img, (224, 224)))
    if not crops:
        raise FileNotFoundError("No DAVIS 480p JPEG images found under data/raw/davis2017/")
    return crops


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quantize SigLIP 2 Vision ONNX to dynamic INT8 CPU"
    )
    parser.add_argument("--fp32-onnx", type=Path, default=Path("data/models/siglip2_vision.onnx"))
    parser.add_argument(
        "--int8-onnx",
        type=Path,
        default=Path("data/models/siglip2_vision_int8_cpu.onnx"),
    )
    parser.add_argument("--min-cosine", type=float, default=0.985)
    args = parser.parse_args()

    from onnxruntime.quantization import QuantType, quantize_dynamic

    args.int8_onnx.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(args.fp32_onnx),
        model_output=str(args.int8_onnx),
        weight_type=QuantType.QUInt8,
        per_channel=True,
    )
    meta = {
        "schema_version": 1,
        "precision": "int8_dynamic_cpu",
        "imgsz_hw": [224, 224],
        "param_count": 92884224,
        "onnx_sha256": sha256_file(args.int8_onnx),
        "source_fp32_sha256": sha256_file(args.fp32_onnx),
    }
    write_sidecar_meta(args.int8_onnx, meta)

    crops = _load_davis_crops(64)
    fp32_enc = Siglip2EdgeVisionEncoder(
        args.fp32_onnx, backend="onnx_cpu", batch_size=8, verify_sha256=True, strict_meta=True
    )
    int8_enc = Siglip2EdgeVisionEncoder(
        args.int8_onnx, backend="onnx_cpu", batch_size=8, verify_sha256=True, strict_meta=True
    )
    try:
        _ = fp32_enc.encode_crops(crops[:8])
        t0 = time.perf_counter()
        fp32_embs = fp32_enc.encode_crops(crops)
        fp32_ms = (time.perf_counter() - t0) * 1000.0

        _ = int8_enc.encode_crops(crops[:8])
        t0 = time.perf_counter()
        int8_embs = int8_enc.encode_crops(crops)
        int8_ms = (time.perf_counter() - t0) * 1000.0

        gate_report, summary = evaluate_embedding_parity(
            "siglip2_vision_int8_cpu",
            fp32_embs,
            int8_embs,
            max_cosine_drop=max(0.0, 1.0 - float(args.min_cosine)),
            candidate_backend="onnx_cpu",
            fallback_backend="onnx_cpu",
        )
        out = {
            "fp32_onnx_size_mb": round(args.fp32_onnx.stat().st_size / (1024 * 1024), 2),
            "int8_onnx_size_mb": round(args.int8_onnx.stat().st_size / (1024 * 1024), 2),
            "fp32_onnx_cpu_ms": round(fp32_ms, 2),
            "int8_onnx_cpu_ms": round(int8_ms, 2),
            "speedup": round(fp32_ms / max(1e-6, int8_ms), 2),
            "mean_cosine": round(summary.mean_cosine_sim, 6),
            "min_cosine": round(summary.min_cosine_sim, 6),
            "passed_gate": bool(gate_report.passed),
        }
        print(json.dumps(out, indent=2))
    finally:
        fp32_enc.unload()
        int8_enc.unload()


if __name__ == "__main__":
    main()
