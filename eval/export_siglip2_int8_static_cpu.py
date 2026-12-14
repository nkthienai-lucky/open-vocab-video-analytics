"""Calibrated Static INT8 QDQ PTQ sweep for SigLIP 2 Vision CPU with CV_MODEL_004 parity gate."""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
from cv_edge_sdk.inference.runner import (
    build_sidecar_meta,
    read_sidecar_meta,
    sha256_file,
    write_sidecar_meta,
)
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

from ov_analytics.runtime import Siglip2EdgeVisionEncoder, preprocess_siglip2_crops
from ov_analytics.runtime.precision_gate import evaluate_embedding_parity


def _load_davis_crops(offset: int, limit: int) -> list[np.ndarray]:
    paths = sorted(glob.glob("data/raw/davis2017/DAVIS/JPEGImages/480p/*/*.jpg"))[
        offset : offset + limit
    ]
    crops: list[np.ndarray] = []
    for p in paths:
        img = cv2.imread(p)
        if img is not None:
            crops.append(cv2.resize(img, (224, 224)))
    if len(crops) < limit:
        raise FileNotFoundError(
            f"Expected {limit} DAVIS 480p JPEG images at offset {offset}, found {len(crops)}"
        )
    return crops


class _Siglip2CalibReader(CalibrationDataReader):  # type: ignore[misc]
    def __init__(self, crops: list[np.ndarray], *, input_name: str, batch_size: int = 8) -> None:
        self._batches: list[dict[str, np.ndarray]] = []
        for i in range(0, len(crops), batch_size):
            batch_np = preprocess_siglip2_crops(crops[i : i + batch_size], size_hw=(224, 224))
            self._batches.append({input_name: batch_np})
        self._iter = iter(self._batches)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = iter(self._batches)


def _find_excluded_nodes(onnx_path: Path, prefixes: tuple[str, ...]) -> list[str]:
    model = onnx.load_model(str(onnx_path), load_external_data=False)
    excluded: list[str] = []
    for node in model.graph.node:
        if any(node.name.startswith(pref) for pref in prefixes):
            excluded.append(node.name)
    return excluded


def _bench_siglip_backend(
    model_path: Path,
    backend: str,
    crops: list[np.ndarray],
    *,
    fp32_embs: np.ndarray,
    min_cosine: float,
) -> dict[str, Any]:
    enc = Siglip2EdgeVisionEncoder(
        model_path,
        backend=backend,  # type: ignore[arg-type]
        batch_size=8,
        verify_sha256=False,
        strict_meta=False,
        estimated_vram_mb=0,
    )
    try:
        _ = enc.encode_crops(crops[:8])
        t0 = time.perf_counter()
        embs = enc.encode_crops(crops)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        gate_report, summary = evaluate_embedding_parity(
            f"{model_path.stem}_{backend}",
            fp32_embs,
            embs,
            max_cosine_drop=max(0.0, 1.0 - min_cosine),
            candidate_backend=backend,
            fallback_backend="openvino_cpu",
        )
        return {
            "total_ms": round(elapsed_ms, 2),
            "ms_per_crop": round(elapsed_ms / len(crops), 3),
            "fps": round(len(crops) / max(1e-6, elapsed_ms / 1000.0), 2),
            "mean_cosine": round(summary.mean_cosine_sim, 6),
            "min_cosine": round(summary.min_cosine_sim, 6),
            "passed_gate": bool(gate_report.passed),
        }
    finally:
        enc.unload()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrated Static INT8 QDQ PTQ sweep for SigLIP 2 Vision CPU"
    )
    parser.add_argument("--fp32-onnx", type=Path, default=Path("data/models/siglip2_vision.onnx"))
    parser.add_argument(
        "--out-onnx",
        type=Path,
        default=Path("data/models/siglip2_vision_int8_static_cpu.onnx"),
    )
    parser.add_argument("--min-cosine", type=float, default=0.985)
    parser.add_argument("--export-ir", action="store_true", help="Also save OpenVINO IR .xml/.bin")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("eval/results/siglip2_int8_sweep.json"),
    )
    args = parser.parse_args()

    calib_crops = _load_davis_crops(0, 64)
    eval_crops = _load_davis_crops(64, 64)

    fp32_enc = Siglip2EdgeVisionEncoder(
        args.fp32_onnx,
        backend="openvino_cpu",
        batch_size=8,
        verify_sha256=True,
        strict_meta=True,
        estimated_vram_mb=0,
    )
    try:
        _ = fp32_enc.encode_crops(eval_crops[:8])
        t0 = time.perf_counter()
        fp32_embs = fp32_enc.encode_crops(eval_crops)
        fp32_ov_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        fp32_enc.unload()

    onnx_fp32_enc = Siglip2EdgeVisionEncoder(
        args.fp32_onnx,
        backend="onnx_cpu",
        batch_size=8,
        verify_sha256=True,
        strict_meta=True,
        estimated_vram_mb=0,
    )
    try:
        _ = onnx_fp32_enc.encode_crops(eval_crops[:8])
        t0 = time.perf_counter()
        _ = onnx_fp32_enc.encode_crops(eval_crops)
        fp32_ort_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        onnx_fp32_enc.unload()

    sweep_configs: list[dict[str, Any]] = [
        {
            "name": "qdq_percentile_excl_norm_head",
            "op_types": ["MatMul", "Gemm"],
            "exclude_prefixes": ("/vision_model/embeddings/", "/vision_model/head/"),
            "calib_method": CalibrationMethod.Percentile,
            "act_type": QuantType.QUInt8,
            "wt_type": QuantType.QInt8,
            "per_channel": True,
        },
        {
            "name": "qdq_minmax_excl_norm_head",
            "op_types": ["MatMul", "Gemm"],
            "exclude_prefixes": ("/vision_model/embeddings/", "/vision_model/head/"),
            "calib_method": CalibrationMethod.MinMax,
            "act_type": QuantType.QUInt8,
            "wt_type": QuantType.QInt8,
            "per_channel": True,
        },
        {
            "name": "qdq_qint8_excl_norm_tail",
            "op_types": ["MatMul"],
            "exclude_prefixes": (
                "/vision_model/embeddings/",
                "/vision_model/head/",
                "/vision_model/encoder/layers.10/",
                "/vision_model/encoder/layers.11/",
            ),
            "calib_method": CalibrationMethod.MinMax,
            "act_type": QuantType.QInt8,
            "wt_type": QuantType.QInt8,
            "per_channel": True,
        },
        {
            "name": "qdq_layers_0_to_7_only",
            "op_types": ["MatMul"],
            "exclude_prefixes": (
                "/vision_model/embeddings/",
                "/vision_model/head/",
                "/vision_model/encoder/layers.8/",
                "/vision_model/encoder/layers.9/",
                "/vision_model/encoder/layers.10/",
                "/vision_model/encoder/layers.11/",
            ),
            "calib_method": CalibrationMethod.Percentile,
            "act_type": QuantType.QUInt8,
            "wt_type": QuantType.QInt8,
            "per_channel": True,
        },
    ]

    args.out_onnx.parent.mkdir(parents=True, exist_ok=True)
    candidates: list[dict[str, Any]] = []
    best_path: Path | None = None
    best_ms = float("inf")
    best_name: str | None = None

    for cfg in sweep_configs:
        cand_path = args.out_onnx.with_name(f"_tmp_{cfg['name']}.onnx")
        excluded = _find_excluded_nodes(args.fp32_onnx, cfg["exclude_prefixes"])
        reader = _Siglip2CalibReader(calib_crops, input_name="images", batch_size=8)
        quantize_static(
            model_input=str(args.fp32_onnx),
            model_output=str(cand_path),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=cfg["op_types"],
            per_channel=bool(cfg["per_channel"]),
            activation_type=cfg["act_type"],
            weight_type=cfg["wt_type"],
            nodes_to_exclude=excluded,
            calibrate_method=cfg["calib_method"],
        )
        onnx_res = _bench_siglip_backend(
            cand_path, "onnx_cpu", eval_crops, fp32_embs=fp32_embs, min_cosine=args.min_cosine
        )
        ov_res = _bench_siglip_backend(
            cand_path, "openvino_cpu", eval_crops, fp32_embs=fp32_embs, min_cosine=args.min_cosine
        )
        entry = {
            "config": cfg["name"],
            "size_mb": round(cand_path.stat().st_size / (1024 * 1024), 2),
            "excluded_nodes": len(excluded),
            "onnx_cpu": onnx_res,
            "openvino_cpu": ov_res,
        }
        candidates.append(entry)

        passing_times = [
            t for res in (onnx_res, ov_res) if res["passed_gate"] for t in (float(res["total_ms"]),)
        ]
        if passing_times and min(passing_times) < best_ms:
            best_ms = min(passing_times)
            best_name = str(cfg["name"])
            if best_path is not None and best_path.exists():
                best_path.unlink()
            best_path = cand_path
        else:
            cand_path.unlink(missing_ok=True)

    if best_path is not None and best_path.exists():
        best_path.replace(args.out_onnx)
        src_sha = sha256_file(args.fp32_onnx)
        fp32_meta = {}
        with __import__("contextlib").suppress(Exception):
            fp32_meta = dict(read_sidecar_meta(args.fp32_onnx))
        param_count = fp32_meta.get("param_count")
        resolved_params = (
            int(param_count)
            if isinstance(param_count, int) and not isinstance(param_count, bool)
            else 92884224
        )
        meta = build_sidecar_meta(
            precision="int8_static_qdq_cpu",
            onnx_sha256=sha256_file(args.out_onnx),
            param_count=resolved_params,
            imgsz_hw=(224, 224),
            input_name="images",
            output_names=("embeddings",),
            input_shapes={
                "min": (1, 3, 224, 224),
                "opt": (8, 3, 224, 224),
                "max": (32, 3, 224, 224),
            },
        )
        meta["calibration_source"] = "davis2017_train_offset0_64"
        meta["selected_config"] = best_name
        meta["source_fp32_sha256"] = src_sha
        write_sidecar_meta(args.out_onnx, meta)

        if args.export_ir:
            import openvino as ov

            ir_xml = args.out_onnx.with_suffix(".xml")
            ov_model = ov.convert_model(str(args.out_onnx))
            ov.save_model(ov_model, str(ir_xml))
            ir_meta = dict(meta)
            ir_meta["xml_sha256"] = sha256_file(ir_xml)
            bin_path = ir_xml.with_suffix(".bin")
            if bin_path.is_file():
                ir_meta["bin_sha256"] = sha256_file(bin_path)
            write_sidecar_meta(ir_xml, ir_meta)
    elif args.out_onnx.exists():
        args.out_onnx.unlink()

    summary_out = {
        "fp32_onnx_size_mb": round(args.fp32_onnx.stat().st_size / (1024 * 1024), 2),
        "fp32_onnx_cpu": {
            "total_ms": round(fp32_ort_ms, 2),
            "ms_per_crop": round(fp32_ort_ms / len(eval_crops), 3),
            "fps": round(len(eval_crops) / max(1e-6, fp32_ort_ms / 1000.0), 2),
        },
        "fp32_openvino_cpu": {
            "total_ms": round(fp32_ov_ms, 2),
            "ms_per_crop": round(fp32_ov_ms / len(eval_crops), 3),
            "fps": round(len(eval_crops) / max(1e-6, fp32_ov_ms / 1000.0), 2),
        },
        "selected_static_int8_config": best_name,
        "saved_path": str(args.out_onnx) if best_name is not None else None,
        "candidates": candidates,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary_out, indent=2))


if __name__ == "__main__":
    main()
