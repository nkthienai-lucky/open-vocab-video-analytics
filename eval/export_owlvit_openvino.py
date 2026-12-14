"""Export OWL-ViT vision backbone + box head to ONNX / OpenVINO IR & verify CPU IoU parity."""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from cv_edge_sdk.inference.runner import read_sidecar_meta, sha256_file, write_sidecar_meta

from ov_analytics.adapters.edge_grounder import DEFAULT_EDGE_GROUNDER_MODEL, EdgeOpenVocabAdapter
from ov_analytics.runtime import OpenVinoMultiTensorRunner


def _box_iou_xyxy(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Export OWL-ViT vision ONNX + OpenVINO IR")
    parser.add_argument("--model-id", default=DEFAULT_EDGE_GROUNDER_MODEL)
    parser.add_argument(
        "--out-onnx",
        type=Path,
        default=Path("data/models/owlvit_base_patch32_vision.onnx"),
    )
    parser.add_argument(
        "--export-ir",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--imgsz", type=int, default=768)
    args = parser.parse_args()

    imgsz = int(args.imgsz)
    exporter = EdgeOpenVocabAdapter(model_id=args.model_id, device="cpu", estimated_vram_mb=0)
    onnx_path = exporter.export_vision_onnx(args.out_onnx, opset=17, imgsz_hw=(imgsz, imgsz))

    ir_xml = onnx_path.with_suffix(".xml")
    if args.export_ir:
        import openvino as ov

        ov_model = ov.convert_model(str(onnx_path))
        ov.save_model(ov_model, str(ir_xml))
        meta = dict(read_sidecar_meta(onnx_path))
        meta["xml_sha256"] = sha256_file(ir_xml)
        bin_path = ir_xml.with_suffix(".bin")
        if bin_path.is_file():
            meta["bin_sha256"] = sha256_file(bin_path)
        write_sidecar_meta(ir_xml, meta)

    frame_paths = sorted(glob.glob("data/raw/davis2017/DAVIS/JPEGImages/480p/car-shadow/*.jpg"))[
        : args.frames
    ]
    frames = [f for p in frame_paths if (f := cv2.imread(p)) is not None]
    if not frames:
        raise FileNotFoundError("No DAVIS car-shadow frames found under data/raw/davis2017/")

    prompts = ["a black car", "a person"]
    pt_slow = EdgeOpenVocabAdapter(
        model_id=args.model_id,
        device="cpu",
        estimated_vram_mb=0,
        use_fast_preprocess=False,
    )
    ov_runner = OpenVinoMultiTensorRunner(
        ir_xml if (args.export_ir and ir_xml.is_file()) else onnx_path,
        performance_hint="LATENCY",
        num_threads=8,
        verify_sha256=True,
        strict_meta=True,
    )
    ov_edge = EdgeOpenVocabAdapter(
        model_id=args.model_id,
        device="cpu",
        estimated_vram_mb=0,
        vision_runner=ov_runner,
        use_fast_preprocess=True,
    )

    try:
        pt_slow.load()
        ov_edge.load()
        _ = pt_slow.ground(frames[0], prompts, score_threshold=0.15)
        _ = ov_edge.ground(frames[0], prompts, score_threshold=0.15)

        pt_dets_all = []
        t0 = time.perf_counter()
        for f in frames:
            pt_dets_all.append(pt_slow.ground(f, prompts, score_threshold=0.15))
        pt_ms = ((time.perf_counter() - t0) * 1000.0) / len(frames)

        ov_dets_all = []
        t0 = time.perf_counter()
        for f in frames:
            ov_dets_all.append(ov_edge.ground(f, prompts, score_threshold=0.15))
        ov_ms = ((time.perf_counter() - t0) * 1000.0) / len(frames)

        top1_ious: list[float] = []
        best_same_cls_ious: list[float] = []
        for pd, od in zip(pt_dets_all, ov_dets_all, strict=True):
            if pd and od:
                top1_ious.append(_box_iou_xyxy(pd[0].xyxy, od[0].xyxy))
                best = max(
                    (
                        _box_iou_xyxy(pd[0].xyxy, cand.xyxy)
                        for cand in od
                        if cand.label == pd[0].label
                    ),
                    default=0.0,
                )
                best_same_cls_ious.append(best)
            elif not pd and not od:
                top1_ious.append(1.0)
                best_same_cls_ious.append(1.0)
            else:
                top1_ious.append(0.0)
                best_same_cls_ious.append(0.0)

        out: dict[str, Any] = {
            "onnx_path": str(onnx_path),
            "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
            "ir_xml": str(ir_xml) if ir_xml.is_file() else None,
            "frames": len(frames),
            "pytorch_cpu_slow_ms": round(pt_ms, 2),
            "openvino_cpu_fast_cached_ms": round(ov_ms, 2),
            "speedup": round(pt_ms / max(1e-6, ov_ms), 2),
            "mean_top1_iou": round(float(np.mean(top1_ious)), 4),
            "min_top1_iou": round(float(np.min(top1_ious)), 4),
            "mean_best_same_class_iou": round(float(np.mean(best_same_cls_ious)), 4),
        }
        print(json.dumps(out, indent=2))
    finally:
        pt_slow.unload()
        ov_edge.unload()
        ov_runner.unload()


if __name__ == "__main__":
    main()
