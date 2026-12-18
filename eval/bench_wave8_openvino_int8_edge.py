"""Wave 8 Pure CPU Edge Benchmark (Static INT8 PTQ SigLIP 2 + OpenVINO OWL-ViT Grounder)."""

from __future__ import annotations

import argparse
import glob
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.bench_wave7_ultrafast_edge import (  # noqa: E402
    _bench_pipeline_frames,
    _box_iou,
    _load_davis_frames,
)
from ov_analytics.adapters.edge_grounder import EdgeOpenVocabAdapter  # noqa: E402
from ov_analytics.adapters.siglip2 import Siglip2Encoder  # noqa: E402
from ov_analytics.index.semantic_store import SemanticVideoIndex  # noqa: E402
from ov_analytics.pipeline import HotPathPipeline  # noqa: E402
from ov_analytics.runtime import (  # noqa: E402
    OnnxMultiTensorRunner,
    OpenVinoMultiTensorRunner,
    Siglip2EdgeVisionEncoder,
    StaticGpuProbe,
    VramBudgetGovernor,
)
from ov_analytics.runtime.precision_gate import evaluate_embedding_parity  # noqa: E402
from ov_analytics.schemas import MotionGateConfig, PipelineConfig  # noqa: E402


def _load_heldout_davis_crops(offset: int = 64, limit: int = 64) -> list[np.ndarray]:
    paths = sorted(glob.glob("data/raw/davis2017/DAVIS/JPEGImages/480p/*/*.jpg"))[
        offset : offset + limit
    ]
    crops = [cv2.resize(img, (224, 224)) for p in paths if (img := cv2.imread(p)) is not None]
    if len(crops) < limit:
        raise FileNotFoundError(
            f"Expected {limit} held-out DAVIS crops at offset={offset}, found {len(crops)}"
        )
    return crops


def _bench_siglip2_variants(
    crops: list[np.ndarray],
    *,
    sweep_json: Path | None = None,
) -> tuple[dict[str, Any], Path, str]:
    fp32_onnx = Path("data/models/siglip2_vision.onnx")
    static_int8_onnx = Path("data/models/siglip2_vision_int8_static_cpu.onnx")
    static_int8_xml = static_int8_onnx.with_suffix(".xml")

    variants: list[tuple[str, Path, str]] = [
        ("onnx_cpu_fp32", fp32_onnx, "onnx_cpu"),
        ("openvino_cpu_fp32", fp32_onnx, "openvino_cpu"),
    ]
    if static_int8_onnx.is_file():
        variants.append(("onnx_cpu_int8_static", static_int8_onnx, "onnx_cpu"))
        variants.append(("openvino_cpu_int8_static", static_int8_onnx, "openvino_cpu"))
    if static_int8_xml.is_file():
        variants.append(("openvino_cpu_int8_static_ir", static_int8_xml, "openvino_cpu"))

    results: dict[str, Any] = {}
    fp32_ref_embs: np.ndarray | None = None
    best_path = fp32_onnx
    best_backend = "openvino_cpu"
    best_ms = float("inf")

    for name, path, backend in variants:
        enc = Siglip2EdgeVisionEncoder(
            path,
            backend=backend,  # type: ignore[arg-type]
            require_cuda=False,
            batch_size=8,
            verify_sha256=True,
            strict_meta=True,
            estimated_vram_mb=0,
        )
        try:
            _ = enc.encode_crops(crops[:8])
            t0 = time.perf_counter()
            embs = enc.encode_crops(crops)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            entry: dict[str, Any] = {
                "model_path": str(path),
                "backend": backend,
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                "crops": len(crops),
                "total_ms": round(elapsed_ms, 2),
                "ms_per_crop": round(elapsed_ms / len(crops), 3),
                "fps": round(len(crops) / max(1e-6, elapsed_ms / 1000.0), 2),
            }
            if fp32_ref_embs is None:
                fp32_ref_embs = embs
                passed = True
            else:
                report, summary = evaluate_embedding_parity(
                    name,
                    fp32_ref_embs,
                    embs,
                    max_cosine_drop=0.015,
                    candidate_backend=backend,
                    fallback_backend="onnx_cpu",
                )
                passed = bool(report.passed)
                entry["parity_vs_fp32"] = {
                    "mean_cosine": round(summary.mean_cosine_sim, 6),
                    "min_cosine": round(summary.min_cosine_sim, 6),
                    "passed_0_985_gate": passed,
                }
            if passed and elapsed_ms < best_ms:
                best_ms = elapsed_ms
                best_path = path
                best_backend = backend
            results[name] = entry
        finally:
            enc.unload()

    if sweep_json is not None and sweep_json.is_file():
        results["static_ptq_sweep"] = json.loads(sweep_json.read_text(encoding="utf-8"))
    results["selected_for_e2e"] = {
        "model_path": str(best_path),
        "backend": best_backend,
        "total_ms": round(best_ms, 2),
    }
    return results, best_path, best_backend


def _bench_edge_grounder_modes(
    frames: list[np.ndarray],
    ov_model_path: Path,
) -> dict[str, Any]:
    sample = frames[:12]
    prompts = ["a black car", "a person"]

    pt_slow = EdgeOpenVocabAdapter(device="cpu", estimated_vram_mb=0, use_fast_preprocess=False)
    pt_cached = EdgeOpenVocabAdapter(device="cpu", estimated_vram_mb=0, use_fast_preprocess=True)
    ov_runner = OpenVinoMultiTensorRunner(
        ov_model_path,
        performance_hint="LATENCY",
        num_threads=8,
        verify_sha256=True,
        strict_meta=True,
    )
    ov_cached = EdgeOpenVocabAdapter(
        device="cpu",
        estimated_vram_mb=0,
        vision_runner=ov_runner,
        use_fast_preprocess=True,
    )

    try:
        pt_slow.load()
        pt_cached.load()
        ov_cached.load()

        # Warmup all three (including prompt cache population where enabled).
        _ = pt_slow.ground(sample[0], prompts, score_threshold=0.15)
        _ = pt_cached.ground(sample[0], prompts, score_threshold=0.15)
        _ = ov_cached.ground(sample[0], prompts, score_threshold=0.15)

        t0 = time.perf_counter()
        slow_dets = [pt_slow.ground(f, prompts, score_threshold=0.15) for f in sample]
        slow_ms = ((time.perf_counter() - t0) * 1000.0) / len(sample)

        t0 = time.perf_counter()
        cached_dets = [pt_cached.ground(f, prompts, score_threshold=0.15) for f in sample]
        cached_ms = ((time.perf_counter() - t0) * 1000.0) / len(sample)

        t0 = time.perf_counter()
        ov_dets = [ov_cached.ground(f, prompts, score_threshold=0.15) for f in sample]
        ov_ms = ((time.perf_counter() - t0) * 1000.0) / len(sample)

        def _iou_stats(ref_list: list[list[Any]], cand_list: list[list[Any]]) -> dict[str, Any]:
            top1: list[float] = []
            same_cls: list[float] = []
            for r, c in zip(ref_list, cand_list, strict=True):
                if r and c:
                    top1.append(_box_iou(r[0].xyxy, c[0].xyxy))
                    same_cls.append(
                        max(
                            (_box_iou(r[0].xyxy, d.xyxy) for d in c if d.label == r[0].label),
                            default=0.0,
                        )
                    )
                elif not r and not c:
                    top1.append(1.0)
                    same_cls.append(1.0)
                else:
                    top1.append(0.0)
                    same_cls.append(0.0)
            return {
                "mean_top1_iou": round(float(np.mean(top1)), 4),
                "min_top1_iou": round(float(np.min(top1)), 4),
                "mean_best_same_class_iou": round(float(np.mean(same_cls)), 4),
            }

        return {
            "frames": len(sample),
            "pytorch_cpu_slow_baseline": {
                "ms_per_keyframe": round(slow_ms, 2),
                "keyframe_fps": round(1000.0 / max(1e-6, slow_ms), 2),
            },
            "pytorch_cpu_fast_cached_prompts": {
                "ms_per_keyframe": round(cached_ms, 2),
                "keyframe_fps": round(1000.0 / max(1e-6, cached_ms), 2),
                "speedup_vs_baseline": round(slow_ms / max(1e-6, cached_ms), 2),
                "parity_vs_baseline": _iou_stats(slow_dets, cached_dets),
            },
            "openvino_cpu_vision_cached_prompts": {
                "vision_model": str(ov_model_path),
                "ms_per_keyframe": round(ov_ms, 2),
                "keyframe_fps": round(1000.0 / max(1e-6, ov_ms), 2),
                "speedup_vs_baseline": round(slow_ms / max(1e-6, ov_ms), 2),
                "parity_vs_baseline": _iou_stats(slow_dets, ov_dets),
            },
        }
    finally:
        pt_slow.unload()
        pt_cached.unload()
        ov_cached.unload()
        ov_runner.unload()


def _run_e2e_cpu_pair(
    name: str,
    frames: list[np.ndarray],
    *,
    grounder: EdgeOpenVocabAdapter,
    siglip_path: Path,
    siglip_backend: str,
    text_enc: Siglip2Encoder,
    tmp_dir: Path,
) -> dict[str, Any]:
    vis = Siglip2EdgeVisionEncoder(
        siglip_path,
        backend=siglip_backend,  # type: ignore[arg-type]
        require_cuda=False,
        batch_size=8,
        verify_sha256=True,
        strict_meta=True,
        text_encoder=text_enc,
        estimated_vram_mb=0,
    )
    vis.load()
    gov = VramBudgetGovernor(probe=StaticGpuProbe())
    cfg = PipelineConfig.for_open_vocab_classic(
        cam_id=f"cpu-{name}",
        keyframe_interval=8,
        motion_gate=MotionGateConfig(enabled=False),
        reindex_cooldown_frames=20,
        max_crops_per_keyframe=4,
        async_grounding=True,
    )
    idx_unpaced = SemanticVideoIndex(tmp_dir / f"{name}_unpaced.sqlite3", max_entries=5000)
    idx_paced = SemanticVideoIndex(tmp_dir / f"{name}_paced.sqlite3", max_entries=5000)
    try:
        p_unpaced = HotPathPipeline(
            cfg,
            grounder=grounder,
            encoder=vis,
            index=idx_unpaced,
            governor=gov,
            tracker_backend="rust",
            publish_jpeg=False,
        )
        unpaced = _bench_pipeline_frames(
            p_unpaced,
            frames,
            ["a black car", "a person"],
            cam_id=f"cpu-{name}",
            score_threshold=0.15,
        )
        p_paced = HotPathPipeline(
            cfg,
            grounder=grounder,
            encoder=vis,
            index=idx_paced,
            governor=gov,
            tracker_backend="rust",
            publish_jpeg=False,
        )
        paced = _bench_pipeline_frames(
            p_paced,
            frames[:150],
            ["a black car", "a person"],
            cam_id=f"cpu-{name}",
            score_threshold=0.15,
            pace_fps=30.0,
        )
        return {
            "encoder_model": str(siglip_path),
            "encoder_backend": siglip_backend,
            "gpu_vram_mb": 0,
            "unpaced": unpaced,
            "realtime_30fps_paced": paced,
        }
    finally:
        idx_unpaced.close()
        idx_paced.close()
        vis.unload()


def _bench_owlvit_vision_backbone_isolated(
    onnx_path: Path,
    ov_path: Path,
    *,
    iters: int = 8,
) -> dict[str, Any]:
    """Microbenchmark OWL-ViT vision backbone alone (onnx_cpu vs OpenVINO CPU hints)."""
    dummy = np.random.default_rng(42).standard_normal((1, 3, 768, 768)).astype(np.float32)

    ort_runner = OnnxMultiTensorRunner(
        onnx_path, use_cuda=False, verify_sha256=True, strict_meta=True
    )
    try:
        _ = ort_runner.infer({"pixel_values": dummy}, check_finite=False)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = ort_runner.infer({"pixel_values": dummy}, check_finite=False)
        ort_ms = ((time.perf_counter() - t0) * 1000.0) / iters
    finally:
        ort_runner.close()

    configs: list[tuple[str, str, int | None]] = [
        ("openvino_cpu_latency_default", "LATENCY", None),
        ("openvino_cpu_latency_8t", "LATENCY", 8),
        ("openvino_cpu_throughput", "THROUGHPUT", None),
    ]
    out: dict[str, Any] = {
        "input_shape": [1, 3, 768, 768],
        "iters": iters,
        "onnx_cpu": {
            "ms_per_frame": round(ort_ms, 2),
            "fps": round(1000.0 / max(1e-6, ort_ms), 2),
        },
    }
    for label, hint, n_threads in configs:
        ov_r = OpenVinoMultiTensorRunner(
            ov_path,
            performance_hint=hint,  # type: ignore[arg-type]
            num_threads=n_threads,
            verify_sha256=True,
            strict_meta=True,
        )
        try:
            ov_r.load()
            _ = ov_r.infer({"pixel_values": dummy}, check_finite=False)
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = ov_r.infer({"pixel_values": dummy}, check_finite=False)
            ms = ((time.perf_counter() - t0) * 1000.0) / iters
            out[label] = {
                "ms_per_frame": round(ms, 2),
                "fps": round(1000.0 / max(1e-6, ms), 2),
                "speedup_vs_onnx_cpu": round(ort_ms / max(1e-6, ms), 2),
            }
        finally:
            ov_r.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 8 Pure CPU Edge Benchmark")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/benchmarks/wave8_openvino_int8_edge.json"),
    )
    parser.add_argument(
        "--sweep-json",
        type=Path,
        default=Path("eval/results/siglip2_int8_sweep.json"),
    )
    parser.add_argument("--cpu-frames", type=int, default=300)
    parser.add_argument(
        "--isolated-only",
        action="store_true",
        help="Run only zero-Torch isolated vision-backbone microbenchmark and merge into --out",
    )
    args = parser.parse_args()

    ov_xml = Path("data/models/owlvit_base_patch32_vision.xml")
    ov_onnx = Path("data/models/owlvit_base_patch32_vision.onnx")
    ov_grounder_model = ov_xml if ov_xml.is_file() else ov_onnx
    if not ov_grounder_model.is_file() or not ov_onnx.is_file():
        raise FileNotFoundError(
            "Missing OWL-ViT ONNX/OpenVINO model; run eval/export_owlvit_openvino.py first"
        )

    isolated = _bench_owlvit_vision_backbone_isolated(ov_onnx, ov_grounder_model)
    if args.isolated_only:
        report = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
        report["owlvit_vision_backbone_isolated"] = isolated
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"owlvit_vision_backbone_isolated": isolated}, indent=2))
        return

    heldout_crops = _load_heldout_davis_crops(64, 64)
    davis_car = _load_davis_frames("car-shadow", args.cpu_frames)

    report = {"owlvit_vision_backbone_isolated": isolated}
    siglip_res, best_siglip_path, best_siglip_backend = _bench_siglip2_variants(
        heldout_crops,
        sweep_json=args.sweep_json,
    )
    report["cpu_siglip2_micro"] = siglip_res
    report["edge_grounder_keyframe_micro"] = _bench_edge_grounder_modes(
        davis_car,
        ov_grounder_model,
    )

    tmp_obj = tempfile.TemporaryDirectory(prefix="ov_w8_")
    tmp_dir = Path(tmp_obj.name)
    text_enc = Siglip2Encoder(device="cpu", batch_size=8, estimated_vram_mb=0)
    pt_grounder = EdgeOpenVocabAdapter(device="cpu", estimated_vram_mb=0, use_fast_preprocess=False)
    ov_runner = OpenVinoMultiTensorRunner(
        ov_grounder_model,
        performance_hint="LATENCY",
        num_threads=8,
        verify_sha256=True,
        strict_meta=True,
    )
    ov_grounder = EdgeOpenVocabAdapter(
        device="cpu",
        estimated_vram_mb=0,
        vision_runner=ov_runner,
        use_fast_preprocess=True,
    )
    try:
        text_enc.load()
        pt_grounder.load()
        ov_grounder.load()

        w7_baseline = _run_e2e_cpu_pair(
            "w7-baseline",
            davis_car,
            grounder=pt_grounder,
            siglip_path=Path("data/models/siglip2_vision.onnx"),
            siglip_backend="openvino_cpu",
            text_enc=text_enc,
            tmp_dir=tmp_dir,
        )
        w8_optimized = _run_e2e_cpu_pair(
            "w8-openvino",
            davis_car,
            grounder=ov_grounder,
            siglip_path=best_siglip_path,
            siglip_backend=best_siglip_backend,
            text_enc=text_enc,
            tmp_dir=tmp_dir,
        )
        report["cpu_edge_e2e_comparison"] = {
            "wave7_pytorch_grounder_fp32_siglip": w7_baseline,
            "wave8_openvino_grounder_best_siglip": w8_optimized,
        }
    finally:
        pt_grounder.unload()
        ov_grounder.unload()
        ov_runner.unload()
        text_enc.unload()
        tmp_obj.cleanup()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Wave 8 benchmark -> {args.out}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
