"""Real RTX 5060 sm_120 benchmark: ONNX CUDA vs TRT 10.16 FP16, Precision Gate & 3-Tier Soak."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
from cv_edge_sdk.export.trt_builder import build_trt_engine
from cv_edge_sdk.inference.runner import build_sidecar_meta, sha256_file, write_sidecar_meta
from cv_edge_sdk.observability.errors import AppError
from onnx import TensorProto, helper, numpy_helper

from ov_analytics.adapters import (
    Sam2VideoTrackerAdapter,
    Siglip2Encoder,
    SmolVLM2Adapter,
    export_siglip2_vision_onnx,
)
from ov_analytics.errors import OV_ERROR_REGISTRY
from ov_analytics.runtime import (
    NvmlGpuProbe,
    Siglip2EdgeVisionEncoder,
    VramBudgetGovernor,
    assert_precision_gate_passed,
    create_multi_tensor_runner,
    evaluate_embedding_parity,
    preprocess_siglip2_crops,
)
from ov_analytics.schemas import BoxPromptSpec, VramBudgetConfig


def _load_davis_frames(davis_root: Path, count: int = 64) -> list[np.ndarray]:
    img_root = davis_root / "JPEGImages" / "480p"
    all_imgs = sorted(img_root.rglob("*.jpg"))
    if len(all_imgs) < count:
        raise FileNotFoundError(
            f"Expected >= {count} DAVIS frames under {img_root}, got {len(all_imgs)}"
        )
    step = max(1, len(all_imgs) // count)
    picked = [all_imgs[i * step] for i in range(count)]
    frames: list[np.ndarray] = []
    for p in picked:
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Failed to load frame {p}")
        frames.append(img)
    return frames


def _load_davis_clip(davis_root: Path, clip_idx: int, length: int = 4) -> list[np.ndarray]:
    img_root = davis_root / "JPEGImages" / "480p"
    seq_dirs = sorted(p for p in img_root.iterdir() if p.is_dir())
    if not seq_dirs:
        raise FileNotFoundError(f"No DAVIS sequence directories under {img_root}")
    seq_dir = seq_dirs[clip_idx % len(seq_dirs)]
    imgs = sorted(seq_dir.glob("*.jpg"))[:length]
    if len(imgs) < length:
        raise FileNotFoundError(f"Expected >= {length} frames in {seq_dir}, got {len(imgs)}")
    frames: list[np.ndarray] = []
    for p in imgs:
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Failed to load frame {p}")
        frames.append(img)
    return frames


def _build_static_multi_io_onnx(onnx_path: Path) -> Path:
    """Create a static-shape 2-input / 2-output ONNX graph without importing PyTorch."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    w_mat = rng.normal(0.0, 0.25, size=(16, 16)).astype(np.float32)

    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, [4, 16])
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 16])
    sum_info = helper.make_tensor_value_info("sum_proj", TensorProto.FLOAT, [4, 16])
    diff_info = helper.make_tensor_value_info("diff_act", TensorProto.FLOAT, [4, 16])

    w_init = numpy_helper.from_array(w_mat, name="proj_w")
    add_n = helper.make_node("Add", inputs=["x", "y"], outputs=["xy_sum"])
    mm_n = helper.make_node("MatMul", inputs=["xy_sum", "proj_w"], outputs=["sum_proj"])
    sub_n = helper.make_node("Sub", inputs=["x", "y"], outputs=["xy_diff"])
    relu_n = helper.make_node("Relu", inputs=["xy_diff"], outputs=["diff_act"])

    graph = helper.make_graph(
        [add_n, mm_n, sub_n, relu_n],
        "m5_multi_io_parity",
        [x_info, y_info],
        [sum_info, diff_info],
        initializer=[w_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save_model(model, str(onnx_path))
    meta = build_sidecar_meta(
        precision="fp32",
        onnx_sha256=sha256_file(onnx_path),
        input_name="x",
        output_names=("sum_proj", "diff_act"),
        input_shapes={"min": (4, 16), "opt": (4, 16), "max": (4, 16)},
    )
    write_sidecar_meta(onnx_path, meta)
    return onnx_path


def _bench_vision_encoder(
    encode_fn: Any,
    frames_count: int,
    probe: NvmlGpuProbe,
) -> tuple[np.ndarray, float, float, int]:
    """Warm up once, then time 3 repeated passes over 64 crops for stable FPS/latency."""
    _ = encode_fn()
    peak_nvml = probe.used_vram_mb()
    repeats = 3
    t0 = time.perf_counter()
    embs: np.ndarray | None = None
    for _ in range(repeats):
        embs = encode_fn()
        peak_nvml = max(peak_nvml, probe.used_vram_mb())
    elapsed_sec = time.perf_counter() - t0
    assert embs is not None
    total_samples = frames_count * repeats
    fps = float(total_samples) / max(elapsed_sec, 1e-6)
    ms_per_frame = (elapsed_sec * 1000.0) / float(total_samples)
    return embs, round(fps, 2), round(ms_per_frame, 3), int(peak_nvml)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M5 RTX 5060 ONNX/TRT edge benchmark.")
    parser.add_argument("--davis-root", type=Path, default=Path("data/raw/davis2017/DAVIS"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/models"))
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--soak-cycles", type=int, default=5)
    parser.add_argument("--skip-export", action="store_true")
    args = parser.parse_args()

    frames = _load_davis_frames(args.davis_root, count=args.frames)
    nchw_frames = preprocess_siglip2_crops(frames, size_hw=(224, 224))
    args.models_dir.mkdir(parents=True, exist_ok=True)
    probe = NvmlGpuProbe(device_index=0)

    # 1. Export SigLIP 2 Vision to ONNX & compile TensorRT 10.16 FP16 engine.
    onnx_path = args.models_dir / "siglip2_vision.onnx"
    engine_path = args.models_dir / "siglip2_vision_fp16.engine"
    if not (args.skip_export and onnx_path.exists() and engine_path.exists()):
        export_siglip2_vision_onnx(onnx_path, opset=17, device="cpu", imgsz_hw=(224, 224))
        build_trt_engine(
            onnx_path,
            engine_path,
            precision="fp16",
            min_shape=(1, 3, 224, 224),
            opt_shape=(8, 3, 224, 224),
            max_shape=(32, 3, 224, 224),
            imgsz_hw=(224, 224),
            workspace_mb=2048,
            registry=OV_ERROR_REGISTRY,
        )

    # Benchmark 2a (tensor-only): pre-resized (64, 3, 224, 224) across all 3 backends.
    # Benchmark 2b (end-to-end): 854x480 BGR crops (including CPU resize/normalize) across all 3.
    pt_encoder = Siglip2Encoder(batch_size=8)
    pt_tensor_embs, pt_tensor_fps, pt_tensor_ms, pt_tensor_nvml = _bench_vision_encoder(
        lambda: pt_encoder.encode_preprocessed_nchw(nchw_frames),
        len(frames),
        probe,
    )
    pt_e2e_embs, pt_e2e_fps, pt_e2e_ms, pt_e2e_nvml = _bench_vision_encoder(
        lambda: pt_encoder.encode_crops(frames),
        len(frames),
        probe,
    )
    pt_torch_mb = round(pt_encoder.last_peak_vram_mb or 0.0, 1)
    pt_encoder.unload()
    gc.collect()

    onnx_encoder = Siglip2EdgeVisionEncoder(
        onnx_path,
        backend="onnx_cuda",
        require_cuda=True,
        batch_size=8,
        verify_sha256=True,
        strict_meta=True,
    )
    onnx_tensor_embs, onnx_tensor_fps, onnx_tensor_ms, onnx_tensor_nvml = _bench_vision_encoder(
        lambda: onnx_encoder.encode_preprocessed_nchw(nchw_frames),
        len(frames),
        probe,
    )
    onnx_e2e_embs, onnx_e2e_fps, onnx_e2e_ms, onnx_e2e_nvml = _bench_vision_encoder(
        lambda: onnx_encoder.encode_crops(frames),
        len(frames),
        probe,
    )
    onnx_encoder.unload()

    trt_encoder = Siglip2EdgeVisionEncoder(
        engine_path,
        backend="trt_fp16",
        require_cuda=True,
        batch_size=8,
        verify_sha256=True,
        strict_meta=True,
    )
    trt_tensor_embs, trt_tensor_fps, trt_tensor_ms, trt_tensor_nvml = _bench_vision_encoder(
        lambda: trt_encoder.encode_preprocessed_nchw(nchw_frames),
        len(frames),
        probe,
    )
    trt_e2e_embs, trt_e2e_fps, trt_e2e_ms, trt_e2e_nvml = _bench_vision_encoder(
        lambda: trt_encoder.encode_crops(frames),
        len(frames),
        probe,
    )
    trt_encoder.unload()

    # Numerical backend parity (FP32 ONNX CUDA vs FP16 TensorRT vs BF16 PyTorch on identical NCHW).
    num_rep, num_sum = evaluate_embedding_parity(
        "siglip2_vision_backend_trt_vs_onnx",
        onnx_tensor_embs,
        trt_tensor_embs,
        max_cosine_drop=0.005,
        candidate_backend="trt_fp16",
        fallback_backend="onnx_cuda",
    )
    assert_precision_gate_passed(num_rep)

    pt_vs_onnx_tensor_rep, pt_vs_onnx_tensor_sum = evaluate_embedding_parity(
        "siglip2_vision_tensor_onnx_vs_pt",
        pt_tensor_embs,
        onnx_tensor_embs,
        max_cosine_drop=0.005,
        candidate_backend="onnx_cuda",
        fallback_backend="pytorch_bf16",
    )
    assert_precision_gate_passed(pt_vs_onnx_tensor_rep)

    # End-to-end preprocessing parity (PyTorch BF16 PIL vs OpenCV INTER_AREA + ONNX/TRT).
    onnx_e2e_rep, onnx_e2e_sum = evaluate_embedding_parity(
        "siglip2_vision_e2e_onnx_vs_pt",
        pt_e2e_embs,
        onnx_e2e_embs,
        max_cosine_drop=0.030,
        candidate_backend="onnx_cuda",
        fallback_backend="pytorch_bf16",
    )
    assert_precision_gate_passed(onnx_e2e_rep)
    assert onnx_e2e_sum.mean_cosine_sim >= 0.985, (
        f"Unexpected E2E ONNX mean cosine drop: {onnx_e2e_sum.mean_cosine_sim}"
    )

    trt_e2e_rep, trt_e2e_sum = evaluate_embedding_parity(
        "siglip2_vision_e2e_trt_vs_pt",
        pt_e2e_embs,
        trt_e2e_embs,
        max_cosine_drop=0.030,
        candidate_backend="trt_fp16",
        fallback_backend="onnx_cuda",
    )
    assert_precision_gate_passed(trt_e2e_rep)
    assert trt_e2e_sum.mean_cosine_sim >= 0.985, (
        f"Unexpected E2E TRT mean cosine drop: {trt_e2e_sum.mean_cosine_sim}"
    )

    # 3. MultiTensorRunner ONNX CUDA vs TRT 10.16 FP16 static 2-input/2-output parity.
    multi_onnx = _build_static_multi_io_onnx(args.models_dir / "multi_io_test.onnx")
    multi_engine = args.models_dir / "multi_io_test_fp16.engine"
    build_trt_engine(
        multi_onnx,
        multi_engine,
        precision="fp16",
        imgsz_hw=(4, 16),
        workspace_mb=512,
        registry=OV_ERROR_REGISTRY,
    )
    m_onnx = create_multi_tensor_runner(
        multi_onnx, "onnx_cuda", require_cuda=True, strict_meta=True
    )
    m_trt = create_multi_tensor_runner(multi_engine, "trt_fp16", strict_meta=True)
    rng = np.random.default_rng(77)
    x_in = rng.normal(size=(4, 16)).astype(np.float32)
    y_in = rng.normal(size=(4, 16)).astype(np.float32)
    out_onnx = m_onnx.infer_multi({"x": x_in, "y": y_in})
    out_trt = m_trt.infer_multi({"x": x_in, "y": y_in})
    m_onnx.close()
    m_trt.close()
    multi_rep, multi_sum = evaluate_embedding_parity(
        "multi_tensor_runner_2io_sum_proj",
        out_onnx["sum_proj"],
        out_trt["sum_proj"],
        max_cosine_drop=0.005,
        candidate_backend="trt_fp16",
        fallback_backend="onnx_cuda",
    )
    assert_precision_gate_passed(multi_rep)
    assert np.all(np.isfinite(out_trt["sum_proj"])) and np.all(np.isfinite(out_trt["diff_act"]))
    diff_act_raw_max = float(np.max(np.abs(out_onnx["diff_act"] - out_trt["diff_act"])))
    multi_raw_max_diff = max(multi_sum.raw_max_abs_diff, diff_act_raw_max)
    assert multi_raw_max_diff <= 0.01, (
        f"MultiTensorRunner raw FP16 drift exceeded 0.01: {multi_raw_max_diff}"
    )

    # 4. 5-cycle 3-Tier VramBudgetGovernor Stress Soak (<= 6656 MiB NVML, zero CV_VRAM_001/002).
    soak_cfg = VramBudgetConfig(
        hard_ceiling_mb=6656,
        hot_tier_mb=2200,
        mask_tier_mb=1800,
        vlm_tier_mb=3500,
    )
    gov = VramBudgetGovernor(soak_cfg, probe=probe)
    soak_siglip = Siglip2EdgeVisionEncoder(
        engine_path,
        backend="trt_fp16",
        require_cuda=True,
        batch_size=8,
        estimated_vram_mb=2200,
        governor=gov,
    )
    soak_sam2 = Sam2VideoTrackerAdapter(estimated_vram_mb=1800, governor=gov)
    soak_vlm = SmolVLM2Adapter(
        estimated_vram_mb=3500,
        response_format="vqa_yesno",
        max_frames=4,
        max_image_size=384,
        max_new_tokens=16,
        governor=gov,
    )

    soak_peak_nvml = probe.used_vram_mb()
    cv_vram_001_events = 0
    cv_vram_002_events = 0
    mask_shed_verified = 0
    cycle_logs: list[dict[str, Any]] = []

    for cyc in range(args.soak_cycles):
        c_frames = _load_davis_clip(args.davis_root, cyc, length=4)
        try:
            _ = soak_siglip.encode_crops(c_frames)
            hot_nvml = probe.used_vram_mb()

            sid = f"soak-cyc-{cyc}"
            _ = soak_sam2.start_session(
                sid,
                c_frames[0],
                {1: BoxPromptSpec(xyxy=(40.0, 40.0, 220.0, 220.0), label="obj")},
                frame_idx=0,
                ts_ms=0,
            )
            _ = soak_sam2.propagate_frame(sid, c_frames[1], frame_idx=1, ts_ms=40)
            mask_nvml = probe.used_vram_mb()
            coresident = soak_siglip.is_loaded and soak_sam2.is_loaded

            vlm_out = soak_vlm.verify_event(f"soak-ev-{cyc}", c_frames, "a moving object outdoors")
            vlm_nvml = probe.used_vram_mb()
            mask_was_shed = (not soak_sam2.is_loaded) and gov.resident_mb_for("mask") == 0
            if mask_was_shed:
                mask_shed_verified += 1
            soak_vlm.unload()
            gov.evict_tier("vlm")

            soak_peak_nvml = max(soak_peak_nvml, hot_nvml, mask_nvml, vlm_nvml)
            cycle_logs.append(
                {
                    "cycle": cyc,
                    "coresident_hot_mask": coresident,
                    "mask_was_shed": mask_was_shed,
                    "vlm_verified": vlm_out.verified,
                    "hot_nvml_mb": int(hot_nvml),
                    "mask_nvml_mb": int(mask_nvml),
                    "vlm_nvml_mb": int(vlm_nvml),
                }
            )
        except AppError as exc:
            if exc.code_str == "CV_VRAM_001":
                cv_vram_001_events += 1
            elif exc.code_str == "CV_VRAM_002":
                cv_vram_002_events += 1
            raise

    soak_siglip.unload()
    soak_sam2.unload()
    soak_vlm.unload()
    for t in ("vlm", "mask", "hot"):
        gov.evict_tier(t)

    report: dict[str, Any] = {
        "hardware": {
            "gpu_total_vram_mb": probe.total_vram_mb(),
            "hard_ceiling_mb": 6656,
            "onnx_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 2),
            "trt_fp16_engine_mb": round(engine_path.stat().st_size / (1024.0 * 1024.0), 2),
        },
        "siglip2_vision_224": {
            "num_frames": len(frames),
            "batch_size": 8,
            "tensor_only": {
                "pytorch_bf16": {
                    "fps": pt_tensor_fps,
                    "mean_latency_ms": pt_tensor_ms,
                    "peak_torch_vram_mb": pt_torch_mb,
                    "peak_nvml_vram_mb": pt_tensor_nvml,
                },
                "onnx_cuda": {
                    "fps": onnx_tensor_fps,
                    "mean_latency_ms": onnx_tensor_ms,
                    "peak_nvml_vram_mb": onnx_tensor_nvml,
                    "speedup_vs_pytorch": round(onnx_tensor_fps / max(pt_tensor_fps, 1e-6), 2),
                    "min_cosine_vs_pytorch": round(pt_vs_onnx_tensor_sum.min_cosine_sim, 6),
                    "gate_passed": pt_vs_onnx_tensor_rep.passed,
                },
                "trt_fp16": {
                    "fps": trt_tensor_fps,
                    "mean_latency_ms": trt_tensor_ms,
                    "peak_nvml_vram_mb": trt_tensor_nvml,
                    "speedup_vs_pytorch": round(trt_tensor_fps / max(pt_tensor_fps, 1e-6), 2),
                    "speedup_vs_onnx": round(trt_tensor_fps / max(onnx_tensor_fps, 1e-6), 2),
                    "backend_min_cosine_vs_onnx": round(num_sum.min_cosine_sim, 6),
                    "backend_mean_cosine_vs_onnx": round(num_sum.mean_cosine_sim, 6),
                    "backend_max_abs_diff_vs_onnx": round(num_sum.raw_max_abs_diff, 6),
                    "backend_gate_passed": num_rep.passed,
                },
            },
            "e2e_crops_854x480": {
                "pytorch_bf16_pil": {
                    "fps": pt_e2e_fps,
                    "mean_latency_ms": pt_e2e_ms,
                    "peak_nvml_vram_mb": pt_e2e_nvml,
                },
                "onnx_cuda_opencv": {
                    "fps": onnx_e2e_fps,
                    "mean_latency_ms": onnx_e2e_ms,
                    "peak_nvml_vram_mb": onnx_e2e_nvml,
                    "speedup_vs_pytorch": round(onnx_e2e_fps / max(pt_e2e_fps, 1e-6), 2),
                    "e2e_min_cosine_sim": round(onnx_e2e_sum.min_cosine_sim, 6),
                    "e2e_mean_cosine_sim": round(onnx_e2e_sum.mean_cosine_sim, 6),
                    "e2e_gate_passed": onnx_e2e_rep.passed,
                },
                "trt_fp16_opencv": {
                    "fps": trt_e2e_fps,
                    "mean_latency_ms": trt_e2e_ms,
                    "peak_nvml_vram_mb": trt_e2e_nvml,
                    "speedup_vs_pytorch": round(trt_e2e_fps / max(pt_e2e_fps, 1e-6), 2),
                    "e2e_min_cosine_sim": round(trt_e2e_sum.min_cosine_sim, 6),
                    "e2e_mean_cosine_sim": round(trt_e2e_sum.mean_cosine_sim, 6),
                    "e2e_gate_passed": trt_e2e_rep.passed,
                },
            },
        },
        "multi_tensor_runner_parity": {
            "inputs": ["x(4,16)", "y(4,16)"],
            "outputs": ["sum_proj(4,16)", "diff_act(4,16)"],
            "sum_proj_min_cosine_sim": round(multi_sum.min_cosine_sim, 6),
            "sum_proj_raw_max_abs_diff": round(multi_sum.raw_max_abs_diff, 6),
            "diff_act_raw_max_abs_diff": round(diff_act_raw_max, 6),
            "max_raw_abs_diff_all_outputs": round(multi_raw_max_diff, 6),
            "gate_passed": multi_rep.passed,
        },
        "vram_governor_3tier_soak": {
            "cycles": args.soak_cycles,
            "mask_shed_verified": mask_shed_verified,
            "peak_nvml_vram_mb": int(soak_peak_nvml),
            "within_hard_ceiling": int(soak_peak_nvml) <= 6656,
            "cv_vram_001_events": cv_vram_001_events,
            "cv_vram_002_events": cv_vram_002_events,
            "cycles_detail": cycle_logs,
        },
    }

    out_path = Path("docs/benchmarks/m5_edge_optimization_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
