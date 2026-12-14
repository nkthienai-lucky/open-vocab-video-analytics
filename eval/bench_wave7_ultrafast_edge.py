"""Wave 7 Ultra-Fast Edge Benchmark (RTX 5060 CUDA + Async + Pure CPU >= 30 FPS)."""

from __future__ import annotations

import argparse
import glob
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from cv_edge_sdk.ingest.protocol import VideoFrame

from ov_analytics.adapters.edge_grounder import EdgeOpenVocabAdapter
from ov_analytics.adapters.owlv2 import Owlv2Adapter, _preprocess_owlv2_bgr_to_nchw
from ov_analytics.adapters.siglip2 import Siglip2Encoder
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline import HotPathPipeline
from ov_analytics.runtime import (
    NvmlGpuProbe,
    Siglip2EdgeVisionEncoder,
    StaticGpuProbe,
    TrtMultiTensorRunner,
    VramBudgetGovernor,
)
from ov_analytics.runtime.precision_gate import evaluate_embedding_parity
from ov_analytics.schemas import MotionGateConfig, PipelineConfig

VN_TRAFFIC_CLIP = Path("../smart-traffic-vn/runs/demo/clip_dense_105650_58s_83s.mp4")


def _load_davis_frames(scene: str, target_count: int = 300) -> list[np.ndarray]:
    paths = sorted(glob.glob(f"data/raw/davis2017/DAVIS/JPEGImages/480p/{scene}/*.jpg"))
    unique = [cv2.imread(p) for p in paths]
    valid = [f for f in unique if f is not None]
    if not valid:
        raise FileNotFoundError(f"No DAVIS frames for {scene}")
    return [valid[i % len(valid)] for i in range(target_count)]


def _load_mp4_frames(path: Path, target_count: int = 200) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    try:
        while len(frames) < target_count:
            ok, img = cap.read()
            if not ok:
                break
            frames.append(img)
    finally:
        cap.release()
    if not frames:
        raise FileNotFoundError(f"Unable to read frames from {path}")
    return [frames[i % len(frames)] for i in range(target_count)]


def _box_iou(b1: tuple[float, ...], b2: tuple[float, ...]) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / max(1e-9, a1 + a2 - inter)


def _bench_pipeline_frames(
    pipeline: HotPathPipeline,
    frames: list[np.ndarray],
    prompts: list[str],
    *,
    cam_id: str,
    score_threshold: float = 0.25,
    pace_fps: float | None = None,
) -> dict[str, Any]:
    lat_ms: list[float] = []
    ground_calls = 0
    indexed_total = 0
    step_sec = (1.0 / float(pace_fps)) if pace_fps is not None and pace_fps > 0.0 else 0.0
    try:
        # Warmup frame 0 (initializes models & sync frame 0)
        f0 = VideoFrame(frame_idx=0, ts_ms=0, frame_bgr=frames[0], cam_id=cam_id)
        _ = pipeline.process_frame(f0, prompts, score_threshold=score_threshold)

        t_all0 = time.perf_counter()
        for idx in range(1, len(frames)):
            if step_sec > 0.0:
                target_t = t_all0 + idx * step_sec
                now_t = time.perf_counter()
                if target_t > now_t:
                    time.sleep(target_t - now_t)
            vf = VideoFrame(
                frame_idx=idx,
                ts_ms=idx * 33,
                frame_bgr=frames[idx],
                cam_id=cam_id,
            )
            t0 = time.perf_counter()
            res = pipeline.process_frame(vf, prompts, score_threshold=score_threshold)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            if res.ran_grounder:
                ground_calls += 1
            indexed_total += res.indexed_count
        elapsed_sec = time.perf_counter() - t_all0
    finally:
        pipeline.close()

    arr = np.sort(np.asarray(lat_ms, dtype=np.float64))
    n = len(arr)
    mean_ms = float(np.mean(arr)) if n > 0 else 0.0
    return {
        "frames_measured": n,
        "elapsed_sec": round(elapsed_sec, 3),
        "wall_fps": round(n / max(1e-6, elapsed_sec), 2),
        "compute_fps": round(1000.0 / max(1e-6, mean_ms), 2) if n > 0 else 0.0,
        "fps": round(n / max(1e-6, elapsed_sec), 2),
        "mean_ms": round(mean_ms, 3),
        "p95_ms": round(float(arr[min(n - 1, int(0.95 * n))]), 3) if n > 0 else 0.0,
        "p99_ms": round(float(arr[min(n - 1, int(0.99 * n))]), 3) if n > 0 else 0.0,
        "ground_updates": ground_calls,
        "embeddings_indexed": indexed_total,
    }


def _bench_gpu_owlv2_cuda_preprocess(
    grounder: Owlv2Adapter,
    frames: list[np.ndarray],
) -> dict[str, Any]:
    prompts = ["a black car", "a person", "shadow"]
    sample = frames[:12]
    _ = grounder.ground(sample[0], prompts, score_threshold=0.2)

    t0 = time.perf_counter()
    for f in sample:
        _ = _preprocess_owlv2_bgr_to_nchw(f, (960, 960))
    cpu_pre_ms = (time.perf_counter() - t0) * 1000.0 / len(sample)

    grounder.use_fast_preprocess = False
    t0 = time.perf_counter()
    slow_dets = [grounder.ground(f, prompts, score_threshold=0.2) for f in sample]
    slow_e2e_ms = (time.perf_counter() - t0) * 1000.0 / len(sample)

    grounder.use_fast_preprocess = True
    t0 = time.perf_counter()
    cuda_dets = [grounder.ground(f, prompts, score_threshold=0.2) for f in sample]
    cuda_e2e_ms = (time.perf_counter() - t0) * 1000.0 / len(sample)

    ious = [
        _box_iou(s[0].xyxy, c[0].xyxy) for s, c in zip(slow_dets, cuda_dets, strict=True) if s and c
    ]
    same_cls_ious = [
        max(
            (_box_iou(s[0].xyxy, d.xyxy) for d in c if d.label == s[0].label),
            default=0.0,
        )
        for s, c in zip(slow_dets, cuda_dets, strict=True)
        if s and c
    ]
    mean_same = round(float(np.mean(same_cls_ious)), 4) if same_cls_ious else 0.0
    min_same = round(float(np.min(same_cls_ious)), 4) if same_cls_ious else 0.0
    return {
        "cpu_opencv_preprocess_ms": round(cpu_pre_ms, 3),
        "hf_slow_ground_e2e_ms": round(slow_e2e_ms, 3),
        "cuda_fast_ground_e2e_ms": round(cuda_e2e_ms, 3),
        "e2e_speedup": round(slow_e2e_ms / max(1e-6, cuda_e2e_ms), 2),
        "parity_pairs": len(ious),
        "mean_top1_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "min_top1_iou": round(float(np.min(ious)), 4) if ious else 0.0,
        "mean_best_same_class_iou": mean_same,
        "min_best_same_class_iou": min_same,
    }


def _bench_cpu_siglip2(crops: list[np.ndarray]) -> dict[str, Any]:
    fp32_path = Path("data/models/siglip2_vision.onnx")
    int8_path = Path("data/models/siglip2_vision_int8_cpu.onnx")
    results: dict[str, Any] = {}
    embs_ref: np.ndarray | None = None

    for key, model_p, backend in (
        ("onnx_cpu_fp32", fp32_path, "onnx_cpu"),
        ("openvino_cpu_fp32", fp32_path, "openvino_cpu"),
        ("onnx_cpu_int8", int8_path, "onnx_cpu"),
        ("openvino_cpu_int8", int8_path, "openvino_cpu"),
    ):
        if not model_p.is_file():
            continue
        enc = Siglip2EdgeVisionEncoder(
            model_p,
            backend=backend,  # type: ignore[arg-type]
            require_cuda=False,
            batch_size=8,
            verify_sha256=True,
            strict_meta=True,
        )
        try:
            _ = enc.encode_crops(crops[:8])
            t0 = time.perf_counter()
            out = enc.encode_crops(crops)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if key == "onnx_cpu_fp32":
                embs_ref = out
            parity = None
            if embs_ref is not None and key != "onnx_cpu_fp32":
                gate_rep, ps = evaluate_embedding_parity(
                    key,
                    embs_ref,
                    out,
                    max_cosine_drop=0.015,
                    candidate_backend=backend,
                    fallback_backend="onnx_cpu",
                )
                parity = {
                    "mean_cosine": round(ps.mean_cosine_sim, 5),
                    "min_cosine": round(ps.min_cosine_sim, 5),
                    "passed_0_985_gate": bool(gate_rep.passed),
                }
            results[key] = {
                "elapsed_ms": round(elapsed_ms, 2),
                "ms_per_crop": round(elapsed_ms / len(crops), 3),
                "throughput_fps": round(len(crops) / max(1e-6, elapsed_ms / 1000.0), 2),
                "parity_vs_fp32": parity,
            }
        except Exception as exc:
            results[key] = {"error": str(exc)}
        finally:
            enc.unload()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 7 Ultra-Fast Edge Benchmark")
    parser.add_argument("--cpu-frames", type=int, default=300)
    parser.add_argument("--gpu-frames", type=int, default=300)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument(
        "--out", type=Path, default=Path("docs/benchmarks/wave7_ultrafast_edge.json")
    )
    args = parser.parse_args()

    davis_car = _load_davis_frames("car-shadow", target_count=max(args.cpu_frames, args.gpu_frames))
    cpu_crops = [cv2.resize(davis_car[i % len(davis_car)], (224, 224)) for i in range(64)]

    tmp_dir_obj = tempfile.TemporaryDirectory(prefix="ov_w7_")
    tmp_dir = Path(tmp_dir_obj.name)
    report: dict[str, Any] = {}

    try:
        # 1. Pure CPU SigLIP 2 benchmark (FP32 vs INT8, onnx_cpu vs openvino_cpu)
        report["cpu_siglip2_micro"] = _bench_cpu_siglip2(cpu_crops)

        # Pick fastest parity-passing CPU SigLIP 2 model for E2E CPU test
        siglip_fp32_path = Path("data/models/siglip2_vision.onnx")
        siglip_int8_path = Path("data/models/siglip2_vision_int8_cpu.onnx")
        use_int8_e2e = siglip_int8_path.is_file() and report["cpu_siglip2_micro"].get(
            "openvino_cpu_int8", {}
        ).get("parity_vs_fp32", {}).get("passed_0_985_gate", False)
        cpu_siglip_path = siglip_int8_path if use_int8_e2e else siglip_fp32_path
        cpu_siglip_backend = "openvino_cpu"
        if "error" in report["cpu_siglip2_micro"].get("openvino_cpu_int8", {}) and use_int8_e2e:
            cpu_siglip_backend = "onnx_cpu"

        # 2. Pure CPU E2E Open-Vocab Pipeline (target >= 30 FPS on i7-10700)
        cpu_text_enc = Siglip2Encoder(device="cpu", batch_size=8, estimated_vram_mb=0)
        cpu_text_enc.load()
        cpu_edge_vis = Siglip2EdgeVisionEncoder(
            cpu_siglip_path,
            backend=cpu_siglip_backend,  # type: ignore[arg-type]
            require_cuda=False,
            batch_size=8,
            verify_sha256=True,
            strict_meta=True,
            text_encoder=cpu_text_enc,
            estimated_vram_mb=0,
        )
        cpu_edge_vis.load()
        cpu_grounder = EdgeOpenVocabAdapter(device="cpu", estimated_vram_mb=0)
        cpu_grounder.load()
        cpu_idx = SemanticVideoIndex(tmp_dir / "cpu_e2e.sqlite3", max_entries=5000)
        cpu_gov = VramBudgetGovernor(probe=StaticGpuProbe())

        cpu_cfg = PipelineConfig.for_open_vocab(
            cam_id="cpu-edge-cam0",
            keyframe_interval=8,
            motion_gate=MotionGateConfig(enabled=False),
            reindex_cooldown_frames=20,
            max_crops_per_keyframe=4,
            async_grounding=True,
        )
        cpu_pipe = HotPathPipeline(
            cpu_cfg,
            grounder=cpu_grounder,
            encoder=cpu_edge_vis,
            index=cpu_idx,
            governor=cpu_gov,
            tracker_backend="rust",
            publish_jpeg=False,
        )
        cpu_idx_rt = SemanticVideoIndex(tmp_dir / "cpu_e2e_rt.sqlite3", max_entries=5000)
        cpu_pipe_rt = HotPathPipeline(
            cpu_cfg,
            grounder=cpu_grounder,
            encoder=cpu_edge_vis,
            index=cpu_idx_rt,
            governor=cpu_gov,
            tracker_backend="rust",
            publish_jpeg=False,
        )
        try:
            cpu_e2e_stats = _bench_pipeline_frames(
                cpu_pipe,
                davis_car[: args.cpu_frames],
                ["a black car", "a person"],
                cam_id="cpu-edge-cam0",
                score_threshold=0.15,
            )
            cpu_rt_stats = _bench_pipeline_frames(
                cpu_pipe_rt,
                davis_car[:150],
                ["a black car", "a person"],
                cam_id="cpu-edge-cam0",
                score_threshold=0.15,
                pace_fps=30.0,
            )
            cpu_e2e_stats.update(
                {
                    "grounder_model": cpu_grounder.model_id,
                    "encoder_backend": cpu_siglip_backend,
                    "encoder_model": str(cpu_siglip_path),
                    "async_grounding": True,
                    "max_crops_per_keyframe": 4,
                    "gpu_vram_mb": 0,
                    "realtime_30fps_paced": cpu_rt_stats,
                }
            )
            report["cpu_edge_e2e_30fps"] = cpu_e2e_stats
        finally:
            cpu_idx.close()
            cpu_idx_rt.close()
            cpu_edge_vis.unload()
            cpu_grounder.unload()
            cpu_text_enc.unload()

        # 3. GPU RTX 5060 benchmarks (if not --cpu-only)
        if not args.cpu_only:
            probe = NvmlGpuProbe(device_index=0)
            baseline_nvml = probe.used_vram_mb()
            gpu_cfg_ref = PipelineConfig.for_open_vocab(cam_id="gpu-w7-ref")
            gov = VramBudgetGovernor(gpu_cfg_ref.vram_budget, probe=probe)
            owl_runner = TrtMultiTensorRunner(
                "data/models/owlv2_vision_fp16.engine",
                backend_name="trt_fp16",
                verify_sha256=True,
                strict_meta=True,
            )
            gpu_grounder = Owlv2Adapter(
                estimated_vram_mb=800,
                governor=gov,
                vision_runner=owl_runner,
                use_fast_preprocess=True,
            )
            gpu_text_enc = Siglip2Encoder(device="cpu", batch_size=8, estimated_vram_mb=0)
            gpu_text_enc.load()
            gpu_siglip = Siglip2EdgeVisionEncoder(
                "data/models/siglip2_vision_fp16.engine",
                backend="trt_fp16",
                require_cuda=True,
                batch_size=8,
                verify_sha256=True,
                strict_meta=True,
                estimated_vram_mb=1200,
                text_encoder=gpu_text_enc,
                governor=gov,
            )
            gpu_grounder.load()
            gpu_siglip.load()

            try:
                report["gpu_owlv2_cuda_preprocess"] = _bench_gpu_owlv2_cuda_preprocess(
                    gpu_grounder, davis_car
                )
                gpu_grounder.use_fast_preprocess = True

                # Compare sync baseline vs Wave 7 async + crop cap on dense scene.
                if VN_TRAFFIC_CLIP.is_file():
                    dense_frames = _load_mp4_frames(VN_TRAFFIC_CLIP, target_count=200)
                    dense_prompts = ["motorbike", "car", "person", "helmet"]
                    scene_tag = "vn_traffic_dense_200f"
                else:
                    dense_frames = davis_car[: args.gpu_frames]
                    dense_prompts = ["a black car", "a person", "shadow"]
                    scene_tag = "davis_car_shadow"

                sync_idx = SemanticVideoIndex(tmp_dir / "gpu_sync.sqlite3", max_entries=10_000)
                async_idx = SemanticVideoIndex(tmp_dir / "gpu_async.sqlite3", max_entries=10_000)
                try:
                    p_sync = HotPathPipeline(
                        PipelineConfig.for_open_vocab(
                            cam_id="gpu-sync",
                            keyframe_interval=5,
                            motion_gate=MotionGateConfig(enabled=False),
                            max_crops_per_keyframe=0,
                            async_grounding=False,
                        ),
                        grounder=gpu_grounder,
                        encoder=gpu_siglip,
                        index=sync_idx,
                        governor=gov,
                        tracker_backend="rust",
                        publish_jpeg=False,
                    )
                    sync_res = _bench_pipeline_frames(
                        p_sync, dense_frames, dense_prompts, cam_id="gpu-sync", score_threshold=0.22
                    )

                    p_async = HotPathPipeline(
                        PipelineConfig.for_open_vocab(
                            cam_id="gpu-wave7",
                            keyframe_interval=5,
                            motion_gate=MotionGateConfig(enabled=False),
                            max_crops_per_keyframe=6,
                            async_grounding=True,
                        ),
                        grounder=gpu_grounder,
                        encoder=gpu_siglip,
                        index=async_idx,
                        governor=gov,
                        tracker_backend="rust",
                        publish_jpeg=False,
                    )
                    async_res = _bench_pipeline_frames(
                        p_async,
                        dense_frames,
                        dense_prompts,
                        cam_id="gpu-wave7",
                        score_threshold=0.22,
                    )
                    peak_nvml = probe.used_vram_mb()
                    report["gpu_e2e_rtx5060"] = {
                        "scene": scene_tag,
                        "sync_baseline": sync_res,
                        "wave7_cuda_async_cropcap6": async_res,
                        "fps_speedup": round(async_res["fps"] / max(1e-6, sync_res["fps"]), 2),
                        "baseline_nvml_vram_mb": baseline_nvml,
                        "peak_nvml_vram_mb": peak_nvml,
                        "hard_ceiling_mb": gpu_cfg_ref.vram_budget.hard_ceiling_mb,
                    }
                finally:
                    sync_idx.close()
                    async_idx.close()
            finally:
                gpu_grounder.unload()
                owl_runner.close()
                gpu_siglip.unload()
                gpu_text_enc.unload()

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        tmp_dir_obj.cleanup()


if __name__ == "__main__":
    main()
