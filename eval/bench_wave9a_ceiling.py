"""Wave 9A Ceiling Benchmark (RTX 5060 4K Hot-Path + Pure CPU Edge Async Embed & 512x512)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.bench_wave7_ultrafast_edge import (  # noqa: E402
    VN_TRAFFIC_CLIP,
    _bench_pipeline_frames,
    _box_iou,
    _load_davis_frames,
    _load_mp4_frames,
)
from ov_analytics.adapters.edge_grounder import EdgeOpenVocabAdapter  # noqa: E402
from ov_analytics.adapters.owlv2 import Owlv2Adapter  # noqa: E402
from ov_analytics.adapters.siglip2 import Siglip2Encoder  # noqa: E402
from ov_analytics.index.semantic_store import SemanticVideoIndex  # noqa: E402
from ov_analytics.pipeline import HotPathPipeline  # noqa: E402
from ov_analytics.runtime import (  # noqa: E402
    NvmlGpuProbe,
    OpenVinoMultiTensorRunner,
    Siglip2EdgeVisionEncoder,
    StaticGpuProbe,
    TrtMultiTensorRunner,
    VramBudgetGovernor,
)
from ov_analytics.schemas import MotionGateConfig, PipelineConfig  # noqa: E402


def _bench_pipeline_with_async_drain(
    pipeline: HotPathPipeline,
    frames: list[np.ndarray],
    prompts: list[str],
    *,
    cam_id: str,
    score_threshold: float,
    pace_fps: float | None = None,
) -> dict[str, Any]:
    """Run _bench_pipeline_frames and gather background async_embed_stats before closing."""
    lat_ms: list[float] = []
    ground_calls = 0
    sync_indexed = 0
    step_sec = (1.0 / float(pace_fps)) if pace_fps is not None and pace_fps > 0.0 else 0.0
    from cv_edge_sdk.ingest.protocol import VideoFrame

    try:
        f0 = VideoFrame(frame_idx=0, ts_ms=0, frame_bgr=frames[0], cam_id=cam_id)
        _ = pipeline.process_frame(f0, prompts, score_threshold=score_threshold)

        t_all0 = time.perf_counter()
        for idx in range(1, len(frames)):
            if step_sec > 0.0:
                target_t = t_all0 + idx * step_sec
                now_t = time.perf_counter()
                if target_t > now_t:
                    time.sleep(target_t - now_t)
            vf = VideoFrame(frame_idx=idx, ts_ms=idx * 33, frame_bgr=frames[idx], cam_id=cam_id)
            t0 = time.perf_counter()
            res = pipeline.process_frame(vf, prompts, score_threshold=score_threshold)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            if res.ran_grounder:
                ground_calls += 1
            sync_indexed += res.indexed_count
        elapsed_sec = time.perf_counter() - t_all0

        if pipeline._async_embedder is not None:
            drained = pipeline._async_embedder.drain(timeout_sec=3.0)
            if not drained:
                raise RuntimeError(
                    f"AsyncEmbedIndexWorker failed to drain within 3.0s for {cam_id}"
                )
        embed_stats = pipeline.async_embed_stats()
        if int(embed_stats.get("failed", 0)) > 0:
            raise RuntimeError(f"AsyncEmbedIndexWorker recorded failures: {embed_stats}")
    finally:
        pipeline.close()

    arr = np.sort(np.asarray(lat_ms, dtype=np.float64))
    n = len(arr)
    mean_ms = float(np.mean(arr)) if n > 0 else 0.0
    async_indexed = int(embed_stats.get("indexed_total", 0))
    return {
        "frames_measured": n,
        "elapsed_sec": round(elapsed_sec, 3),
        "wall_fps": round(n / max(1e-6, elapsed_sec), 2),
        "compute_fps": round(1000.0 / max(1e-6, mean_ms), 2) if n > 0 else 0.0,
        "mean_ms": round(mean_ms, 3),
        "p95_ms": round(float(arr[min(n - 1, int(0.95 * n))]), 3) if n > 0 else 0.0,
        "p99_ms": round(float(arr[min(n - 1, int(0.99 * n))]), 3) if n > 0 else 0.0,
        "ground_updates": ground_calls,
        "sync_embeddings_indexed": sync_indexed,
        "async_embeddings_indexed": async_indexed,
        "embeddings_indexed_total": sync_indexed + async_indexed,
        "async_embed_stats": embed_stats,
    }


def _bench_cpu_edge_mode(
    label: str,
    ov_xml: Path,
    frames: list[np.ndarray],
    *,
    text_enc: Siglip2Encoder,
    pt_slow_dets: list[list[Any]],
    tmp_dir: Path,
) -> dict[str, Any]:
    ov_runner = OpenVinoMultiTensorRunner(
        ov_xml,
        performance_hint="LATENCY",
        num_threads=4,
        enable_hyper_threading=False,
        verify_sha256=True,
        strict_meta=True,
    )
    grounder = EdgeOpenVocabAdapter(
        device="cpu",
        estimated_vram_mb=0,
        vision_runner=ov_runner,
        use_fast_preprocess=True,
    )
    vis = Siglip2EdgeVisionEncoder(
        Path("data/models/siglip2_vision.onnx"),
        backend="openvino_cpu",
        require_cuda=False,
        batch_size=8,
        verify_sha256=True,
        strict_meta=True,
        text_encoder=text_enc,
        estimated_vram_mb=0,
    )
    gov = VramBudgetGovernor(probe=StaticGpuProbe())
    idx_unpaced = SemanticVideoIndex(tmp_dir / f"{label}_unpaced.sqlite3", max_entries=5000)
    idx_paced = SemanticVideoIndex(tmp_dir / f"{label}_paced.sqlite3", max_entries=5000)
    prompts = ["a black car", "a person"]
    sample = frames[:12]

    try:
        grounder.load()
        vis.load()
        _ = grounder.ground(sample[0], prompts, score_threshold=0.15)
        t0 = time.perf_counter()
        ov_dets = [grounder.ground(f, prompts, score_threshold=0.15) for f in sample]
        kf_ms = ((time.perf_counter() - t0) * 1000.0) / len(sample)

        top1_ious: list[float] = []
        for pd, od in zip(pt_slow_dets, ov_dets, strict=True):
            if pd and od:
                top1_ious.append(_box_iou(pd[0].xyxy, od[0].xyxy))
            elif not pd and not od:
                top1_ious.append(1.0)
            else:
                top1_ious.append(0.0)

        cfg = PipelineConfig.for_open_vocab_classic(
            cam_id=f"cpu-{label}",
            keyframe_interval=8,
            motion_gate=MotionGateConfig(enabled=False),
            reindex_cooldown_frames=20,
            max_crops_per_keyframe=4,
            cmc_max_width=320,
            async_grounding=True,
            async_embedding=True,
        )
        p_unpaced = HotPathPipeline(
            cfg,
            grounder=grounder,
            encoder=vis,
            index=idx_unpaced,
            governor=gov,
            tracker_backend="rust",
            publish_jpeg=False,
        )
        unpaced = _bench_pipeline_with_async_drain(
            p_unpaced, frames, prompts, cam_id=f"cpu-{label}", score_threshold=0.15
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
        paced = _bench_pipeline_with_async_drain(
            p_paced,
            frames[:150],
            prompts,
            cam_id=f"cpu-{label}",
            score_threshold=0.15,
            pace_fps=30.0,
        )
        return {
            "vision_model": str(ov_xml),
            "imgsz_hw": (ov_runner.metadata or {}).get("imgsz_hw"),
            "keyframe_ms": round(kf_ms, 2),
            "keyframe_fps": round(1000.0 / max(1e-6, kf_ms), 2),
            "mean_top1_iou_vs_pytorch_768": round(float(np.mean(top1_ious)), 4),
            "min_top1_iou_vs_pytorch_768": round(float(np.min(top1_ious)), 4),
            "gpu_vram_mb": 0,
            "unpaced": unpaced,
            "realtime_30fps_paced": paced,
        }
    finally:
        idx_unpaced.close()
        idx_paced.close()
        vis.unload()
        grounder.unload()
        ov_runner.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 9A Ceiling Benchmark")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/benchmarks/wave9a_ceiling.json"),
    )
    parser.add_argument("--cpu-frames", type=int, default=300)
    parser.add_argument("--gpu-frames", type=int, default=200)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()

    davis_car = _load_davis_frames("car-shadow", args.cpu_frames)
    tmp_obj = tempfile.TemporaryDirectory(prefix="ov_w9a_")
    tmp_dir = Path(tmp_obj.name)
    report: dict[str, Any] = {}

    try:
        # 1. Pure CPU Edge Ceiling (768 vs 512 OpenVINO IR + async_embedding + cmc_max_width=320)
        text_enc = Siglip2Encoder(device="cpu", batch_size=8, estimated_vram_mb=0)
        pt_slow = EdgeOpenVocabAdapter(device="cpu", estimated_vram_mb=0, use_fast_preprocess=False)
        try:
            text_enc.load()
            pt_slow.load()
            prompts = ["a black car", "a person"]
            _ = pt_slow.ground(davis_car[0], prompts, score_threshold=0.15)
            pt_slow_dets = [
                pt_slow.ground(f, prompts, score_threshold=0.15) for f in davis_car[:12]
            ]
        finally:
            pt_slow.unload()

        cpu_modes: dict[str, Any] = {}
        try:
            ov_768 = Path("data/models/owlvit_base_patch32_vision.xml")
            ov_512 = Path("data/models/owlvit_base_patch32_512_vision.xml")
            if ov_768.is_file():
                cpu_modes["openvino_768_async_embed"] = _bench_cpu_edge_mode(
                    "ov768",
                    ov_768,
                    davis_car,
                    text_enc=text_enc,
                    pt_slow_dets=pt_slow_dets,
                    tmp_dir=tmp_dir,
                )
            if ov_512.is_file():
                cpu_modes["openvino_512_async_embed"] = _bench_cpu_edge_mode(
                    "ov512",
                    ov_512,
                    davis_car,
                    text_enc=text_enc,
                    pt_slow_dets=pt_slow_dets,
                    tmp_dir=tmp_dir,
                )
        finally:
            text_enc.unload()
        report["cpu_edge_ceiling"] = cpu_modes

        # 2. RTX 5060 4K Hot-Path Benchmark (vn_traffic_dense_200f)
        if not args.cpu_only and VN_TRAFFIC_CLIP.is_file():
            probe = NvmlGpuProbe(device_index=0)
            baseline_nvml = probe.used_vram_mb()
            gpu_cfg_ref = PipelineConfig.for_open_vocab_classic(cam_id="gpu-w9a")
            gov = VramBudgetGovernor(gpu_cfg_ref.vram_budget, probe=probe)
            owl_runner = TrtMultiTensorRunner(
                Path("data/models/owlv2_vision_fp16.engine"),
                verify_sha256=True,
                strict_meta=True,
            )
            owl_text = Owlv2Adapter(device="cuda:0", vision_runner=owl_runner, governor=gov)
            sig_text = Siglip2Encoder(device="cuda:0", governor=gov)
            sig_edge = Siglip2EdgeVisionEncoder(
                Path("data/models/siglip2_vision_fp16.engine"),
                backend="trt_fp16",
                device="cuda:0",
                require_cuda=True,
                batch_size=8,
                verify_sha256=True,
                strict_meta=True,
                text_encoder=sig_text,
                governor=gov,
            )
            try:
                owl_text.load()
                sig_text.load()
                sig_edge.load()
                vn_frames = _load_mp4_frames(VN_TRAFFIC_CLIP, args.gpu_frames)
                traffic_prompts = ["car", "motorbike", "bus", "truck", "person"]

                runs: dict[str, Any] = {}
                for run_name, ovr in (
                    (
                        "wave7_baseline",
                        {
                            "enable_cmc": True,
                            "cmc_max_width": 0,
                            "async_grounding": True,
                            "async_embedding": False,
                        },
                    ),
                    (
                        "wave9a_cmc480_async_embed",
                        {
                            "enable_cmc": True,
                            "cmc_max_width": 480,
                            "async_grounding": True,
                            "async_embedding": True,
                        },
                    ),
                    (
                        "wave9a_static_cam_no_cmc",
                        {
                            "enable_cmc": False,
                            "cmc_max_width": 0,
                            "async_grounding": True,
                            "async_embedding": True,
                        },
                    ),
                ):
                    idx_g = SemanticVideoIndex(tmp_dir / f"{run_name}.sqlite3", max_entries=5000)
                    try:
                        cfg_g = PipelineConfig.for_open_vocab_classic(
                            cam_id=run_name,
                            keyframe_interval=5,
                            motion_gate=MotionGateConfig(enabled=False),
                            reindex_cooldown_frames=15,
                            max_crops_per_keyframe=6,
                            **ovr,
                        )
                        hp = HotPathPipeline(
                            cfg_g,
                            grounder=owl_text,
                            encoder=sig_edge,
                            index=idx_g,
                            governor=gov,
                            tracker_backend="rust",
                            publish_jpeg=False,
                        )
                        runs[run_name] = (
                            _bench_pipeline_with_async_drain(
                                hp,
                                vn_frames,
                                traffic_prompts,
                                cam_id=run_name,
                                score_threshold=0.20,
                            )
                            if ovr["async_embedding"]
                            else _bench_pipeline_frames(
                                hp,
                                vn_frames,
                                traffic_prompts,
                                cam_id=run_name,
                                score_threshold=0.20,
                            )
                        )
                    finally:
                        idx_g.close()
                peak_nvml = probe.used_vram_mb()
                report["rtx5060_4k_vn_traffic"] = {
                    "clip": str(VN_TRAFFIC_CLIP),
                    "frame_hw": [int(vn_frames[0].shape[0]), int(vn_frames[0].shape[1])],
                    "baseline_nvml_vram_mb": baseline_nvml,
                    "peak_nvml_vram_mb": peak_nvml,
                    "runs": runs,
                }
            finally:
                sig_edge.unload()
                sig_text.unload()
                owl_text.unload()
                owl_runner.close()
    finally:
        tmp_obj.cleanup()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Wave 9A ceiling benchmark -> {args.out}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
