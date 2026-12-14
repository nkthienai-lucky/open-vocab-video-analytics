"""Wave 9B Multi-Stream Dynamic B=1..4 TRT FP16, SQLite NOT EXISTS & SmolVLM2 NF4 NVMe Benchmark."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

import cv2
import numpy as np
from cv_edge_sdk.ingest.protocol import VideoFrame

from ov_analytics.adapters.owlv2 import (
    Owlv2Adapter,
    build_owlv2_trt_engine,
    export_owlv2_vision_onnx,
)
from ov_analytics.adapters.siglip2 import Siglip2Encoder
from ov_analytics.adapters.smolvlm2 import SmolVLM2Adapter
from ov_analytics.api import RtspStreamManager
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline import BatchedGrounderProxy, HotPathPipeline, MultiStreamEdgePool
from ov_analytics.runtime import (
    NvmlGpuProbe,
    Siglip2EdgeVisionEncoder,
    TrtMultiTensorRunner,
    VramBudgetGovernor,
)
from ov_analytics.schemas import MotionGateConfig, NaturalLanguageQuery, PipelineConfig


class _DavisClipSource:
    """In-memory looping frame source backed by real DAVIS 480p JPEG frames."""

    def __init__(self, cam_id: str, frames_bgr: list[np.ndarray], total_frames: int) -> None:
        if not frames_bgr:
            raise ValueError(f"Empty frame list for {cam_id}")
        self.cam_id = cam_id
        self._frames = frames_bgr
        self._total_frames = int(total_frames)
        self._idx = 0
        h, w = frames_bgr[0].shape[:2]
        self.width = int(w)
        self.height = int(h)
        self.fps = 30.0
        self.active_kind = "davis_mem"

    def open(self) -> None:
        self._idx = 0

    def read(self) -> VideoFrame | None:
        if self._idx >= self._total_frames:
            return None
        i = self._idx
        self._idx += 1
        img = self._frames[i % len(self._frames)]
        return VideoFrame(frame_idx=i, ts_ms=i * 33, frame_bgr=img, cam_id=self.cam_id)

    def __iter__(self) -> Iterator[VideoFrame]:
        return iter(())

    def close(self) -> None:
        return None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def _load_scene_frames(scene: str, max_unique: int = 30) -> list[np.ndarray]:
    scene_dir = Path("data/raw/davis2017/DAVIS/JPEGImages/480p") / scene
    paths = sorted(scene_dir.glob("*.jpg"))[:max_unique]
    frames = [cv2.imread(str(p)) for p in paths]
    valid = [f for f in frames if f is not None]
    if not valid:
        raise FileNotFoundError(f"No DAVIS frames found in {scene_dir}")
    return valid


def _iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _ensure_dynamic_owlv2_trt(
    onnx_path: Path,
    engine_path: Path,
    *,
    max_batch_size: int = 4,
    imgsz_hw: tuple[int, int] = (960, 960),
    workspace_mb: int = 2048,
) -> float:
    """Export B=1..4 OWLv2 ONNX & compile dynamic FP16 TensorRT engine if not already cached."""
    if not onnx_path.is_file() or not onnx_path.with_suffix(".onnx.meta.json").is_file():
        export_owlv2_vision_onnx(
            onnx_path,
            device="cpu",
            imgsz_hw=imgsz_hw,
            max_batch_size=max_batch_size,
        )

    if engine_path.is_file() and engine_path.with_suffix(".engine.meta.json").is_file():
        return 0.0

    t0 = time.perf_counter()
    build_owlv2_trt_engine(
        onnx_path,
        engine_path,
        max_batch_size=max_batch_size,
        imgsz_hw=imgsz_hw,
        workspace_mb=workspace_mb,
        fp16=True,
    )
    return round((time.perf_counter() - t0) * 1000.0, 2)


def _bench_pool_run(
    *,
    name: str,
    owlv2_engine: Path,
    siglip2_engine: Path,
    scene_frames: dict[str, list[np.ndarray]],
    frames_per_stream: int,
    max_batch_wait_ms: float,
    async_grounding: bool,
    async_embedding: bool,
    cmc_max_width: int,
    probe: NvmlGpuProbe,
) -> dict[str, Any]:
    scenes = list(scene_frames.keys())
    prompts = ("a car", "a cow", "a bus", "a horse", "a person")
    tmp_dir_obj = tempfile.TemporaryDirectory(prefix=f"ov_w9b_{name}_")
    tmp_dir = Path(tmp_dir_obj.name)
    peak_nvml_mb = probe.used_vram_mb()

    owl_runner: TrtMultiTensorRunner | None = None
    grounder: Owlv2Adapter | None = None
    vision_encoder: Siglip2EdgeVisionEncoder | None = None
    text_encoder: Siglip2Encoder | None = None
    index: SemanticVideoIndex | None = None
    pool: MultiStreamEdgePool | None = None
    pipes: list[HotPathPipeline] = []

    try:
        cfg_ref = PipelineConfig.for_open_vocab(
            cam_id=f"w9b-{name}",
            keyframe_interval=5,
            async_grounding=async_grounding,
            async_embedding=async_embedding,
            cmc_max_width=cmc_max_width,
            max_async_lag_frames=24,
        )
        gov = VramBudgetGovernor(cfg_ref.vram_budget, probe=probe)
        index = SemanticVideoIndex(
            tmp_dir / f"{name}.sqlite3",
            max_entries=10_000,
            retention_max_observations=2000,
            lexical_boost=0.10,
            wal_checkpoint_interval=250,
        )
        text_encoder = Siglip2Encoder(device="cpu", batch_size=8, estimated_vram_mb=0)
        text_encoder.load()
        index.set_calibration(text_encoder.logit_scale, text_encoder.logit_bias)

        owl_runner = TrtMultiTensorRunner(
            owlv2_engine,
            backend_name="trt_fp16",
            verify_sha256=True,
            strict_meta=True,
        )
        grounder = Owlv2Adapter(estimated_vram_mb=800, governor=gov, vision_runner=owl_runner)
        vision_encoder = Siglip2EdgeVisionEncoder(
            siglip2_engine,
            backend="trt_fp16",
            require_cuda=True,
            batch_size=8,
            verify_sha256=True,
            strict_meta=True,
            estimated_vram_mb=1200,
            text_encoder=text_encoder,
            governor=gov,
        )
        grounder.load()
        vision_encoder.load()
        peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())

        batcher = BatchedGrounderProxy(
            grounder,
            max_batch_size=4,
            max_batch_wait_ms=max_batch_wait_ms,
        )
        pool = MultiStreamEdgePool(index=index, batcher=batcher, governor=gov)

        for s in scenes:
            cam_cfg = PipelineConfig.for_open_vocab(
                cam_id=s,
                keyframe_interval=5,
                motion_gate=MotionGateConfig(enabled=False),
                async_grounding=async_grounding,
                async_embedding=async_embedding,
                cmc_max_width=cmc_max_width,
                max_async_lag_frames=24,
            )
            pipe = HotPathPipeline(
                cam_cfg,
                grounder=batcher,
                encoder=vision_encoder,
                index=index,
                governor=gov,
                tracker_backend="rust",
                publish_jpeg=False,
            )
            pipes.append(pipe)
            mgr = RtspStreamManager(
                _DavisClipSource(s, scene_frames[s], frames_per_stream),
                pipe,
                prompts=prompts,
                max_frames=frames_per_stream,
                async_capture=False,
            )
            pool.add_stream(s, mgr)

        target_total = len(scenes) * frames_per_stream
        t_wall0 = time.perf_counter()
        pool.start_all()
        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline:
            peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())
            st = pool.status()
            if st["total_frames_processed"] >= target_total and st["running_streams"] == 0:
                break
            time.sleep(0.05)
        elapsed_wall_sec = time.perf_counter() - t_wall0
        pool.stop_all()

        embed_failed = 0
        embed_submitted = 0
        embed_completed = 0
        embed_dropped = 0
        async_indexed_total = 0
        for p in pipes:
            assert p.drain_async(timeout_sec=5.0) is True
            es = p.async_embed_stats()
            embed_failed += int(es.get("failed", 0))
            embed_submitted += int(es.get("submitted", 0))
            embed_completed += int(es.get("completed", 0))
            embed_dropped += int(es.get("dropped", 0))
            async_indexed_total += int(es.get("indexed_total", 0))
            p.close()

        final_st = pool.status()
        assert final_st["total_frames_processed"] == target_total
        assert embed_failed == 0

        q_emb = text_encoder.encode_text(["a yellow bus"])[0]
        bus_matches = index.query(
            NaturalLanguageQuery(query_text="a yellow bus", cam_id="bus", top_k=5),
            q_emb,
        )
        cross_cam_ok = bool(bus_matches) and all(m.cam_id == "bus" for m in bus_matches)
        assert peak_nvml_mb <= cfg_ref.vram_budget.hard_ceiling_mb

        return {
            "detected_grounder_max_batch_size": grounder._max_supported_batch_size(),
            "total_frames_processed": int(final_st["total_frames_processed"]),
            "elapsed_wall_sec": round(elapsed_wall_sec, 3),
            "aggregate_system_wall_fps": round(
                float(final_st["total_frames_processed"]) / max(1e-6, elapsed_wall_sec), 2
            ),
            "aggregate_compute_fps": final_st["aggregate_compute_fps"],
            "batcher": final_st["batcher"],
            "async_embed_totals": {
                "submitted": embed_submitted,
                "completed": embed_completed,
                "dropped": embed_dropped,
                "failed": embed_failed,
                "indexed_total": async_indexed_total,
            },
            "cross_camera_query_ok": cross_cam_ok,
            "peak_nvml_vram_mb": int(peak_nvml_mb),
            "per_stream": {
                cid: {
                    "frames_processed": sst["frames_processed"],
                    "pipeline_compute_fps": sst["pipeline_compute_fps"],
                    "mean_compute_ms": sst["mean_compute_ms"],
                    "p95_compute_ms": sst["p95_compute_ms"],
                    "keyframe_ground_calls": sst["keyframe_ground_calls"],
                    "embeddings_indexed": sst["embeddings_indexed"],
                }
                for cid, sst in final_st["streams"].items()
            },
        }
    finally:
        if pool is not None:
            pool.stop_all()
        if grounder is not None:
            grounder.unload()
        if owl_runner is not None:
            owl_runner.close()
        if vision_encoder is not None:
            vision_encoder.unload()
        if text_encoder is not None:
            text_encoder.unload()
        if index is not None:
            index.close()
        tmp_dir_obj.cleanup()
        gc.collect()


def _bench_isolated_owlv2_batching(
    *,
    b1_engine: Path,
    b4_engine: Path,
    sample_frames: list[np.ndarray],
) -> dict[str, Any]:
    """Compare static B=1 ground_batch loop vs dynamic B=4 single-pass ground_batch."""
    prompts = ["a car", "a cow", "a bus", "a horse", "a person"]
    r_b1 = TrtMultiTensorRunner(b1_engine, backend_name="trt_fp16", strict_meta=True)
    r_b4 = TrtMultiTensorRunner(b4_engine, backend_name="trt_fp16", strict_meta=True)
    a_b1 = Owlv2Adapter(vision_runner=r_b1)
    a_b4 = Owlv2Adapter(vision_runner=r_b4)
    try:
        a_b1.load()
        a_b4.load()
        b1_cap = a_b1._max_supported_batch_size()
        b4_cap = a_b4._max_supported_batch_size()
        assert b1_cap == 1, f"Expected B=1 engine max batch == 1, got {b1_cap}"
        assert b4_cap >= len(sample_frames), (
            f"Expected B=4 dynamic engine max batch >= {len(sample_frames)}, got {b4_cap}"
        )

        _ = a_b1.ground_batch(sample_frames, prompts)
        _ = a_b4.ground_batch(sample_frames, prompts)

        iters = 8
        t0 = time.perf_counter()
        out_b1: list[list[Any]] = []
        for _ in range(iters):
            out_b1 = a_b1.ground_batch(sample_frames, prompts)
        b1_batch_ms = ((time.perf_counter() - t0) * 1000.0) / iters

        t1 = time.perf_counter()
        out_b4: list[list[Any]] = []
        for _ in range(iters):
            out_b4 = a_b4.ground_batch(sample_frames, prompts)
        b4_batch_ms = ((time.perf_counter() - t1) * 1000.0) / iters

        ious: list[float] = []
        label_matches = 0
        count_deltas: list[int] = []
        for d1, d4 in zip(out_b1, out_b4, strict=True):
            count_deltas.append(abs(len(d1) - len(d4)))
            if not d1 and not d4:
                ious.append(1.0)
                label_matches += 1
            elif d1 and d4:
                ious.append(_iou_xyxy(d1[0].xyxy, d4[0].xyxy))
                if d1[0].label == d4[0].label:
                    label_matches += 1
            else:
                ious.append(0.0)

        mean_iou = float(sum(ious) / len(ious))
        min_iou = float(min(ious))
        return {
            "batch_size": len(sample_frames),
            "b1_detected_max_batch": b1_cap,
            "b4_detected_max_batch": b4_cap,
            "static_b1_loop_ms": round(b1_batch_ms, 2),
            "static_b1_per_image_ms": round(b1_batch_ms / len(sample_frames), 2),
            "dynamic_b4_batched_ms": round(b4_batch_ms, 2),
            "dynamic_b4_per_image_ms": round(b4_batch_ms / len(sample_frames), 2),
            "speedup": round(b1_batch_ms / max(1e-6, b4_batch_ms), 2),
            "mean_top1_iou_vs_b1_all": round(mean_iou, 4),
            "min_top1_iou_vs_b1_all": round(min_iou, 4),
            "top1_label_matches": label_matches,
            "frames_evaluated": len(sample_frames),
            "max_det_count_delta": max(count_deltas),
        }
    finally:
        a_b1.unload()
        a_b4.unload()
        r_b1.close()
        r_b4.close()
        gc.collect()


def _run_vlm_cold_subprocess(model_id: str, frames_npy: Path, event_id: str) -> dict[str, Any]:
    """Measure isolated fresh-process cold load, first infer, and warm infer latencies."""
    script = """
import json, sys, numpy as np
from ov_analytics.adapters.smolvlm2 import SmolVLM2Adapter
from ov_analytics.runtime import NvmlGpuProbe

model_id, frames_path, event_id = sys.argv[1:4]
frames = list(np.load(frames_path, allow_pickle=False))
question = "Is a horse jumping over an obstacle in the scene? Answer Yes or No."
probe = NvmlGpuProbe(device_index=0)
adapter = SmolVLM2Adapter(model_id=model_id, device="cuda:0", quantization="nf4_4bit")
try:
    adapter.load()
    load_ms = adapter.last_load_ms
    vram_mb = probe.used_vram_mb()
    res1 = adapter.verify_event(event_id + "-w1", frames, question)
    first_infer_ms = adapter.last_infer_ms
    res2 = adapter.verify_event(event_id + "-w2", frames, question)
    warm_infer_ms = adapter.last_infer_ms
    print(json.dumps({
        "model_id": model_id,
        "active_quantization": adapter.active_quantization,
        "cold_load_ms": round(load_ms, 2),
        "first_infer_ms": round(first_infer_ms, 2),
        "warm_infer_ms": round(warm_infer_ms, 2),
        "vram_after_load_mb": int(vram_mb),
        "verified": bool(res2.verified),
        "confidence": round(float(res2.confidence), 4),
    }))
finally:
    adapter.unload()
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, model_id, str(frames_npy), event_id],
        check=True,
        capture_output=True,
        text=True,
    )
    last_line = proc.stdout.strip().splitlines()[-1]
    return dict(json.loads(last_line))


def _bench_smolvlm2_nvme_cold_load(
    *,
    save_dir: Path,
    horse_frames: list[np.ndarray],
) -> dict[str, Any]:
    """Compare fresh-process cold-load latency of HF NF4 vs NVMe pre-quantized NF4."""
    if not (save_dir / "config.json").is_file():
        saver = SmolVLM2Adapter(device="cuda:0", quantization="nf4_4bit")
        saver.save_prequantized(save_dir)
        saver.unload()
        del saver
        gc.collect()

    with tempfile.TemporaryDirectory(prefix="ov_w9b_vlm_frames_") as tmp:
        frames_path = Path(tmp) / "horse4.npy"
        np.save(frames_path, np.stack(horse_frames[:4], axis=0))
        hf_onthefly = _run_vlm_cold_subprocess(
            "HuggingFaceTB/SmolVLM2-2.2B-Instruct", frames_path, "w9b-hf"
        )
        nvme_prequant = _run_vlm_cold_subprocess(str(save_dir), frames_path, "w9b-nvme")

    return {
        "isolated_fresh_subprocesses": True,
        "hf_onthefly_nf4": hf_onthefly,
        "nvme_prequantized_nf4": nvme_prequant,
        "cold_load_speedup": round(
            hf_onthefly["cold_load_ms"] / max(1e-6, nvme_prequant["cold_load_ms"]),
            2,
        ),
        "vqa_parity_ok": hf_onthefly["verified"] == nvme_prequant["verified"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 9B Multi-Stream Dynamic TRT & VLM Benchmark")
    parser.add_argument("--frames-per-stream", type=int, default=200)
    parser.add_argument(
        "--b1-engine", type=Path, default=Path("data/models/owlv2_vision_fp16.engine")
    )
    parser.add_argument("--b4-onnx", type=Path, default=Path("data/models/owlv2_vision_b4.onnx"))
    parser.add_argument(
        "--b4-engine", type=Path, default=Path("data/models/owlv2_vision_b4_fp16.engine")
    )
    parser.add_argument(
        "--siglip2-engine", type=Path, default=Path("data/models/siglip2_vision_fp16.engine")
    )
    parser.add_argument("--vlm-nf4-dir", type=Path, default=Path("data/models/smolvlm2_nf4"))
    parser.add_argument(
        "--out", type=Path, default=Path("docs/benchmarks/wave9b_multistream_and_vlm.json")
    )
    args = parser.parse_args()

    scenes = ["car-shadow", "cows", "bus", "horsejump-high"]
    scene_frames = {s: _load_scene_frames(s, max_unique=30) for s in scenes}
    probe = NvmlGpuProbe(device_index=0)
    baseline_nvml_mb = probe.used_vram_mb()

    trt_build_ms = _ensure_dynamic_owlv2_trt(args.b4_onnx, args.b4_engine, max_batch_size=4)

    sample_frames = [scene_frames[s][0] for s in scenes]
    isolated_batch = _bench_isolated_owlv2_batching(
        b1_engine=args.b1_engine,
        b4_engine=args.b4_engine,
        sample_frames=sample_frames,
    )

    pool_w6_baseline = _bench_pool_run(
        name="w6_baseline",
        owlv2_engine=args.b1_engine,
        siglip2_engine=args.siglip2_engine,
        scene_frames=scene_frames,
        frames_per_stream=args.frames_per_stream,
        max_batch_wait_ms=4.0,
        async_grounding=False,
        async_embedding=False,
        cmc_max_width=0,
        probe=probe,
    )
    pool_w9b_b1_async = _bench_pool_run(
        name="w9b_b1_async",
        owlv2_engine=args.b1_engine,
        siglip2_engine=args.siglip2_engine,
        scene_frames=scene_frames,
        frames_per_stream=args.frames_per_stream,
        max_batch_wait_ms=8.0,
        async_grounding=True,
        async_embedding=True,
        cmc_max_width=480,
        probe=probe,
    )
    pool_w9b_b4_async = _bench_pool_run(
        name="w9b_b4_async",
        owlv2_engine=args.b4_engine,
        siglip2_engine=args.siglip2_engine,
        scene_frames=scene_frames,
        frames_per_stream=args.frames_per_stream,
        max_batch_wait_ms=8.0,
        async_grounding=True,
        async_embedding=True,
        cmc_max_width=480,
        probe=probe,
    )

    smolvlm2_bench = _bench_smolvlm2_nvme_cold_load(
        save_dir=args.vlm_nf4_dir,
        horse_frames=scene_frames["horsejump-high"],
    )

    report = {
        "hardware": {
            "gpu_total_vram_mb": probe.total_vram_mb(),
            "baseline_nvml_vram_mb": int(baseline_nvml_mb),
            "dynamic_b4_trt_build_ms": trt_build_ms,
        },
        "isolated_owlv2_batching": isolated_batch,
        "multistream_4cam_800f": {
            "wave6_baseline": pool_w6_baseline,
            "wave9b_b1_async": pool_w9b_b1_async,
            "wave9b_dynamic_b4_async": pool_w9b_b4_async,
            "wall_fps_speedup_vs_w6": round(
                pool_w9b_b4_async["aggregate_system_wall_fps"]
                / max(1e-6, pool_w6_baseline["aggregate_system_wall_fps"]),
                2,
            ),
            "compute_fps_speedup_vs_w6": round(
                pool_w9b_b4_async["aggregate_compute_fps"]
                / max(1e-6, pool_w6_baseline["aggregate_compute_fps"]),
                2,
            ),
            "b4_vs_b1_async_wall_ratio": round(
                pool_w9b_b4_async["aggregate_system_wall_fps"]
                / max(1e-6, pool_w9b_b1_async["aggregate_system_wall_fps"]),
                2,
            ),
        },
        "smolvlm2_nf4_nvme": smolvlm2_bench,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
