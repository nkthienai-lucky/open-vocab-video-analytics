"""Wave 6 Multi-Stream Edge Pool (4x concurrent RTX 5060) & CPU ONNX benchmark."""

from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

import cv2
import numpy as np
from cv_edge_sdk.ingest.protocol import VideoFrame

from ov_analytics.adapters.owlv2 import Owlv2Adapter
from ov_analytics.adapters.siglip2 import Siglip2Encoder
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
    """Thread-safe in-memory looping frame source backed by real DAVIS 480p JPEG frames."""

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


def _bench_cpu_backend(crops: list[np.ndarray], backend: str) -> dict[str, Any]:
    onnx_path = Path("data/models/siglip2_vision.onnx")
    enc = Siglip2EdgeVisionEncoder(
        onnx_path,
        backend=backend,  # type: ignore[arg-type]
        require_cuda=False,
        batch_size=8,
        verify_sha256=True,
        strict_meta=True,
        estimated_vram_mb=0,
    )
    try:
        enc.load()
        _ = enc.encode_crops(crops[:8])  # warmup
        t0 = time.perf_counter()
        embs = enc.encode_crops(crops)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert embs.shape == (len(crops), 768)
        assert np.isfinite(embs).all()
        return {
            "backend": backend,
            "model_path": str(onnx_path),
            "crops_count": len(crops),
            "batch_size": 8,
            "elapsed_ms": round(elapsed_ms, 2),
            "ms_per_crop": round(elapsed_ms / max(1, len(crops)), 3),
            "throughput_fps": round(len(crops) / max(1e-9, elapsed_ms / 1000.0), 2),
        }
    finally:
        enc.unload()


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 6 Multi-Stream & CPU ONNX Benchmark")
    parser.add_argument("--frames-per-stream", type=int, default=200)
    parser.add_argument(
        "--owlv2-engine",
        type=Path,
        default=Path("data/models/owlv2_vision_fp16.engine"),
    )
    parser.add_argument(
        "--siglip2-engine",
        type=Path,
        default=Path("data/models/siglip2_vision_fp16.engine"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/benchmarks/wave6_p2_multistream.json"),
    )
    args = parser.parse_args()

    scenes = ["car-shadow", "cows", "bus", "horsejump-high"]
    scene_frames = {s: _load_scene_frames(s, max_unique=30) for s in scenes}
    cpu_crops = [
        cv2.resize(scene_frames[s][i % len(scene_frames[s])], (224, 224))
        for i in range(64)
        for s in (scenes[i % len(scenes)],)
    ]
    has_openvino = importlib.util.find_spec("openvino") is not None
    cpu_onnx = _bench_cpu_backend(cpu_crops, "onnx_cpu")
    cpu_openvino = _bench_cpu_backend(cpu_crops, "openvino_cpu") if has_openvino else None

    probe = NvmlGpuProbe(device_index=0)
    baseline_nvml_mb = probe.used_vram_mb()
    peak_nvml_mb = baseline_nvml_mb

    tmp_dir_obj = tempfile.TemporaryDirectory(prefix="ov_w6_")
    tmp_dir = Path(tmp_dir_obj.name)
    owl_runner: TrtMultiTensorRunner | None = None
    grounder: Owlv2Adapter | None = None
    vision_encoder: Siglip2EdgeVisionEncoder | None = None
    text_encoder: Siglip2Encoder | None = None
    index: SemanticVideoIndex | None = None
    pool: MultiStreamEdgePool | None = None

    try:
        cfg_ref = PipelineConfig.for_open_vocab_classic(cam_id="w6-ref", keyframe_interval=5)
        gov = VramBudgetGovernor(cfg_ref.vram_budget, probe=probe)
        index = SemanticVideoIndex(
            tmp_dir / "w6_pool.sqlite3",
            max_entries=10_000,
            retention_max_observations=2000,
            lexical_boost=0.10,
            wal_checkpoint_interval=250,
        )
        text_encoder = Siglip2Encoder(device="cpu", batch_size=8, estimated_vram_mb=0)
        text_encoder.load()
        index.set_calibration(text_encoder.logit_scale, text_encoder.logit_bias)

        owl_runner = TrtMultiTensorRunner(
            args.owlv2_engine,
            backend_name="trt_fp16",
            verify_sha256=True,
            strict_meta=True,
        )
        grounder = Owlv2Adapter(estimated_vram_mb=800, governor=gov, vision_runner=owl_runner)
        vision_encoder = Siglip2EdgeVisionEncoder(
            args.siglip2_engine,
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

        prompts = ("a car", "a cow", "a bus", "a horse", "a person")
        batcher = BatchedGrounderProxy(grounder, max_batch_size=4, max_batch_wait_ms=4.0)
        pool = MultiStreamEdgePool(index=index, batcher=batcher, governor=gov)

        for s in scenes:
            cam_cfg = PipelineConfig.for_open_vocab_classic(
                cam_id=s,
                keyframe_interval=5,
                motion_gate=MotionGateConfig(enabled=False),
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
            mgr = RtspStreamManager(
                _DavisClipSource(s, scene_frames[s], args.frames_per_stream),
                pipe,
                prompts=prompts,
                max_frames=args.frames_per_stream,
                async_capture=False,
            )
            pool.add_stream(s, mgr)

        t_wall0 = time.perf_counter()
        pool.start_all()
        deadline = time.monotonic() + 180.0
        target_total = len(scenes) * args.frames_per_stream
        while time.monotonic() < deadline:
            peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())
            st = pool.status()
            if st["total_frames_processed"] >= target_total and st["running_streams"] == 0:
                break
            time.sleep(0.05)
        elapsed_wall_sec = time.perf_counter() - t_wall0
        final_st = pool.status()
        assert final_st["total_frames_processed"] == target_total

        q_emb = text_encoder.encode_text(["a yellow bus"])[0]
        bus_matches = index.query(
            NaturalLanguageQuery(query_text="a yellow bus", cam_id="bus", top_k=5),
            q_emb,
        )
        cross_cam_ok = bool(bus_matches) and all(m.cam_id == "bus" for m in bus_matches)

        cv_vram_001 = sum(
            int((s_st.get("error_counts") or {}).get("CV_VRAM_001", 0))
            for s_st in final_st["streams"].values()
        )
        cv_vram_002 = sum(
            int((s_st.get("error_counts") or {}).get("CV_VRAM_002", 0))
            for s_st in final_st["streams"].values()
        ) + (1 if gov.state == "SHEDDING" else 0)
        assert peak_nvml_mb <= cfg_ref.vram_budget.hard_ceiling_mb

        report: dict[str, Any] = {
            "hardware": {
                "gpu_total_vram_mb": probe.total_vram_mb(),
                "hard_ceiling_mb": cfg_ref.vram_budget.hard_ceiling_mb,
                "baseline_nvml_vram_mb": baseline_nvml_mb,
                "peak_nvml_vram_mb": int(peak_nvml_mb),
                "cv_vram_001_events": cv_vram_001,
                "cv_vram_002_events": cv_vram_002,
            },
            "multi_stream_4cam": {
                "scenes": scenes,
                "frames_per_stream": args.frames_per_stream,
                "total_target_frames": target_total,
                "total_frames_processed": final_st["total_frames_processed"],
                "total_capture_dropped_frames": final_st["total_capture_dropped_frames"],
                "elapsed_wall_sec": round(elapsed_wall_sec, 3),
                "aggregate_system_wall_fps": round(
                    final_st["total_frames_processed"] / max(1e-6, elapsed_wall_sec), 2
                ),
                "aggregate_compute_fps": final_st["aggregate_compute_fps"],
                "batcher": final_st["batcher"],
                "cross_camera_query_ok": cross_cam_ok,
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
            },
            "cpu_edge_onnx": cpu_onnx,
            "cpu_edge_openvino": cpu_openvino,
            "openvino_installed": has_openvino,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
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


if __name__ == "__main__":
    main()
