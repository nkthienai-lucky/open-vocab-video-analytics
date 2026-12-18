"""Real RTX 5060 Wave 1-3 Full Stack 900-Frame MediaMTX RTSP + Observability Soak."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from cv_edge_sdk.ingest.opencv_source import OpenCvVideoSource
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from fastapi.testclient import TestClient

from eval.bench_m6_mediamtx_e2e_soak import (
    CONTAINER_NAME,
    MEDIA_MTX_IMAGE,
    _build_davis_mp4,
    _cleanup_processes,
    _wait_rtsp_ready,
    _wait_tcp,
    _wait_until,
)
from ov_analytics.adapters import (
    Owlv2Adapter,
    Sam2VideoTrackerAdapter,
    Siglip2Encoder,
    SmolVLM2Adapter,
)
from ov_analytics.api import RtspStreamManager, ServiceState, create_app
from ov_analytics.index import SemanticVideoIndex
from ov_analytics.pipeline import AsyncVlmWorker, HotPathPipeline
from ov_analytics.runtime import (
    NvmlGpuProbe,
    Siglip2EdgeVisionEncoder,
    TrtMultiTensorRunner,
    VramBudgetGovernor,
)
from ov_analytics.schemas import BoxPromptSpec, PipelineConfig, TrackMaskRecord


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Wave 3 900-frame MediaMTX E2E Soak.")
    parser.add_argument("--davis-root", type=Path, default=Path("data/raw/davis2017/DAVIS"))
    parser.add_argument(
        "--siglip2-engine",
        type=Path,
        default=Path("data/models/siglip2_vision_fp16.engine"),
    )
    parser.add_argument(
        "--owlv2-engine",
        type=Path,
        default=Path("data/models/owlv2_vision_fp16.engine"),
    )
    parser.add_argument("--rtsp-port", type=int, default=18555)
    parser.add_argument("--frames", type=int, default=900)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/benchmarks/wave3_mediamtx_soak.json"),
    )
    args = parser.parse_args()

    if not args.siglip2_engine.is_file():
        raise FileNotFoundError(f"Missing SigLIP 2 TRT engine: {args.siglip2_engine}")
    if not args.owlv2_engine.is_file():
        raise FileNotFoundError(f"Missing OWLv2 TRT engine: {args.owlv2_engine}")

    mediamtx_cfg = Path("ops/mediamtx.yml").resolve()
    rtsp_url = f"rtsp://127.0.0.1:{args.rtsp_port}/ov_wave3_cam0"

    ffmpeg_proc: subprocess.Popen[bytes] | None = None
    tmp_dir_obj = tempfile.TemporaryDirectory(prefix="ov_w3_soak_")
    tmp_dir = Path(tmp_dir_obj.name)

    def _sig_handler(_signum: int, _frame: Any) -> None:
        _cleanup_processes(ffmpeg_proc)
        raise SystemExit(1)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    probe = NvmlGpuProbe(device_index=0)
    baseline_nvml_mb = probe.used_vram_mb()
    peak_nvml_mb = baseline_nvml_mb
    early_nvml_samples: list[int] = []
    late_nvml_samples: list[int] = []

    stream_mgr: RtspStreamManager | None = None
    vlm_worker: AsyncVlmWorker | None = None
    sam2: Sam2VideoTrackerAdapter | None = None
    grounder: Owlv2Adapter | None = None
    owl_runner: TrtMultiTensorRunner | None = None
    vision_encoder: Siglip2EdgeVisionEncoder | None = None
    text_encoder: Siglip2Encoder | None = None
    index: SemanticVideoIndex | None = None

    try:
        _cleanup_processes(None)
        clip_mp4 = _build_davis_mp4(
            args.davis_root,
            tmp_dir / f"davis_{args.frames}f.mp4",
            num_frames=args.frames,
        )

        subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                CONTAINER_NAME,
                "-p",
                f"127.0.0.1:{args.rtsp_port}:8554",
                "-v",
                f"{os.fspath(mediamtx_cfg)}:/mediamtx.yml:ro",
                MEDIA_MTX_IMAGE,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        _wait_tcp("127.0.0.1", args.rtsp_port, timeout_sec=15.0)

        ffmpeg_bin = shutil.which("ffmpeg")
        assert ffmpeg_bin is not None
        ffmpeg_log = tmp_dir / "ffmpeg_w3_pub.log"
        with ffmpeg_log.open("wb") as log_f:
            ffmpeg_proc = subprocess.Popen(
                [
                    ffmpeg_bin,
                    "-re",
                    "-stream_loop",
                    "-1",
                    "-i",
                    str(clip_mp4),
                    "-c",
                    "copy",
                    "-f",
                    "rtsp",
                    "-rtsp_transport",
                    "tcp",
                    rtsp_url,
                ],
                stdout=subprocess.DEVNULL,
                stderr=log_f,
            )
        _wait_rtsp_ready(
            rtsp_url,
            ffmpeg_proc=ffmpeg_proc,
            ffmpeg_log=ffmpeg_log,
            timeout_sec=20.0,
        )

        retention_cap = 500
        cfg = PipelineConfig.for_open_vocab_classic(cam_id="ov_w3_cam0", keyframe_interval=5)
        gov = VramBudgetGovernor(cfg.vram_budget, probe=probe)
        index = SemanticVideoIndex(
            tmp_dir / "w3_soak.sqlite3",
            max_entries=10_000,
            retention_max_observations=retention_cap,
        )
        hub = LiveFrameHub()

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
        t_cold0 = time.perf_counter()
        grounder.load()
        vision_encoder.load()
        tier1_cold_load_ms = (time.perf_counter() - t_cold0) * 1000.0

        pipeline = HotPathPipeline(
            cfg,
            grounder=grounder,
            encoder=vision_encoder,
            index=index,
            governor=gov,
            live_hub=hub,
            tracker_backend="auto",
            publish_jpeg=True,
        )
        source = OpenCvVideoSource(
            rtsp_url,
            cam_id=cfg.cam_id,
            max_reconnects=3,
            base_backoff_sec=0.2,
        )
        stream_mgr = RtspStreamManager(
            source,
            pipeline,
            source_uri=rtsp_url,
            prompts=["cow", "camel", "bear", "car", "animal"],
            score_threshold=0.20,
            max_frames=args.frames,
            max_buffered_frames=32,
            auto_reconnect=True,
        )

        sam2 = Sam2VideoTrackerAdapter(estimated_vram_mb=1800, governor=gov)
        vlm = SmolVLM2Adapter(
            estimated_vram_mb=3500,
            response_format="vqa_yesno",
            max_frames=4,
            max_image_size=384,
            max_new_tokens=16,
            governor=gov,
        )
        vlm_worker = AsyncVlmWorker(
            vlm,
            index=index,
            max_queue_size=8,
            overflow_policy="drop_oldest",
        )
        vlm_worker.start()

        state = ServiceState(
            cam_id=cfg.cam_id,
            index=index,
            text_encoder=text_encoder,
            live_hub=hub,
            stream_manager=stream_mgr,
            vlm_worker=vlm_worker,
            governor=gov,
            probe=probe,
            manage_lifecycle=False,
        )
        app = create_app(state)

        with TestClient(app) as client:
            stream_mgr.start()
            deadline = time.monotonic() + max(180.0, float(args.frames) * 0.25)
            checked_mid = False
            readyz_ok = False
            metrics_ok = False
            dedup_query_ms = 0.0
            dedup_matches_count = 0
            dedup_unique_tracks = 0

            while time.monotonic() < deadline:
                cur_nvml = probe.used_vram_mb()
                peak_nvml_mb = max(peak_nvml_mb, cur_nvml)
                processed = int(stream_mgr.status()["frames_processed"])

                if 100 <= processed <= 300:
                    early_nvml_samples.append(cur_nvml)
                elif processed >= int(args.frames * 0.7):
                    late_nvml_samples.append(cur_nvml)

                if processed >= 200 and not checked_mid:
                    checked_mid = True
                    rz = client.get("/readyz")
                    readyz_ok = rz.status_code == 200 and rz.json()["status"] == "ready"
                    mx = client.get("/metrics")
                    metrics_ok = (
                        mx.status_code == 200
                        and "ov_stream_pipeline_compute_fps" in mx.text
                        and "ov_vram_used_mb" in mx.text
                    )
                    tq0 = time.perf_counter()
                    qr = client.post(
                        "/api/v1/query",
                        json={
                            "query_text": "cow or animal walking outdoors",
                            "cam_id": cfg.cam_id,
                            "top_k": 5,
                            "deduplicate_tracks": True,
                        },
                    )
                    dedup_query_ms = (time.perf_counter() - tq0) * 1000.0
                    assert qr.status_code == 200
                    hits = qr.json()["matches"]
                    dedup_matches_count = len(hits)
                    dedup_unique_tracks = len({(m["cam_id"], m["track_id"]) for m in hits})
                    assert dedup_matches_count == dedup_unique_tracks

                if not stream_mgr.is_running or processed >= args.frames:
                    break
                time.sleep(0.15)

            stream_mgr.stop()
            peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())

            # Retention check: DB rows must remain capped at retention_cap.
            obs_after_soak = index.observation_count()
            assert obs_after_soak <= retention_cap

            # Tier 2 SAM 2.1 + occlusion skip verification on buffered RTSP clip.
            clip_frames = stream_mgr.latest_clip_frames(max_frames=4)
            assert len(clip_frames) == 4
            _ = sam2.start_session(
                "w3-mask-sess",
                clip_frames[0],
                {1: BoxPromptSpec(xyxy=(160.0, 140.0, 520.0, 420.0), label="object")},
                frame_idx=0,
                ts_ms=0,
            )
            last_rec = sam2.propagate_frame("w3-mask-sess", clip_frames[1], frame_idx=1, ts_ms=33)[
                1
            ]
            mem_before_occ = sam2.session_memory_len("w3-mask-sess")
            _ = sam2.propagate_frame(
                "w3-mask-sess",
                np.zeros_like(clip_frames[0]),
                frame_idx=2,
                ts_ms=66,
            )
            mem_after_occ = sam2.session_memory_len("w3-mask-sess")
            assert mem_after_occ == mem_before_occ
            mask_uid = index.record_mask_event(
                event_id="w3-mask-001",
                cam_id=cfg.cam_id,
                record=TrackMaskRecord(
                    track_id=1,
                    frame_idx=1,
                    ts_ms=33,
                    class_label="object",
                    mask_rle=last_rec.mask_rle,
                ),
            )
            peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())

            # Tier 3 SmolVLM2 verification + mask shed.
            v_resp = client.post(
                "/api/v1/events/verify",
                json={
                    "event_id": "w3-rtsp-vlm-001",
                    "question": "Is a moving foreground object or animal present?",
                    "max_frames": 4,
                },
            )
            assert v_resp.status_code == 202
            _wait_until(
                lambda: index.get_vlm_verification("w3-rtsp-vlm-001") is not None,
                timeout_sec=180.0,
                label="VLM w3-rtsp-vlm-001",
            )
            peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())
            mask_shed = (not sam2.is_loaded) and (gov.resident_mb_for("mask") == 0)

            prune_stats = index.prune_older_than(10_000_000_000_000, checkpoint_wal=True)
            final_status = stream_mgr.status()
            err_counts = dict(final_status.get("error_counts") or {})
            cv_vram_001 = int(err_counts.get("CV_VRAM_001", 0))
            cv_vram_002 = int(err_counts.get("CV_VRAM_002", 0)) + (
                1 if gov.state == "SHEDDING" else 0
            )

        assert final_status["frames_processed"] >= args.frames
        assert readyz_ok and metrics_ok and mask_shed
        assert peak_nvml_mb <= cfg.vram_budget.hard_ceiling_mb

        early_mean = float(np.mean(early_nvml_samples)) if early_nvml_samples else 0.0
        late_mean = float(np.mean(late_nvml_samples)) if late_nvml_samples else 0.0
        report: dict[str, Any] = {
            "hardware": {
                "gpu_total_vram_mb": probe.total_vram_mb(),
                "hard_ceiling_mb": cfg.vram_budget.hard_ceiling_mb,
                "baseline_nvml_vram_mb": baseline_nvml_mb,
                "early_nvml_mean_mb": round(early_mean, 1),
                "late_nvml_mean_mb": round(late_mean, 1),
                "nvml_drift_mb": round(late_mean - early_mean, 1),
                "peak_nvml_vram_mb": int(peak_nvml_mb),
            },
            "mediamtx_rtsp": {
                "image": MEDIA_MTX_IMAGE,
                "transport": "tcp",
                "resolution": "854x480",
                "target_frames": args.frames,
                "frames_processed": final_status["frames_processed"],
                "keyframe_ground_calls": final_status["keyframe_ground_calls"],
                "motion_skips": final_status["motion_skips"],
                "embeddings_indexed": final_status["embeddings_indexed"],
                "tracker_backend": pipeline.tracker_backend_name,
                "tier1_cold_load_ms": round(tier1_cold_load_ms, 2),
                "stream_wall_fps": final_status["stream_wall_fps"],
                "pipeline_compute_fps": final_status["pipeline_compute_fps"],
                "mean_compute_ms": final_status["mean_compute_ms"],
                "p95_compute_ms": final_status.get("p95_compute_ms", 0.0),
                "p99_compute_ms": final_status.get("p99_compute_ms", 0.0),
                "capture_dropped_frames": final_status.get("capture_dropped_frames", 0),
                "reconnect_count": final_status["reconnect_count"],
                "last_error": final_status["last_error"],
            },
            "wave1_to_3_checks": {
                "readyz_200": readyz_ok,
                "prometheus_metrics_200": metrics_ok,
                "dedup_query_ms": round(dedup_query_ms, 3),
                "dedup_matches_count": dedup_matches_count,
                "dedup_unique_tracks": dedup_unique_tracks,
                "retention_cap": retention_cap,
                "observations_after_soak": obs_after_soak,
                "sam2_occlusion_mem_before": mem_before_occ,
                "sam2_occlusion_mem_after": mem_after_occ,
                "mask_event_uid": mask_uid,
                "mask_was_shed_by_vlm": mask_shed,
                "prune_older_than_wal": prune_stats,
                "cv_vram_001_events": cv_vram_001,
                "cv_vram_002_events": cv_vram_002,
                "vlm_mean_latency_ms": vlm_worker.stats()["mean_latency_ms"],
                "vlm_mean_infer_latency_ms": vlm_worker.stats()["mean_infer_latency_ms"],
                "vlm_last_load_ms": vlm_worker.stats()["last_load_ms"],
            },
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        if stream_mgr is not None:
            stream_mgr.stop()
        if vlm_worker is not None:
            vlm_worker.stop()
        if sam2 is not None:
            sam2.unload()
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
        _cleanup_processes(ffmpeg_proc)
        tmp_dir_obj.cleanup()


if __name__ == "__main__":
    main()
