"""Real RTX 5060 sm_120 Full 3-Tier Cascade + MediaMTX RTSP + FastAPI E2E Soak."""

from __future__ import annotations

import ov_analytics  # noqa: F401  # isort: skip

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from cv_edge_sdk.ingest.opencv_source import OpenCvVideoSource
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from fastapi.testclient import TestClient

from ov_analytics.adapters import (
    Owlv2Adapter,
    Sam2VideoTrackerAdapter,
    Siglip2Encoder,
    SmolVLM2Adapter,
)
from ov_analytics.api import RtspStreamManager, ServiceState, create_app
from ov_analytics.index import SemanticVideoIndex
from ov_analytics.pipeline import AsyncVlmWorker, HotPathPipeline
from ov_analytics.runtime import NvmlGpuProbe, Siglip2EdgeVisionEncoder, VramBudgetGovernor
from ov_analytics.schemas import BoxPromptSpec, PipelineConfig, TrackMaskRecord

CONTAINER_NAME = "ov-mediamtx-m6-soak"
MEDIA_MTX_IMAGE = "bluenviron/mediamtx:1.12.2"


def _davis_resize_pad(frame: np.ndarray, target_w: int = 854, target_h: int = 480) -> np.ndarray:
    """Resize/crop-fill DAVIS frame to uniform (target_h, target_w) for single H.264 stream."""
    h, w = frame.shape[:2]
    if h == target_h and w == target_w:
        return frame
    return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)


def _build_davis_mp4(davis_root: Path, out_mp4: Path, *, num_frames: int = 300) -> Path:
    img_root = davis_root / "JPEGImages" / "480p"
    # Prioritize sequences containing clear animals/vehicles for open-vocab OWLv2 + SigLIP2 hits.
    preferred = ["cows", "bear", "camel", "car-shadow", "dog", "horsejump-high"]
    seq_dirs = [img_root / name for name in preferred if (img_root / name).is_dir()]
    if not seq_dirs:
        seq_dirs = sorted(p for p in img_root.iterdir() if p.is_dir())
    if not seq_dirs:
        raise FileNotFoundError(f"No DAVIS sequences found under {img_root}")

    picked: list[Path] = []
    for sdir in seq_dirs:
        picked.extend(sorted(sdir.glob("*.jpg")))
        if len(picked) >= num_frames:
            break
    while len(picked) < num_frames:
        picked.extend(picked[: num_frames - len(picked)])
    picked = picked[:num_frames]

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary is required for MediaMTX E2E soak")

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "854x480",
        "-r",
        "30",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "15",
        str(out_mp4),
    ]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    assert proc.stdin is not None
    for img_path in picked:
        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Failed to read {img_path}")
        proc.stdin.write(_davis_resize_pad(img, 854, 480).tobytes())
    proc.stdin.close()
    stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
    rc = proc.wait(timeout=60)
    if rc != 0:
        raise RuntimeError(
            f"ffmpeg MP4 encode failed ({rc}): {stderr_bytes.decode(errors='replace')}"
        )
    return out_mp4


def _wait_tcp(host: str, port: int, *, timeout_sec: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_sec
    req = f"OPTIONS rtsp://{host}:{port}/ RTSP/1.0\r\nCSeq: 1\r\n\r\n".encode("ascii")
    while time.monotonic() < deadline:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(0.5)
                if sock.connect_ex((host, port)) == 0:
                    sock.sendall(req)
                    resp = sock.recv(256)
                    if b"RTSP/1.0" in resp:
                        return
        except OSError:
            pass
        time.sleep(0.15)
    raise TimeoutError(f"Timed out waiting for RTSP readiness on {host}:{port}")


def _dump_rtsp_diagnostics(ffmpeg_log: Path | None) -> str:
    parts: list[str] = []
    if ffmpeg_log is not None and ffmpeg_log.is_file():
        parts.append(f"--- ffmpeg_pub.log ---\n{ffmpeg_log.read_text(errors='replace')}")
    mtx = subprocess.run(
        ["docker", "logs", CONTAINER_NAME],
        capture_output=True,
        text=True,
        check=False,
    )
    parts.append(f"--- docker logs {CONTAINER_NAME} ---\n{mtx.stdout}\n{mtx.stderr}")
    return "\n".join(parts)


def _wait_rtsp_ready(
    rtsp_url: str,
    *,
    ffmpeg_proc: subprocess.Popen[bytes] | None = None,
    ffmpeg_log: Path | None = None,
    timeout_sec: float = 20.0,
) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if ffmpeg_proc is not None and ffmpeg_proc.poll() is not None:
            raise RuntimeError(
                f"ffmpeg publisher exited early ({ffmpeg_proc.returncode}):\n"
                f"{_dump_rtsp_diagnostics(ffmpeg_log)}"
            )
        cap = cv2.VideoCapture(rtsp_url)
        try:
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    return
        finally:
            cap.release()
        time.sleep(0.25)
    raise TimeoutError(
        f"RTSP stream not readable at {rtsp_url}\n{_dump_rtsp_diagnostics(ffmpeg_log)}"
    )


def _wait_until(pred: Any, *, timeout_sec: float, label: str) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.1)
    raise TimeoutError(f"Timed out waiting for condition: {label}")


def _cleanup_processes(ffmpeg_proc: subprocess.Popen[bytes] | None) -> None:
    if ffmpeg_proc is not None and ffmpeg_proc.poll() is None:
        ffmpeg_proc.terminate()
        try:
            ffmpeg_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            ffmpeg_proc.kill()
            ffmpeg_proc.wait(timeout=5)
    subprocess.run(
        ["docker", "rm", "-f", CONTAINER_NAME],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M6 MediaMTX RTSP + FastAPI Full 3-Tier Soak.")
    parser.add_argument("--davis-root", type=Path, default=Path("data/raw/davis2017/DAVIS"))
    parser.add_argument(
        "--engine-path",
        type=Path,
        default=Path("data/models/siglip2_vision_fp16.engine"),
    )
    parser.add_argument("--rtsp-port", type=int, default=18554)
    parser.add_argument("--frames", type=int, default=300)
    args = parser.parse_args()

    if not args.engine_path.is_file():
        raise FileNotFoundError(
            f"Missing M5 TensorRT engine {args.engine_path}; run M5 bench first"
        )

    mediamtx_cfg = Path("ops/mediamtx.yml").resolve()
    rtsp_url = f"rtsp://127.0.0.1:{args.rtsp_port}/ov_cam0"

    ffmpeg_proc: subprocess.Popen[bytes] | None = None
    tmp_dir_obj = tempfile.TemporaryDirectory(prefix="ov_m6_soak_")
    tmp_dir = Path(tmp_dir_obj.name)

    def _sig_handler(_signum: int, _frame: Any) -> None:
        _cleanup_processes(ffmpeg_proc)
        raise SystemExit(1)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    probe = NvmlGpuProbe(device_index=0)
    baseline_nvml_mb = probe.used_vram_mb()
    peak_nvml_mb = baseline_nvml_mb
    stream_mgr: RtspStreamManager | None = None
    vlm_worker: AsyncVlmWorker | None = None
    index: SemanticVideoIndex | None = None
    sam2: Sam2VideoTrackerAdapter | None = None
    grounder: Owlv2Adapter | None = None
    vision_encoder: Siglip2EdgeVisionEncoder | None = None
    text_encoder: Siglip2Encoder | None = None

    try:
        # Clean stale container from any prior interrupted run.
        _cleanup_processes(None)
        clip_mp4 = _build_davis_mp4(
            args.davis_root, tmp_dir / "davis_300f.mp4", num_frames=args.frames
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
        ffmpeg_log = tmp_dir / "ffmpeg_pub.log"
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

        cfg = PipelineConfig(cam_id="ov_cam0", keyframe_interval=15)
        gov = VramBudgetGovernor(cfg.vram_budget, probe=probe)
        index = SemanticVideoIndex(tmp_dir / "m6_e2e.sqlite3", max_entries=10_000)
        hub = LiveFrameHub()

        # Keep text query encoder on CPU (0 MiB GPU contention) & calibrate index eagerly.
        text_encoder = Siglip2Encoder(device="cpu", batch_size=8, estimated_vram_mb=0)
        text_encoder.load()
        index.set_calibration(text_encoder.logit_scale, text_encoder.logit_bias)

        grounder = Owlv2Adapter(estimated_vram_mb=800, governor=gov)
        vision_encoder = Siglip2EdgeVisionEncoder(
            args.engine_path,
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
            score_threshold=0.10,
            max_frames=args.frames,
            max_buffered_frames=32,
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
        vlm_worker = AsyncVlmWorker(vlm, index=index)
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
            # Sample NVML VRAM until at least 120 RTSP frames have been processed.
            deadline = time.monotonic() + 90.0
            while time.monotonic() < deadline:
                peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())
                if int(stream_mgr.status()["frames_processed"]) >= 120:
                    break
                time.sleep(0.15)
            else:
                raise TimeoutError(
                    f"RTSP stream only processed {stream_mgr.status()['frames_processed']}"
                )

            hz = client.get("/healthz")
            assert hz.status_code == 200
            st_mid = client.get("/api/v1/stream/status")
            assert st_mid.status_code == 200
            snap = client.get("/api/v1/live/snapshot", params={"include_frame": True})
            assert snap.status_code == 200 and snap.json()["payload"] is not None

            with client.stream(
                "GET",
                "/api/v1/live/mjpeg",
                params={"max_frames": 3, "timeout_sec": 3.0},
            ) as mjpeg_resp:
                assert mjpeg_resp.status_code == 200
                mjpeg_bytes = b"".join(mjpeg_resp.iter_bytes())
            mjpeg_frames = mjpeg_bytes.count(b"--frame\r\n")
            assert mjpeg_frames >= 3 and b"\xff\xd8" in mjpeg_bytes

            t_q0 = time.perf_counter()
            q_resp = client.post(
                "/api/v1/query",
                json={
                    "query_text": "cow or animal walking outdoors",
                    "cam_id": "ov_cam0",
                    "top_k": 5,
                },
            )
            query_ms = (time.perf_counter() - t_q0) * 1000.0
            assert q_resp.status_code == 200
            matches = q_resp.json()["matches"]
            assert len(matches) >= 1, (
                f"Expected >= 1 query match on RTSP indexed data, got {q_resp.json()}"
            )

            # Queue first live async VLM verification while RTSP ingestion continues.
            v1_resp = client.post(
                "/api/v1/events/verify",
                json={
                    "event_id": "m6-rtsp-vlm-001",
                    "question": "Is an animal visible outdoors?",
                    "max_frames": 4,
                },
            )
            assert v1_resp.status_code == 202

            # Wait for all 300 RTSP frames while continuously tracking NVML VRAM.
            deadline_end = time.monotonic() + 120.0
            while time.monotonic() < deadline_end:
                peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())
                if (
                    not stream_mgr.is_running
                    or int(stream_mgr.status()["frames_processed"]) >= args.frames
                ):
                    break
                time.sleep(0.15)
            stream_mgr.stop()
            peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())

            _wait_until(
                lambda: index.get_vlm_verification("m6-rtsp-vlm-001") is not None,
                timeout_sec=30.0,
                label="VLM event m6-rtsp-vlm-001",
            )
            v1_get = client.get("/api/v1/events/m6-rtsp-vlm-001")
            assert v1_get.status_code == 200 and v1_get.json()["status"] == "completed"

            # Tier 2 SAM 2.1 Mask Burst on buffered RTSP clip + Tier 3 VLM shed test.
            clip_frames = stream_mgr.latest_clip_frames(max_frames=4)
            assert len(clip_frames) == 4
            _ = sam2.start_session(
                "m6-mask-sess",
                clip_frames[0],
                {1: BoxPromptSpec(xyxy=(160.0, 140.0, 520.0, 420.0), label="object")},
                frame_idx=0,
                ts_ms=0,
            )
            last_masks: dict[int, TrackMaskRecord] = {}
            for idx in range(1, 4):
                last_masks = sam2.propagate_frame(
                    "m6-mask-sess", clip_frames[idx], frame_idx=idx, ts_ms=idx * 33
                )
            mask_uid = index.record_mask_event(
                event_id="m6-mask-ev-001",
                cam_id=cfg.cam_id,
                record=last_masks[1],
            )
            peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())
            coresident_hot_mask = vision_encoder.is_loaded and sam2.is_loaded

            v2_resp = client.post(
                "/api/v1/events/verify",
                json={
                    "event_id": "m6-rtsp-vlm-002",
                    "question": "Is a moving foreground object present?",
                    "max_frames": 4,
                },
            )
            assert v2_resp.status_code == 202
            _wait_until(
                lambda: index.get_vlm_verification("m6-rtsp-vlm-002") is not None,
                timeout_sec=30.0,
                label="VLM event m6-rtsp-vlm-002",
            )
            peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())
            mask_was_shed_by_vlm = (not sam2.is_loaded) and (gov.resident_mb_for("mask") == 0)

            final_status = stream_mgr.status()
            final_hz = client.get("/healthz").json()
            err_counts = dict(final_status.get("error_counts") or {})
            cv_vram_001_events = int(err_counts.get("CV_VRAM_001", 0))
            cv_vram_002_events = int(err_counts.get("CV_VRAM_002", 0)) + (
                1 if gov.state == "SHEDDING" else 0
            )

        assert final_status["frames_processed"] >= args.frames
        assert final_status["embeddings_indexed"] > 0
        assert final_status["pipeline_compute_fps"] >= 20.0, (
            f"Pipeline compute FPS < 20: {final_status['pipeline_compute_fps']}"
        )
        assert peak_nvml_mb <= 6656, f"Peak NVML VRAM exceeded 6656 MiB: {peak_nvml_mb}"
        assert mask_was_shed_by_vlm, "Expected Tier 2 SAM2 mask to be shed by Tier 3 VLM burst"

        report: dict[str, Any] = {
            "hardware": {
                "gpu_total_vram_mb": probe.total_vram_mb(),
                "hard_ceiling_mb": cfg.vram_budget.hard_ceiling_mb,
                "baseline_nvml_vram_mb": baseline_nvml_mb,
                "peak_nvml_vram_mb": int(peak_nvml_mb),
                "within_hard_ceiling": int(peak_nvml_mb) <= cfg.vram_budget.hard_ceiling_mb,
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
                "last_error": final_status["last_error"],
            },
            "fastapi_and_cascade": {
                "mjpeg_frames_received": mjpeg_frames,
                "query_latency_ms": round(query_ms, 3),
                "query_matches_count": len(matches),
                "query_top1_label": matches[0]["class_label"],
                "query_top1_calibrated_score": round(float(matches[0]["calibrated_score"]), 4),
                "mask_event_uid": mask_uid,
                "coresident_hot_mask": coresident_hot_mask,
                "mask_was_shed_by_vlm": mask_was_shed_by_vlm,
                "vlm_verifications_persisted": final_hz["vlm_verifications"],
                "cv_vram_001_events": cv_vram_001_events,
                "cv_vram_002_events": cv_vram_002_events,
            },
        }
        out_path = Path("docs/benchmarks/m6_mediamtx_e2e_soak.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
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
