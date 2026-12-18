"""Official interactive RTX 5060 3-Tier Open-Vocab Video Analytics demo server."""

from __future__ import annotations

import argparse
import base64
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Annotated, Any

import cv2
import numpy as np
from cv_edge_sdk.ingest.opencv_source import OpenCvVideoSource
from cv_edge_sdk.ingest.protocol import VideoFrame
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from fastapi import Body, HTTPException
from fastapi.responses import HTMLResponse

from ov_analytics.adapters import (
    BaseEmbeddingEncoder,
    OmdetTurboTrtGrounder,
    Owlv2Adapter,
    Sam2VideoTrackerAdapter,
    Siglip2Encoder,
    SmolVLM2Adapter,
)
from ov_analytics.adapters.omdet_trt import load_omdet_trt_or_none
from ov_analytics.api import RtspStreamManager, ServiceState, create_app
from ov_analytics.api.server import run_server
from ov_analytics.index import SemanticVideoIndex
from ov_analytics.masks import decode_mask_rle
from ov_analytics.pipeline import AsyncVlmWorker, HotPathFrameResult, HotPathPipeline
from ov_analytics.runtime import (
    NvmlGpuProbe,
    Siglip2EdgeVisionEncoder,
    TrtMultiTensorRunner,
    VramBudgetGovernor,
)
from ov_analytics.schemas import BoxPromptSpec, PipelineConfig, TrackMaskRecord

# VramBudgetGovernor charges every resident component, and Segment (SAM 2) must be admitted while
# a Verify (SmolVLM2) holds its lease, so these have to sum to <= the 6656 MiB hard ceiling.
# Sum: 6400 MiB, leaving 256 MiB. Measured on the RTX 5060 8151 MiB:
#   OWLv2 BF16   800: 751.3 MiB Torch peak (docs/benchmarks/m2_grounding_siglip2_benchmark.json)
#   SigLIP 2    1200: 1254 MiB NVML device total for TRT FP16, including the CUDA context
#                     (docs/benchmarks/m5_edge_optimization_benchmark.json)
#   SAM 2.1     1800: 533.3 MiB Torch peak, 1340 MiB highest NVML device total
#                     (docs/benchmarks/m3_sam2_benchmark.json); margin >= 460 MiB
#   SmolVLM2    2600: NF4, 2034 MiB NVML above baseline
#                     (docs/benchmarks/m4_vlm_distillation_benchmark.json); margin 566 MiB (28%)
OWLV2_ESTIMATED_VRAM_MB = 800
#   OmDet-Turbo TRT 600: engine 111 MiB + activations 38 MiB, 164-230 MiB device-wide added by
#                     loading it, CUDA context excluded (docs/benchmarks/omdet_trt_vram_idle.json);
#                     855 MiB device-wide in use in the paced run with SigLIP 2 loaded
#                     (docs/benchmarks/omdet_trt_paced_omdet_turbo_trt_run1.json); rounded up
#                     It replaces OWLv2 (800) in the hot tier when `--detector omdet-turbo-trt`
#                     is chosen, so the sum only drops
OMDET_TRT_ESTIMATED_VRAM_MB = 600
# Detector of the live scenario demo. OmDet-Turbo on TensorRT is opt-in: the frozen rule in
# eval/davis_quality/selection_rule_omdet_trt.json did not hold (STATUS.md section 2.16).
LIVE_DETECTOR_DEFAULT = "owlv2"
SIGLIP2_ESTIMATED_VRAM_MB = 1200
SAM2_ESTIMATED_VRAM_MB = 1800
SMOLVLM2_ESTIMATED_VRAM_MB = 2600

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DAVIS_ROOT = PROJECT_ROOT / "data/raw/davis2017/DAVIS"
SIGLIP2_ENGINE_PATH = PROJECT_ROOT / "data/models/siglip2_vision_fp16.engine"
OWLV2_ENGINE_PATH = PROJECT_ROOT / "data/models/owlv2_vision_fp16.engine"
DEFAULT_VN_TRAFFIC_SRC = (
    PROJECT_ROOT.parent / "smart-traffic-vn/runs/demo/clip_dense_105650_58s_83s.mp4"
)

_PALETTE = [
    (0, 230, 118),
    (255, 193, 7),
    (64, 196, 255),
    (255, 82, 82),
    (224, 64, 251),
]

SCENARIOS: dict[str, dict[str, Any]] = {
    "vn_traffic": {
        "title": "1. Giao thông VN",
        "prompts": ["motorbike", "car", "person", "helmet"],
        "queries": [
            ("Xe máy trên đường", "a motorbike riding on the street"),
            ("Người đội mũ bảo hiểm", "a person riding a motorbike wearing a helmet"),
            ("Ô tô lưu thông", "a car driving on the road"),
            ("Đường phố đông đúc", "busy street traffic with motorbikes"),
        ],
        "vlm_question": "Are motorbikes or cars visible moving on the street in this clip?",
        "davis_seq": "scooter-black",
    },
    "horse_jump": {
        "title": "2. Nhảy ngựa (Horse Jump)",
        "prompts": ["horse", "person", "helmet", "saddle"],
        "queries": [
            ("Ngựa nhảy rào", "a horse jumping over an obstacle"),
            ("Người cưỡi ngựa", "a person riding a horse outdoors"),
            ("Mũ bảo hiểm cưỡi ngựa", "an equestrian rider wearing a helmet"),
            ("Sân thi đấu ngoài trời", "equestrian show jumping in an arena"),
        ],
        "vlm_question": "Is a person riding a horse outdoors in this clip?",
        "davis_seq": "horsejump-high",
    },
    "hockey": {
        "title": "3. Khúc côn cầu patin (Roller Hockey)",
        "prompts": ["person", "hockey stick", "roller skates", "helmet"],
        "queries": [
            ("Vận động viên patin", "a person wearing inline roller skates holding a hockey stick"),
            ("Gậy khúc côn cầu", "a player holding a hockey stick outdoors"),
            ("Khung thành nhỏ", "a small hockey goal net on pavement"),
            ("Sân trượt ngoài trời", "a roller hockey player practicing on an outdoor court"),
        ],
        "vlm_question": (
            "Is a person wearing inline skates playing roller hockey outdoors in this clip?"
        ),
        "davis_seq": "hockey",
    },
    "cows": {
        "title": "4. Đàn bò (Wildlife)",
        "prompts": ["cow", "cattle", "animal"],
        "queries": [
            ("Bò ngoài đồng cỏ", "a cow walking on green grass outdoors"),
            ("Đàn gia súc", "cattle grazing in a pasture"),
            ("Động vật bốn chân", "a brown and white animal standing on grass"),
            ("Cảnh đồng quê", "cows outdoors on a sunny field"),
        ],
        "vlm_question": "Are cows standing or walking on green grass in this clip?",
        "davis_seq": "cows",
    },
    "city_bus": {
        "title": "5. Xe buýt đô thị (City Bus)",
        "prompts": ["bus", "car", "person", "truck"],
        "queries": [
            ("Xe buýt đô thị", "a city bus driving along a street"),
            ("Phương tiện công cộng", "a large passenger bus on the road"),
            ("Xe cộ thành phố", "urban street vehicles driving past buildings"),
            ("Giao thông ngã tư", "a bus moving through a city street"),
        ],
        "vlm_question": "Is a city bus driving along a street in this clip?",
        "davis_seq": "bus",
    },
}


def _encode_jpg_b64(img_bgr: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _build_davis_single_seq_mp4(seq: str, out_mp4: Path, *, repeat: int = 2) -> Path:
    seq_dir = DAVIS_ROOT / "JPEGImages/480p" / seq
    imgs = sorted(seq_dir.glob("*.jpg"))
    if not imgs:
        raise FileNotFoundError(f"Missing DAVIS sequence frames in {seq_dir}")
    picked = imgs * max(1, repeat)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary not found")
    proc = subprocess.Popen(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "854x480",
            "-r",
            "18",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert proc.stdin is not None
        for p in picked:
            img = cv2.imread(str(p))
            if img is None:
                continue
            if img.shape[:2] != (480, 854):
                img = cv2.resize(img, (854, 480), interpolation=cv2.INTER_AREA)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        if proc.wait(timeout=60) != 0:
            raise RuntimeError(f"ffmpeg clip build failed for {out_mp4}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    return out_mp4


def _build_vn_traffic_mp4(
    vn_src: Path,
    out_mp4: Path,
    *,
    num_frames: int = 240,
) -> Path:
    ffmpeg_bin = shutil.which("ffmpeg")
    if vn_src.is_file() and ffmpeg_bin is not None:
        res = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(vn_src),
                "-vf",
                (
                    "scale=854:480:force_original_aspect_ratio=decrease,"
                    "pad=854:480:(ow-iw)/2:(oh-ih)/2"
                ),
                "-r",
                "20",
                "-frames:v",
                str(num_frames),
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-an",
                str(out_mp4),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if res.returncode == 0 and out_mp4.is_file() and out_mp4.stat().st_size > 10_000:
            return out_mp4
    return _build_davis_single_seq_mp4(str(SCENARIOS["vn_traffic"]["davis_seq"]), out_mp4)


class SwitchableLoopingSource:
    """Thread-safe VideoSourceProtocol resetting tracker cleanly on wrap & clip switch."""

    def __init__(
        self,
        initial_mp4: Path,
        *,
        cam_id: str,
        frame_interval_sec: float = 0.055,
        on_clip_reset: Callable[[], None] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._mp4_path = initial_mp4
        self._cam_id = cam_id
        self._frame_interval_sec = frame_interval_sec
        self._on_clip_reset = on_clip_reset
        self._inner: OpenCvVideoSource | None = None
        self._global_idx = 0
        self._pending_switch: tuple[Path, Callable[[], None] | None, threading.Event] | None = None

    @property
    def width(self) -> int:
        with self._lock:
            return self._inner.width if self._inner is not None else 854

    @property
    def height(self) -> int:
        with self._lock:
            return self._inner.height if self._inner is not None else 480

    @property
    def fps(self) -> float:
        return 1.0 / max(self._frame_interval_sec, 1e-3)

    @property
    def active_kind(self) -> str:
        return "opencv_switch_loop"

    def request_switch(
        self,
        new_mp4: Path,
        *,
        on_switched: Callable[[], None] | None = None,
    ) -> threading.Event:
        """Queue clip switch to execute safely on the stream worker thread."""
        done = threading.Event()
        with self._lock:
            if self._pending_switch is not None:
                self._pending_switch[2].set()
            if self._inner is None:
                self._mp4_path = new_mp4
                if on_switched is not None:
                    on_switched()
                done.set()
            else:
                self._pending_switch = (new_mp4, on_switched, done)
        return done

    def open(self) -> None:
        with self._lock:
            self.close()
            src = OpenCvVideoSource(self._mp4_path, cam_id=self._cam_id)
            src.open()
            self._inner = src

    def read(self) -> VideoFrame | None:
        with self._lock:
            pending = self._pending_switch
            self._pending_switch = None
            if pending is not None:
                new_mp4, on_switched, done = pending
                try:
                    self._mp4_path = new_mp4
                    if self._inner is not None:
                        self._inner.close()
                    src = OpenCvVideoSource(new_mp4, cam_id=self._cam_id)
                    src.open()
                    self._inner = src
                    if on_switched is not None:
                        on_switched()
                finally:
                    done.set()
            if self._inner is None:
                return None
            frame = self._inner.read()
            if frame is None:
                self._inner.open()
                if self._on_clip_reset is not None:
                    self._on_clip_reset()
                frame = self._inner.read()
                if frame is None:
                    return None
            idx = self._global_idx
            self._global_idx += 1
        time.sleep(self._frame_interval_sec)
        return VideoFrame(
            frame_idx=idx,
            ts_ms=int(idx * self._frame_interval_sec * 1000.0),
            frame_bgr=frame.frame_bgr,
            cam_id=self._cam_id,
        )

    def __iter__(self) -> Iterator[VideoFrame]:
        while True:
            frame = self.read()
            if frame is None:
                break
            yield frame

    def close(self) -> None:
        with self._lock:
            if self._pending_switch is not None:
                self._pending_switch[2].set()
                self._pending_switch = None
            if self._inner is not None:
                self._inner.close()
                self._inner = None

    def __enter__(self) -> SwitchableLoopingSource:
        self.open()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


class AnnotatedDemoHotPathPipeline(HotPathPipeline):
    """HotPathPipeline subclass drawing tracked boxes + HUD onto LiveFrameHub."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._demo_live_hub: LiveFrameHub = kwargs.pop("live_hub")
        kwargs["live_hub"] = LiveFrameHub()
        kwargs["publish_jpeg"] = False
        super().__init__(*args, **kwargs)
        self._demo_lock = threading.RLock()
        self._latest_frame: np.ndarray | None = None
        self._latest_boxes: list[tuple[int, str, tuple[float, float, float, float], float]] = []

    @property
    def live_hub(self) -> LiveFrameHub:
        return self._demo_live_hub

    def reset_for_scene(self) -> None:
        with self._demo_lock:
            self._latest_boxes = []
            self._latest_frame = None

    def process_frame(
        self,
        frame: VideoFrame,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.22,
    ) -> HotPathFrameResult:
        res = super().process_frame(frame, prompts, score_threshold=score_threshold)
        vis = frame.frame_bgr.copy()
        h, w = vis.shape[:2]

        with self._lock:
            label_by_track = {
                trk.track_id: self._labels.label_for(trk.class_id) for trk in res.tracks
            }

        active_boxes: list[tuple[int, str, tuple[float, float, float, float], float]] = []
        for trk in res.tracks:
            label = label_by_track.get(trk.track_id, f"class_{trk.class_id}")
            x1 = max(0, min(w - 1, int(round(trk.xyxy[0]))))
            y1 = max(0, min(h - 1, int(round(trk.xyxy[1]))))
            x2 = max(1, min(w, int(round(trk.xyxy[2]))))
            y2 = max(1, min(h, int(round(trk.xyxy[3]))))
            color = _PALETTE[trk.track_id % len(_PALETTE)]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            tag = f"#{trk.track_id} {label} {trk.conf:.2f}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            ty = max(th + 8, y1)
            cv2.rectangle(vis, (x1, ty - th - 8), (x1 + tw + 10, ty), color, -1)
            cv2.putText(
                vis,
                tag,
                (x1 + 5, ty - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (10, 15, 25),
                2,
                cv2.LINE_AA,
            )
            active_boxes.append((trk.track_id, label, trk.xyxy, trk.conf))

        with self._demo_lock:
            self._latest_frame = frame.frame_bgr.copy()
            self._latest_boxes = active_boxes

        mode = (
            "KEYFRAME: OWLv2+NMS + SigLIP2 TRT+ReID"
            if res.ran_grounder
            else "FAST TRACKER (Rust+CMC)"
        )
        hud = f"Tier 1 [{mode}] | frame #{res.frame_idx} | boxes: {len(res.tracks)}"
        cv2.rectangle(vis, (8, 8), (620, 38), (11, 16, 32), -1)
        cv2.putText(
            vis,
            hud,
            (16, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (43, 212, 158) if res.ran_grounder else (147, 197, 253),
            2,
            cv2.LINE_AA,
        )

        jpeg_bytes: bytes | None = None
        if self._demo_live_hub.has_subscribers:
            ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            jpeg_bytes = buf.tobytes() if ok else None
        self._demo_live_hub.publish(
            {
                "cam_id": self.config.cam_id,
                "frame_idx": frame.frame_idx,
                "ts_ms": frame.ts_ms,
                "track_count": len(res.tracks),
                "gate_reason": res.gate_reason,
                "ran_grounder": res.ran_grounder,
            },
            jpeg_bytes=jpeg_bytes,
        )
        return res

    def latest_frame_and_box(
        self,
    ) -> tuple[np.ndarray, tuple[int, str, tuple[float, float, float, float]]] | None:
        with self._demo_lock:
            if self._latest_frame is None:
                return None
            frame_copy = self._latest_frame.copy()
            h, w = frame_copy.shape[:2]
            if self._latest_boxes:

                def _fg_score(
                    item: tuple[int, str, tuple[float, float, float, float], float],
                ) -> float:
                    bx1, by1, bx2, by2 = item[2]
                    area = max(1.0, float(bx2 - bx1) * float(by2 - by1))
                    return float(item[3] * (area**0.5))

                best = max(self._latest_boxes, key=_fg_score)
                return frame_copy, (best[0], best[1], best[2])
            return frame_copy, (1, "object", (w * 0.25, h * 0.2, w * 0.75, h * 0.85))


_DASHBOARD_HTML = """<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Open-Vocab Video Analytics — RTX 5060 Verified Demo</title>
  <style>
    :root {
      --bg: #0a0f1e; --panel: #131b31; --panel2: #0e1528; --border: #263357;
      --text: #eef3ff; --muted: #93a6d8; --blue: #4f8cff;
      --green: #2bd49e; --cyan: #22d3ee; --red: #f87171;
    }
    * { box-sizing: border-box; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 14px 20px; }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between;
      align-items: center; gap: 10px; margin-bottom: 10px;
    }
    h1 { font-size: 19px; margin: 0; }
    .sub { font-size: 12.5px; color: var(--muted); margin-top: 2px; }
    .pill {
      background: rgba(43,212,158,0.14); color: var(--green);
      border: 1px solid rgba(43,212,158,0.35);
      padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
    }
    .scene-bar {
      display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px;
      background: var(--panel); border: 1px solid var(--border);
      padding: 10px 12px; border-radius: 12px; align-items: center;
    }
    .scene-btn {
      background: var(--panel2); border: 1px solid var(--border); color: var(--muted);
      padding: 7px 13px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
    }
    .scene-btn:hover { color: #fff; border-color: var(--blue); }
    .scene-btn.active { background: var(--blue); color: #fff; border-color: var(--blue); }
    .grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; align-items: start; }
    .card {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 12px; padding: 14px;
    }
    .card h2 { margin: 0 0 4px 0; font-size: 15px; color: #fff; }
    .desc { margin: 0 0 10px 0; font-size: 12.5px; color: var(--muted); line-height: 1.4; }
    img.stream {
      width: 100%; border-radius: 8px; border: 1px solid var(--border);
      background: #000; min-height: 270px; object-fit: contain; display: block;
    }
    .stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 10px; }
    .stat {
      background: var(--panel2); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 10px;
    }
    .stat .k { font-size: 11px; color: var(--muted); }
    .stat .v { font-size: 16px; font-weight: 700; margin-top: 2px; }
    .row { display: flex; gap: 8px; margin-bottom: 8px; }
    input {
      flex: 1; background: var(--panel2); border: 1px solid var(--border);
      color: var(--text); padding: 8px 10px; border-radius: 8px; font-size: 13px;
    }
    button {
      background: var(--blue); color: #fff; border: none; border-radius: 8px;
      padding: 8px 14px; font-weight: 600; cursor: pointer; font-size: 13px;
    }
    button.tier2 { background: #0891b2; }
    button.tier3 { background: #7c3aed; }
    button:hover { filter: brightness(1.1); }
    .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
    .chip {
      background: var(--panel2); border: 1px solid var(--border); color: var(--muted);
      padding: 4px 9px; border-radius: 999px; font-size: 11.5px; cursor: pointer;
    }
    .chip:hover { color: #fff; border-color: var(--blue); }
    .matches {
      display: grid; grid-template-columns: repeat(auto-fill, minmax(145px, 1fr));
      gap: 8px; margin-top: 8px;
    }
    .mcard {
      background: var(--panel2); border: 1px solid var(--border);
      border-radius: 8px; overflow: hidden; font-size: 11.5px;
    }
    .mcard img { width: 100%; height: 92px; object-fit: cover; display: block; background: #000; }
    .mcard .meta { padding: 6px 8px; }
    .vlm-frames { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin: 8px 0; }
    .vlm-frames img {
      width: 100%; height: 64px; object-fit: cover;
      border-radius: 6px; border: 1px solid var(--border);
    }
    .badge-yes {
      display:inline-block; background: rgba(43,212,158,0.18); color: var(--green);
      border: 1px solid var(--green); padding: 2px 8px; border-radius: 6px; font-weight: 700;
    }
    .badge-no {
      display:inline-block; background: rgba(248,113,113,0.18); color: var(--red);
      border: 1px solid var(--red); padding: 2px 8px; border-radius: 6px; font-weight: 700;
    }
    .outbox {
      background: var(--panel2); border: 1px solid var(--border); border-radius: 8px;
      padding: 10px; font-size: 12.5px; line-height: 1.45;
    }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Open-Vocab Video Analytics — RTX 5060 (8GB VRAM) Multi-Scenario Demo</h1>
      <div class="sub">
        5 kịch bản đơn cảnh: Tier 1 (Nhãn mở + Tìm kiếm) → Tier 2 (SAM 2.1 Mask) →
        Tier 3 (SmolVLM2 + Tự nhả VRAM)
      </div>
    </div>
    <span class="pill" id="vramGovBadge">VramBudgetGovernor · Ceiling 6656 MiB</span>
  </header>

  <div class="scene-bar">
    <span style="font-size:12.5px;color:var(--muted);margin-right:4px;">Chọn kịch bản demo:</span>
    <div id="sceneButtons" style="display:flex;flex-wrap:wrap;gap:8px;"></div>
  </div>

  <div class="grid">
    <div style="display:flex; flex-direction:column; gap:14px;">
      <div class="card">
        <h2>Video Live (<span id="activeSceneTitle">...</span>)</h2>
        <div class="desc">
          <b>OWLv2 (TRT FP16) + NMS</b> detect thích ứng;
          <b>SparseFlowCMC + Rust UnifiedTracker</b> bám mượt khi lia máy;
          <b>SigLIP 2 (TRT 10.16 FP16)</b> lập chỉ mục &amp; Re-ID khôi phục ID.
        </div>
        <img
          id="liveImg"
          class="stream"
          src="/api/v1/live/mjpeg"
          alt="Live Annotated MJPEG Stream"
        />
        <div class="stats">
          <div class="stat"><div class="k">Compute FPS</div><div class="v" id="stFps">--</div></div>
          <div class="stat">
            <div class="k">VRAM NVML / 6656 MiB</div><div class="v" id="stVram">--</div>
          </div>
          <div class="stat">
            <div class="k">Tracks / Vector Obs</div><div class="v" id="stObs">--</div>
          </div>
          <div class="stat">
            <div class="k">Ground / Frames</div><div class="v" id="stFrames">--</div>
          </div>
        </div>
      </div>

      <div class="card">
        <h2>Tier 2: Cắt mặt nạ từng pixel (SAM 2.1 Hiera-Tiny)</h2>
        <div class="desc">
          Chọn đối tượng chính trên cảnh hiện tại để cắt mặt nạ — tự động được
          <code>VramBudgetGovernor</code> giải phóng khi Tier 3 VLM chạy.
        </div>
        <div class="row">
          <button id="btnSeg" class="tier2" onclick="runSegment()">
            Segment đối tượng hiện tại (SAM 2.1)
          </button>
        </div>
        <div id="segResult" class="outbox">
          Chuyển cảnh xong bấm nút để cắt mặt nạ trên cảnh đó.
        </div>
      </div>
    </div>

    <div style="display:flex; flex-direction:column; gap:14px;">
      <div class="card">
        <h2>Đổi bộ nhãn phát hiện tự do (Open-Vocab Prompts)</h2>
        <div class="row">
          <input id="promptsInput" value="" />
          <button id="btnPrompts" onclick="updatePrompts()">Cập nhật nhãn</button>
        </div>
        <div id="promptStatus" style="font-size:12px;color:var(--green);">Đang tải...</div>
      </div>

      <div class="card">
        <h2>Tìm kiếm cảnh bằng ngôn ngữ tự nhiên (SigLIP 2 + Rust SIMD)</h2>
        <div class="desc">
          Bấm gợi ý theo từng kịch bản hoặc gõ mô tả để lấy tối đa 4 track độc lập khớp nhất:
        </div>
        <div id="queryChips" class="chips"></div>
        <div class="row">
          <input id="queryInput" value="" />
          <button id="btnQuery" onclick="runQuery()">Tìm kiếm</button>
        </div>
        <div id="queryResults" class="outbox">Chọn gợi ý hoặc bấm Tìm kiếm...</div>
      </div>

      <div class="card">
        <h2>Tier 3: VLM kiểm chứng sự kiện &amp; Tự động Shed VRAM (SmolVLM2 4-bit)</h2>
        <div class="row">
          <input id="vlmQuestion" value="" />
          <button id="btnVlm" class="tier3" onclick="triggerVlm()">Kiểm chứng Clip (VLM)</button>
        </div>
        <div id="vlmResult" class="outbox">
          Bấm nút để gửi 4 frame trải đều tới SmolVLM2 4-bit NF4...
        </div>
      </div>
    </div>
  </div>

  <script>
    let SCENES = {};
    let CURRENT_SCENE = '';

    async function loadMeta() {
      const meta = await fetch('/api/demo/scenarios').then(r => r.json());
      SCENES = meta.scenarios;
      CURRENT_SCENE = meta.active;
      renderSceneUI();
    }

    function renderSceneUI() {
      const bar = document.getElementById('sceneButtons');
      bar.replaceChildren();
      for (const [sid, s] of Object.entries(SCENES)) {
        const btn = document.createElement('button');
        btn.className = 'scene-btn' + (sid === CURRENT_SCENE ? ' active' : '');
        btn.id = 'btn-scene-' + sid;
        btn.textContent = s.title;
        btn.addEventListener('click', () => switchScene(sid));
        bar.appendChild(btn);
      }
      const s = SCENES[CURRENT_SCENE];
      if (!s) return;
      document.getElementById('activeSceneTitle').textContent = s.title;
      document.getElementById('promptsInput').value = s.prompts.join(', ');
      document.getElementById('promptStatus').textContent =
        'Đang nhận diện: ' + s.prompts.join(', ');
      document.getElementById('vlmQuestion').value = s.vlm_question;
      const chips = document.getElementById('queryChips');
      chips.replaceChildren();
      for (const [lbl, q] of s.queries) {
        const chip = document.createElement('span');
        chip.className = 'chip';
        chip.textContent = lbl;
        chip.addEventListener('click', () => quickQuery(q));
        chips.appendChild(chip);
      }
      document.getElementById('queryInput').value = s.queries[0][1];
    }

    async function switchScene(sid) {
      const res = await fetch('/api/demo/scene/' + encodeURIComponent(sid), { method: 'POST' });
      const data = await res.json();
      if (!res.ok) return;
      CURRENT_SCENE = data.active;
      renderSceneUI();
      document.getElementById('queryResults').textContent =
        'Đã chuyển sang ' + SCENES[CURRENT_SCENE].title + ' — đợi 1–2 giây rồi bấm Tìm kiếm!';
      document.getElementById('segResult').textContent =
        'Đã chuyển cảnh. Bấm Segment để cắt mặt nạ đối tượng mới.';
      document.getElementById('vlmResult').textContent =
        'Đã cập nhật câu hỏi theo cảnh mới. Bấm Kiểm chứng Clip.';
    }

    async function refreshTelemetry() {
      try {
        const [hz, st, gov] = await Promise.all([
          fetch('/healthz').then(r => r.json()),
          fetch('/api/v1/stream/status').then(r => r.json()),
          fetch('/api/demo/governor').then(r => r.json()),
        ]);
        document.getElementById('stFps').textContent = (st.pipeline_compute_fps || 0).toFixed(1);
        document.getElementById('stVram').textContent = (hz.vram_used_mb ?? '?') + ' MiB';
        document.getElementById('stObs').textContent = hz.tracks + ' / ' + hz.observations;
        document.getElementById('stFrames').textContent =
          st.keyframe_ground_calls + ' / ' + st.frames_processed;
        document.getElementById('vramGovBadge').textContent =
          `Governor: ${gov.state} · Resident hot=${gov.hot_mb} mask=${gov.mask_mb} ` +
          `vlm=${gov.vlm_mb} MiB / 6656`;
      } catch (e) {}
    }

    async function updatePrompts() {
      const raw = document.getElementById('promptsInput').value
        .split(',').map(s => s.trim()).filter(Boolean);
      const res = await fetch('/api/v1/stream/prompts', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({prompts: raw})
      });
      const data = await res.json();
      document.getElementById('promptStatus').textContent = res.ok
        ? 'Đang nhận diện: ' + data.prompts.join(', ')
        : 'Lỗi: ' + JSON.stringify(data);
    }

    function quickQuery(text) {
      document.getElementById('queryInput').value = text;
      runQuery();
    }

    async function runQuery() {
      const q = document.getElementById('queryInput').value;
      const box = document.getElementById('queryResults');
      box.textContent = 'Đang truy vấn VectorGallery (Rust SIMD)...';
      const res = await fetch('/api/v1/query', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({query_text: q, top_k: 4, deduplicate_tracks: true})
      });
      const data = await res.json();
      if (!res.ok) { box.textContent = JSON.stringify(data); return; }
      if (!data.matches.length) {
        box.textContent = 'Chưa có track phù hợp trong chỉ mục.'; return;
      }
      const grid = document.createElement('div');
      grid.className = 'matches';
      for (const m of data.matches.slice(0, 4)) {
        const tid = Number.parseInt(m.track_id, 10) || 0;
        const ts = Number.parseInt(m.t_start_ms, 10) || 0;
        const card = document.createElement('div');
        card.className = 'mcard';

        const img = document.createElement('img');
        img.src = '/api/v1/observations/thumbnail?uid=' + encodeURIComponent(m.uid);
        img.alt = String(m.class_label ?? '');
        card.appendChild(img);

        const meta = document.createElement('div');
        meta.className = 'meta';

        const titleRow = document.createElement('div');
        const boldTitle = document.createElement('b');
        boldTitle.textContent = '#' + tid + ' ' + String(m.class_label ?? '');
        titleRow.appendChild(boldTitle);
        meta.appendChild(titleRow);

        const scoreRow = document.createElement('div');
        scoreRow.style.color = 'var(--green)';
        scoreRow.textContent = 'Score: ';
        const boldScore = document.createElement('b');
        boldScore.textContent = Number(m.calibrated_score || 0).toFixed(4);
        scoreRow.appendChild(boldScore);
        meta.appendChild(scoreRow);

        const subRow = document.createElement('div');
        subRow.style.color = 'var(--muted)';
        subRow.textContent = 'cos=' + Number(m.raw_cosine || 0).toFixed(3) + ' · ' + ts + 'ms';
        meta.appendChild(subRow);

        card.appendChild(meta);
        grid.appendChild(card);
      }
      box.replaceChildren(grid);
    }

    async function runSegment() {
      const box = document.getElementById('segResult');
      box.textContent = 'Đang chạy SAM 2.1 Hiera-Tiny trên RTX 5060...';
      const res = await fetch('/api/demo/segment', { method: 'POST' });
      const data = await res.json();
      if (!res.ok) { box.textContent = JSON.stringify(data); return; }

      const hdr = document.createElement('div');
      hdr.style.marginBottom = '8px';
      const bTrack = document.createElement('b');
      bTrack.textContent = 'Track #' + (Number.parseInt(data.track_id, 10) || 0) +
        ' (' + String(data.label ?? '') + ')';
      const bArea = document.createElement('b');
      bArea.textContent = String(Number.parseInt(data.mask_area_px, 10) || 0) + ' px';
      const bMask = document.createElement('b');
      bMask.textContent = String(Number.parseInt(data.mask_tier_mb, 10) || 0) + ' MiB';
      const bVram = document.createElement('b');
      bVram.textContent = String(data.vram_used_mb ?? '?') + ' MiB';
      hdr.append(
        bTrack,
        document.createTextNode(' · Diện tích mặt nạ: '),
        bArea,
        document.createTextNode(' · SAM 2.1 Resident: '),
        bMask,
        document.createTextNode(' · NVML: '),
        bVram
      );

      const img = document.createElement('img');
      img.className = 'stream';
      img.style.minHeight = '180px';
      img.alt = 'SAM 2.1 Mask';
      img.src = 'data:image/jpeg;base64,' + String(data.overlay_jpg_b64 || '');

      box.replaceChildren(hdr, img);
      refreshTelemetry();
    }

    async function triggerVlm() {
      const q = document.getElementById('vlmQuestion').value;
      const out = document.getElementById('vlmResult');
      out.textContent = 'Đang gửi 4 frame tới SmolVLM2-2.2B 4-bit NF4...';
      const res = await fetch('/api/demo/verify', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({question: q})
      });
      const data = await res.json();
      if (!res.ok) { out.textContent = JSON.stringify(data); return; }
      const r = data.result;

      const topRow = document.createElement('div');
      topRow.style.marginBottom = '6px';
      const badge = document.createElement('span');
      badge.className = r.verified ? 'badge-yes' : 'badge-no';
      badge.textContent = r.verified ? 'YES (XÁC NHẬN)' : 'NO (PHỦ NHẬN)';
      const bConf = document.createElement('b');
      bConf.textContent = (Number(r.confidence || 0) * 100).toFixed(1) + '%';
      const bLat = document.createElement('b');
      bLat.textContent = String(data.latency_ms ?? 0) + ' ms';
      topRow.append(
        badge,
        document.createTextNode('   Confidence: '),
        bConf,
        document.createTextNode(' · Độ trễ: '),
        bLat
      );

      const reasonRow = document.createElement('div');
      reasonRow.style.color = 'var(--muted)';
      reasonRow.style.marginBottom = '6px';
      reasonRow.textContent = String(r.reasoning ?? '');

      const govRow = document.createElement('div');
      govRow.style.color = 'var(--cyan)';
      govRow.style.marginBottom = '6px';
      const bBefore = document.createElement('b');
      bBefore.textContent = String(Boolean(data.mask_was_resident_before));
      const bShed = document.createElement('b');
      bShed.textContent = String(Boolean(data.mask_was_shed));
      govRow.append(
        document.createTextNode('Governor Shed Check: Tier 2 (SAM 2.1) was resident='),
        bBefore,
        document.createTextNode(' → shed after VLM='),
        bShed,
        document.createTextNode(
          ' (mask=' + (Number.parseInt(data.mask_tier_after_mb, 10) || 0) + ' MiB)'
        )
      );

      const strip = document.createElement('div');
      strip.className = 'vlm-frames';
      for (const b of (data.frames_b64 || [])) {
        const img = document.createElement('img');
        img.src = 'data:image/jpeg;base64,' + String(b);
        strip.appendChild(img);
      }

      out.replaceChildren(topRow, reasonRow, govRow, strip);
      refreshTelemetry();
    }

    loadMeta();
    setInterval(refreshTelemetry, 900);
    refreshTelemetry();
  </script>
</body>
</html>
"""


def live_profile(grounder: object, *, classic: bool) -> Callable[..., PipelineConfig]:
    """The pipeline profile for `grounder`: the classic one if asked for or if it cannot do better.

    `PipelineConfig.for_open_vocab` turns on objectness recovery and vocabulary competition,
    which read the objectness and margins OWLv2 reports. OmDet-Turbo on TensorRT reports neither
    (STATUS.md section 2.16 was measured on the classic profile), so with it recovery would only
    lower the grounding threshold and competition has nothing to read: it always gets the classic
    profile.
    """
    if classic or isinstance(grounder, OmdetTurboTrtGrounder):
        return PipelineConfig.for_open_vocab_classic
    return PipelineConfig.for_open_vocab


def main() -> None:
    parser = argparse.ArgumentParser(description="Official 3-Tier Open-Vocab Demo Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--no-trt-owlv2", action="store_true")
    parser.add_argument(
        "--detector",
        choices=("owlv2", "omdet-turbo-trt"),
        default=LIVE_DETECTOR_DEFAULT,
        help="live scenario demo: the open-vocabulary detector. omdet-turbo-trt needs `timm`, "
        "the weights and an engine (see STATUS.md section 2.16); if any is missing it falls back "
        "to owlv2 with a one-line warning",
    )
    parser.add_argument("--no-trt-siglip2", action="store_true")
    parser.add_argument("--no-async-grounding", action="store_true")
    parser.add_argument(
        "--classic-profile",
        action="store_true",
        help="use PipelineConfig.for_open_vocab_classic: no objectness recovery, no vocabulary "
        "competition, two-hit confirmation (the live profile before STATUS 2.15)",
    )
    parser.add_argument("--vn-traffic-src", type=Path, default=DEFAULT_VN_TRAFFIC_SRC)
    parser.add_argument(
        "--videos",
        type=Path,
        help="search your own videos instead of running the live scenario demo",
    )
    parser.add_argument(
        "--prompts",
        help="with --videos: comma-separated labels the detector looks for while indexing",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        help="with --videos: where to keep the index (default: data/demo-index/<folder>-<hash>)",
    )
    parser.add_argument(
        "--grounder",
        choices=("owlv2", "omdet-turbo"),
        default="owlv2",
        help="with --videos: the detector used while indexing; omdet-turbo needs the optional "
        "`omdet` extra (timm) and falls back to owlv2 with a warning if it is not available",
    )
    args = parser.parse_args()

    if args.videos is not None:
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from ops import folder_demo

        prompts = tuple(p.strip() for p in (args.prompts or "").split(",") if p.strip())
        raise SystemExit(
            folder_demo.run(
                args.videos,
                host=args.host,
                port=args.port,
                prompts=prompts or folder_demo.DEFAULT_PROMPTS,
                index_dir=args.index_dir,
                detector=args.grounder,
            )
        )

    tmp_dir_obj = tempfile.TemporaryDirectory(prefix="ov_demo_")
    index: SemanticVideoIndex | None = None
    text_encoder: Siglip2Encoder | None = None
    owl_runner: TrtMultiTensorRunner | None = None
    grounder: Owlv2Adapter | OmdetTurboTrtGrounder | None = None
    vision_encoder: BaseEmbeddingEncoder | None = None
    stream_mgr: RtspStreamManager | None = None
    sam2: Sam2VideoTrackerAdapter | None = None
    vlm_worker: AsyncVlmWorker | None = None

    try:
        tmp_dir = Path(tmp_dir_obj.name)
        clip_paths: dict[str, Path] = {
            "vn_traffic": _build_vn_traffic_mp4(args.vn_traffic_src, tmp_dir / "vn_traffic.mp4")
        }
        for sid in ("horse_jump", "hockey", "cows", "city_bus"):
            clip_paths[sid] = _build_davis_single_seq_mp4(
                str(SCENARIOS[sid]["davis_seq"]),
                tmp_dir / f"{sid}.mp4",
            )

        active_scene = {"id": "vn_traffic"}
        scene_lock = threading.RLock()

        probe = NvmlGpuProbe(device_index=0)
        # The pipeline profile is chosen once the detector is known (`live_profile`); the VRAM
        # budget is the same in every profile.
        gov = VramBudgetGovernor(
            PipelineConfig.for_open_vocab_classic("ov_demo_cam0").vram_budget, probe=probe
        )
        index = SemanticVideoIndex(
            tmp_dir / "demo.sqlite3",
            max_entries=10_000,
            retention_max_observations=5000,
        )
        hub = LiveFrameHub()

        text_encoder = Siglip2Encoder(device="cpu", batch_size=8, estimated_vram_mb=0)
        text_encoder.load()
        index.set_calibration(text_encoder.logit_scale, text_encoder.logit_bias)

        if args.detector == "omdet-turbo-trt":
            grounder = load_omdet_trt_or_none(
                estimated_vram_mb=OMDET_TRT_ESTIMATED_VRAM_MB, governor=gov
            )
        if grounder is None:
            if not args.no_trt_owlv2 and OWLV2_ENGINE_PATH.is_file():
                owl_runner = TrtMultiTensorRunner(
                    OWLV2_ENGINE_PATH,
                    backend_name="trt_fp16",
                    verify_sha256=True,
                    strict_meta=True,
                )
            grounder = Owlv2Adapter(
                estimated_vram_mb=OWLV2_ESTIMATED_VRAM_MB, governor=gov, vision_runner=owl_runner
            )

        if not args.no_trt_siglip2 and SIGLIP2_ENGINE_PATH.is_file():
            edge_encoder = Siglip2EdgeVisionEncoder(
                SIGLIP2_ENGINE_PATH,
                backend="trt_fp16",
                require_cuda=True,
                batch_size=8,
                verify_sha256=True,
                strict_meta=True,
                estimated_vram_mb=SIGLIP2_ESTIMATED_VRAM_MB,
                text_encoder=text_encoder,
                governor=gov,
            )
            edge_encoder.load()
            vision_encoder = edge_encoder
        else:
            gpu_siglip = Siglip2Encoder(
                batch_size=8, estimated_vram_mb=SIGLIP2_ESTIMATED_VRAM_MB, governor=gov
            )
            gpu_siglip.load()
            vision_encoder = gpu_siglip
        grounder.load()
        cfg = live_profile(grounder, classic=args.classic_profile)(
            cam_id="ov_demo_cam0",
            keyframe_interval=5,
            max_crops_per_keyframe=6,
            async_grounding=not args.no_async_grounding,
            store_thumbnails=True,
        )

        pipeline: AnnotatedDemoHotPathPipeline | None = None
        pipeline = AnnotatedDemoHotPathPipeline(
            cfg,
            grounder=grounder,
            encoder=vision_encoder,
            index=index,
            governor=gov,
            live_hub=hub,
            tracker_backend="auto",
        )
        source = SwitchableLoopingSource(
            clip_paths["vn_traffic"],
            cam_id=cfg.cam_id,
            frame_interval_sec=0.055,
            on_clip_reset=pipeline.reset_tracking,
        )
        stream_mgr = RtspStreamManager(
            source,
            pipeline,
            source_uri="demo://multi-scenario",
            prompts=SCENARIOS["vn_traffic"]["prompts"],
            score_threshold=0.22,
            max_buffered_frames=32,
            auto_reconnect=True,
        )

        sam2 = Sam2VideoTrackerAdapter(estimated_vram_mb=SAM2_ESTIMATED_VRAM_MB, governor=gov)
        vlm = SmolVLM2Adapter(
            estimated_vram_mb=SMOLVLM2_ESTIMATED_VRAM_MB,
            response_format="vqa_yesno",
            max_frames=4,
            max_image_size=384,
            max_new_tokens=16,
            governor=gov,
        )
        vlm_worker = AsyncVlmWorker(vlm, index=index, overflow_policy="drop_oldest")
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

        @app.get("/", response_class=HTMLResponse)
        def dashboard() -> str:
            return _DASHBOARD_HTML

        @app.get("/api/demo/scenarios")
        def demo_scenarios() -> dict[str, Any]:
            with scene_lock:
                return {"active": active_scene["id"], "scenarios": SCENARIOS}

        @app.post("/api/demo/scene/{scene_id}")
        def demo_switch_scene(scene_id: str) -> dict[str, Any]:
            if scene_id not in SCENARIOS:
                raise HTTPException(status_code=404, detail=f"Unknown scene '{scene_id}'")
            assert stream_mgr is not None
            prompts = SCENARIOS[scene_id]["prompts"]

            def _apply_scene() -> None:
                pipeline.reset_for_scene()
                stream_mgr.update_prompts(
                    prompts,
                    score_threshold=0.22,
                    reset_tracking=True,
                )

            with scene_lock:
                active_scene["id"] = scene_id
                switched_evt = source.request_switch(
                    clip_paths[scene_id],
                    on_switched=_apply_scene,
                )
            switched_evt.wait(timeout=2.0)
            return {"active": scene_id, "scenario": SCENARIOS[scene_id]}

        @app.get("/api/demo/governor")
        def demo_governor() -> dict[str, Any]:
            return {
                "state": gov.state,
                "hot_mb": gov.resident_mb_for("hot"),
                "mask_mb": gov.resident_mb_for("mask"),
                "vlm_mb": gov.resident_mb_for("vlm"),
            }

        @app.post("/api/demo/segment")
        def demo_segment() -> dict[str, Any]:
            assert sam2 is not None and index is not None
            snap = pipeline.latest_frame_and_box()
            if snap is None:
                raise HTTPException(status_code=400, detail="Stream not warmed up yet")
            frame_bgr, (tid, label, xyxy) = snap
            sess_id = f"demo-seg-{int(time.time() * 1000)}"
            try:
                mask_rec = sam2.start_session(
                    sess_id,
                    frame_bgr,
                    {tid: BoxPromptSpec(xyxy=xyxy, label=label)},
                    frame_idx=0,
                    ts_ms=0,
                )[tid]
                mask_bin = decode_mask_rle(mask_rec.mask_rle) > 0
            finally:
                sam2.end_session(sess_id)
            index.record_mask_event(
                event_id=sess_id,
                cam_id=cfg.cam_id,
                record=TrackMaskRecord(
                    track_id=tid,
                    frame_idx=0,
                    ts_ms=0,
                    class_label=label,
                    mask_rle=mask_rec.mask_rle,
                ),
            )
            overlay = frame_bgr.copy()
            if np.any(mask_bin):
                tint = np.zeros_like(overlay)
                tint[:, :] = (238, 211, 34)
                overlay[mask_bin] = cv2.addWeighted(
                    overlay[mask_bin], 0.45, tint[mask_bin], 0.55, 0
                )
            contours, _ = cv2.findContours(
                mask_bin.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)
            x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(
                overlay,
                f"SAM 2.1 Mask #{tid} {label} ({int(mask_bin.sum())} px)",
                (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            return {
                "event_id": sess_id,
                "track_id": tid,
                "label": label,
                "mask_area_px": int(mask_bin.sum()),
                "mask_tier_mb": gov.resident_mb_for("mask"),
                "vram_used_mb": probe.used_vram_mb(),
                "overlay_jpg_b64": _encode_jpg_b64(overlay),
            }

        @app.post("/api/demo/verify")
        def demo_verify(
            payload: Annotated[dict[str, Any] | None, Body()] = None,
        ) -> dict[str, Any]:
            assert stream_mgr is not None and sam2 is not None and vlm_worker is not None
            body = payload or {}
            raw_q = body.get("question")
            if raw_q is None:
                question = "Is an object visible in this clip?"
            elif isinstance(raw_q, str) and raw_q.strip():
                question = raw_q.strip()
            else:
                raise HTTPException(status_code=400, detail="question must be a non-empty string")
            frames = stream_mgr.latest_clip_frames(max_frames=4)
            if not frames:
                raise HTTPException(status_code=400, detail="No frames buffered yet")
            was_mask_resident = sam2.is_loaded and gov.resident_mb_for("mask") > 0
            eid = f"demo-vlm-{int(time.time() * 1000)}"
            t0 = time.perf_counter()
            try:
                out = vlm_worker.submit(eid, frames, question).result(timeout=90.0)
            except TimeoutError as exc:
                raise HTTPException(status_code=504, detail="VLM verification timed out") from exc
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "event_id": eid,
                "result": out.model_dump(),
                "latency_ms": lat_ms,
                "mask_was_resident_before": was_mask_resident,
                "mask_was_shed": was_mask_resident and (not sam2.is_loaded),
                "mask_tier_after_mb": gov.resident_mb_for("mask"),
                "frames_b64": [_encode_jpg_b64(f, quality=75) for f in frames],
            }

        stream_mgr.start()
        run_server(app, host=args.host, port=args.port)
    finally:
        if stream_mgr is not None:
            stream_mgr.stop()
        if "pipeline" in locals() and pipeline is not None:
            pipeline.close()
        if vlm_worker is not None:
            vlm_worker.stop()
        if sam2 is not None:
            sam2.unload()
        if grounder is not None:
            grounder.unload()
        if owl_runner is not None:
            owl_runner.close()
        if vision_encoder is not None and hasattr(vision_encoder, "unload"):
            vision_encoder.unload()
        if text_encoder is not None:
            text_encoder.unload()
        if index is not None:
            index.close()
        tmp_dir_obj.cleanup()


if __name__ == "__main__":
    main()
