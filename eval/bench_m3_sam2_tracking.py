"""Real RTX 5060 benchmark for SAM 2.1 Hiera-Tiny on DAVIS-2017 val & 1,800-frame soak."""

from __future__ import annotations

import argparse
import json
import struct
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ov_analytics.adapters import Sam2VideoTrackerAdapter
from ov_analytics.masks.rle import compute_j_and_f, decode_mask_rle
from ov_analytics.runtime import NvmlGpuProbe, VramBudgetGovernor
from ov_analytics.schemas import BoxPromptSpec, PromptSpec, VramBudgetConfig

DAVIS_2017_URL = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _read_png_index_mask(png_path: Path) -> np.ndarray:
    """Decode an 8-bit paletted/grayscale DAVIS PNG into exact object ID indices without PIL."""
    raw = png_path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Invalid PNG signature: {png_path}")

    pos = 8
    width = 0
    height = 0
    bit_depth = 0
    color_type = 0
    comp = 0
    filt = 0
    interlace = 0
    saw_ihdr = False
    idat_chunks: list[bytes] = []

    while pos < len(raw):
        if pos + 8 > len(raw):
            raise ValueError(f"Truncated PNG chunk header in {png_path}")
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        if pos + 12 + length > len(raw):
            raise ValueError(f"Truncated PNG chunk payload in {png_path}")
        ctype = raw[pos + 4 : pos + 8]
        cdata = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            if len(cdata) != 13:
                raise ValueError(f"Invalid IHDR length {len(cdata)} in {png_path}")
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", cdata
            )
            saw_ihdr = True
        elif ctype == b"IDAT":
            idat_chunks.append(cdata)
        elif ctype == b"IEND":
            break

    if not saw_ihdr or width <= 0 or height <= 0:
        raise ValueError(f"Invalid or missing PNG IHDR ({width}x{height}) in {png_path}")
    if bit_depth != 8 or color_type not in (0, 3) or comp != 0 or filt != 0 or interlace != 0:
        raise ValueError(
            "Unsupported DAVIS PNG format "
            f"(depth={bit_depth}, type={color_type}, comp={comp}, "
            f"filt={filt}, interlace={interlace}): {png_path}"
        )

    decompressed = zlib.decompress(b"".join(idat_chunks))
    stride = width + 1
    if len(decompressed) != height * stride:
        raise ValueError(
            f"Unexpected PNG scanline length {len(decompressed)} != {height * stride} in {png_path}"
        )
    out = np.zeros((height, width), dtype=np.uint8)
    prev_row = bytearray(width)

    for y in range(height):
        row_start = y * stride
        ftype = decompressed[row_start]
        scan = decompressed[row_start + 1 : row_start + stride]
        cur = bytearray(width)
        if ftype == 0:
            cur[:] = scan
        elif ftype == 1:
            for x in range(width):
                left = cur[x - 1] if x > 0 else 0
                cur[x] = (scan[x] + left) & 0xFF
        elif ftype == 2:
            for x in range(width):
                cur[x] = (scan[x] + prev_row[x]) & 0xFF
        elif ftype == 3:
            for x in range(width):
                left = cur[x - 1] if x > 0 else 0
                cur[x] = (scan[x] + ((left + prev_row[x]) >> 1)) & 0xFF
        elif ftype == 4:
            for x in range(width):
                left = cur[x - 1] if x > 0 else 0
                up = prev_row[x]
                up_left = prev_row[x - 1] if x > 0 else 0
                cur[x] = (scan[x] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter type {ftype} in {png_path}")
        out[y, :] = np.frombuffer(cur, dtype=np.uint8)
        prev_row = cur

    return out


def _ensure_davis_2017(davis_dir: Path) -> Path:
    root = davis_dir / "DAVIS"
    val_txt = root / "ImageSets" / "2017" / "val.txt"
    if val_txt.is_file():
        return root
    davis_dir.mkdir(parents=True, exist_ok=True)
    zip_path = davis_dir / "DAVIS-2017-trainval-480p.zip"
    if not zip_path.is_file():
        print(f"Downloading DAVIS-2017 480p archive to {zip_path}...")
        urllib.request.urlretrieve(DAVIS_2017_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(davis_dir)
    if not val_txt.is_file():
        raise FileNotFoundError(f"Expected {val_txt} after extracting {zip_path}")
    return root


def _bench_davis_2017_val(
    davis_root: Path,
    adapter: Sam2VideoTrackerAdapter,
    probe: NvmlGpuProbe,
) -> dict[str, Any]:
    val_txt = davis_root / "ImageSets" / "2017" / "val.txt"
    sequences = [line.strip() for line in val_txt.read_text().splitlines() if line.strip()]

    obj_j_means: list[float] = []
    obj_f_means: list[float] = []
    obj_jf_means: list[float] = []
    total_frames_eval = 0
    total_elapsed_sec = 0.0
    tracker_elapsed_sec = 0.0
    peak_torch_mb = 0.0
    peak_nvml_mb = probe.used_vram_mb()

    for seq in sequences:
        img_dir = davis_root / "JPEGImages" / "480p" / seq
        ann_dir = davis_root / "Annotations" / "480p" / seq
        img_files = sorted(img_dir.glob("*.jpg"))
        ann_files = sorted(ann_dir.glob("*.png"))
        assert len(img_files) == len(ann_files) and len(img_files) >= 3

        gt0 = _read_png_index_mask(ann_files[0])
        obj_ids = sorted(int(oid) for oid in np.unique(gt0) if int(oid) > 0)
        prompts: dict[int, PromptSpec] = {}
        for oid in obj_ids:
            obj_mask = gt0 == oid
            if not np.any(obj_mask):
                continue
            ys, xs = np.nonzero(obj_mask)
            prompts[oid] = BoxPromptSpec(
                xyxy=(
                    float(int(xs.min())),
                    float(int(ys.min())),
                    float(int(xs.max()) + 1),
                    float(int(ys.max()) + 1),
                ),
                label=f"{seq}_{oid}",
            )
        if not prompts:
            continue

        frame0 = cv2.imread(str(img_files[0]))
        assert frame0 is not None
        sid = f"davis:{seq}"
        t0 = time.perf_counter()
        t_trk = time.perf_counter()
        _ = adapter.start_session(sid, frame0, prompts, frame_idx=0, ts_ms=0)
        tracker_elapsed_sec += time.perf_counter() - t_trk
        peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())
        if adapter.last_peak_vram_mb is not None:
            peak_torch_mb = max(peak_torch_mb, adapter.last_peak_vram_mb)

        per_obj_j: dict[int, list[float]] = {oid: [] for oid in prompts}
        per_obj_f: dict[int, list[float]] = {oid: [] for oid in prompts}

        for fidx in range(1, len(img_files)):
            frame = cv2.imread(str(img_files[fidx]))
            assert frame is not None
            t_trk = time.perf_counter()
            recs = adapter.propagate_frame(sid, frame, frame_idx=fidx, ts_ms=fidx * 40)
            tracker_elapsed_sec += time.perf_counter() - t_trk
            peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())
            if adapter.last_peak_vram_mb is not None:
                peak_torch_mb = max(peak_torch_mb, adapter.last_peak_vram_mb)

            # Standard davis2017-evaluation excludes seed frame 0 and final frame T-1.
            if fidx == len(img_files) - 1:
                continue
            gt_idx = _read_png_index_mask(ann_files[fidx])
            for oid, rec in recs.items():
                pred_u8 = decode_mask_rle(rec.mask_rle)
                gt_u8 = (gt_idx == oid).astype(np.uint8)
                j_val, f_val, _ = compute_j_and_f(pred_u8, gt_u8)
                per_obj_j[oid].append(j_val)
                per_obj_f[oid].append(f_val)

        total_elapsed_sec += time.perf_counter() - t0
        total_frames_eval += len(img_files)
        adapter.end_session(sid)

        for oid in prompts:
            j_mean = float(np.mean(per_obj_j[oid]))
            f_mean = float(np.mean(per_obj_f[oid]))
            obj_j_means.append(j_mean)
            obj_f_means.append(f_mean)
            obj_jf_means.append(0.5 * (j_mean + f_mean))

    return {
        "dataset": "DAVIS-2017 val (480p, box prompt at frame 0, eval frames 1..T-2)",
        "sequences": len(sequences),
        "objects": len(obj_jf_means),
        "total_frames": total_frames_eval,
        "j_mean": round(float(np.mean(obj_j_means)), 4),
        "f_mean": round(float(np.mean(obj_f_means)), 4),
        "j_and_f_mean": round(float(np.mean(obj_jf_means)), 4),
        "fps": round(total_frames_eval / max(total_elapsed_sec, 1e-6), 2),
        "tracker_fps": round(total_frames_eval / max(tracker_elapsed_sec, 1e-6), 2),
        "peak_torch_vram_mb": round(peak_torch_mb, 1),
        "peak_nvml_vram_mb": int(peak_nvml_mb),
    }


def _bench_long_stream_soak(
    adapter: Sam2VideoTrackerAdapter,
    probe: NvmlGpuProbe,
    *,
    num_frames: int = 1800,
) -> dict[str, Any]:
    """Run a 1,800-frame synthetic moving target soak verifying O(1) bounded memory."""
    sid = "soak:1800"
    checkpoints = {100, 600, 1200, num_frames - 1}
    vram_trace: dict[str, dict[str, float | int]] = {}
    peak_torch_mb = 0.0
    peak_nvml_mb = probe.used_vram_mb()

    def _make_frame(idx: int) -> np.ndarray:
        frame = np.full((480, 640, 3), 24, dtype=np.uint8)
        cx = 80 + ((idx * 3) % 440)
        cy = 180 + int(60.0 * np.sin(idx * 0.05))
        frame[cy : cy + 90, cx : cx + 90] = (30, 40, 230)
        return frame

    t0 = time.perf_counter()
    tracker_elapsed_sec = 0.0
    f0 = _make_frame(0)
    t_trk = time.perf_counter()
    _ = adapter.start_session(
        sid,
        f0,
        {1: BoxPromptSpec(xyxy=(80.0, 180.0, 170.0, 270.0), label="target")},
        frame_idx=0,
        ts_ms=0,
    )
    tracker_elapsed_sec += time.perf_counter() - t_trk
    peak_nvml_mb = max(peak_nvml_mb, probe.used_vram_mb())
    if adapter.last_peak_vram_mb is not None:
        peak_torch_mb = max(peak_torch_mb, adapter.last_peak_vram_mb)

    for idx in range(1, num_frames):
        fr = _make_frame(idx)
        t_trk = time.perf_counter()
        _ = adapter.propagate_frame(sid, fr, frame_idx=idx, ts_ms=idx * 33)
        tracker_elapsed_sec += time.perf_counter() - t_trk
        nvml_now = probe.used_vram_mb()
        torch_now = adapter.last_peak_vram_mb or 0.0
        peak_nvml_mb = max(peak_nvml_mb, nvml_now)
        peak_torch_mb = max(peak_torch_mb, torch_now)
        if idx in checkpoints:
            vram_trace[str(idx)] = {
                "torch_peak_mb": round(torch_now, 1),
                "nvml_used_mb": int(nvml_now),
                "memory_slots": adapter.session_memory_len(sid),
            }

    elapsed_sec = time.perf_counter() - t0
    final_slots = adapter.session_memory_len(sid)
    adapter.end_session(sid)

    return {
        "num_frames": num_frames,
        "final_memory_slots": final_slots,
        "fps": round(num_frames / max(elapsed_sec, 1e-6), 2),
        "tracker_fps": round(num_frames / max(tracker_elapsed_sec, 1e-6), 2),
        "peak_torch_vram_mb": round(peak_torch_mb, 1),
        "peak_nvml_vram_mb": int(peak_nvml_mb),
        "vram_trace": vram_trace,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M3 SAM 2.1 RTX 5060 benchmarks.")
    parser.add_argument("--davis-dir", type=Path, default=Path("data/raw/davis2017"))
    parser.add_argument("--soak-frames", type=int, default=1800)
    args = parser.parse_args()

    davis_root = _ensure_davis_2017(args.davis_dir)
    probe = NvmlGpuProbe(device_index=0)
    governor = VramBudgetGovernor(VramBudgetConfig(), probe=probe)
    adapter = Sam2VideoTrackerAdapter(
        governor=governor,
        max_pinned_seed_frames=1,
        max_recent_frames=6,
        max_total_entries=8,
    )

    # Warm up weights & CUDA kernels before timed evaluation.
    warm_img = np.zeros((128, 128, 3), dtype=np.uint8)
    _ = adapter.start_session(
        "warmup",
        warm_img,
        {1: BoxPromptSpec(xyxy=(10.0, 10.0, 60.0, 60.0))},
        frame_idx=0,
        ts_ms=0,
    )
    adapter.end_session("warmup")

    davis_res = _bench_davis_2017_val(davis_root, adapter, probe)
    soak_res = _bench_long_stream_soak(adapter, probe, num_frames=args.soak_frames)
    adapter.unload()
    governor.evict_tier("mask")

    report = {
        "model_id": adapter.model_id,
        "memory_policy": {
            "max_pinned_seed_frames": 1,
            "max_recent_frames": 6,
            "max_total_entries": 8,
        },
        "hardware": {
            "gpu_total_vram_mb": probe.total_vram_mb(),
            "hard_ceiling_mb": governor.config.hard_ceiling_mb,
        },
        "davis2017_val": davis_res,
        "long_stream_soak": soak_res,
    }
    out_path = Path("docs/benchmarks/m3_sam2_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
