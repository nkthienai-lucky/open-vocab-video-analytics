"""CPU latency and paced-stream throughput of the CPU edge arms.

`latency` times `ground()` for several arms interleaved frame by frame on preloaded DAVIS dev
frames. `paced` feeds dev frames at 30 fps through `HotPathPipeline` with async grounding and async
SigLIP 2 embedding on OpenVINO and counts the detector results that reach the tracker. Both refuse
to start on a busy machine. An arm may carry its own thread count as `name@4`.

    PYTHONPATH=src:. python -m eval.bench_cpu_edge_speed latency \
        --arms owlvit768_shipped owlvit768_shipped@4 --out <new.json>
    PYTHONPATH=src:. python -m eval.bench_cpu_edge_speed paced --arms owlvit768_shipped --out <new>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from cv_edge_sdk.ingest.protocol import VideoFrame

from eval import cpu_edge_arms as arms
from eval import davis_quality_common as common
from ov_analytics.adapters.siglip2 import Siglip2Encoder
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline import hot_path
from ov_analytics.runtime import Siglip2EdgeVisionEncoder
from ov_analytics.schemas import MotionGateConfig, PipelineConfig

SPLIT = common.SPLIT_PATH.with_name("split_recall.json")


def _parse_arm(spec: str) -> tuple[str, str, int]:
    name, _, threads = spec.partition("@")
    return spec, name, int(threads) if threads else arms.THREADS


def _cpu_name() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def _require_idle(max_load: float) -> float:
    """Wait up to five minutes for the 1-minute load average to drop below `max_load`."""
    deadline = time.monotonic() + 300
    while (load := os.getloadavg()[0]) > max_load:
        if time.monotonic() > deadline:
            raise RuntimeError(f"load average is {load:.2f}; a timing run needs an idle machine")
        time.sleep(10)
    return load


def _dev_frames(count: int, *, spread: bool) -> list[np.ndarray]:
    index: list[tuple[common.DavisSequence, int]] = []
    for name in sorted(common.load_split(SPLIT)["dev"]):
        sequence = common.load_sequence(name)
        index.extend((sequence, i) for i in range(len(sequence.frame_paths)))
    if spread:
        picks = np.linspace(0, len(index) - 1, count).round().astype(int)
    else:
        picks = np.arange(count) % len(index)
    return [index[i][0].read_frame(index[i][1]) for i in picks]


def latency(args: argparse.Namespace) -> None:
    specs = [_parse_arm(s) for s in args.arms]
    vocabulary = tuple(common.load_queries()["index_vocabulary"])
    frames = _dev_frames(args.frames, spread=True)
    built: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    for spec, name, threads in specs:
        arm = arms.get_arm(name)
        built[spec] = arm.build(threads)
        meta[spec] = {
            "description": arm.description,
            "model_fingerprint": arm.fingerprint(),
            "inference_threads": threads,
        }
        for _ in range(8):
            built[spec].ground(frames[0], vocabulary, score_threshold=0.10)

    load_before = _require_idle(args.max_load)
    runs: dict[str, list[dict[str, float]]] = {spec: [] for spec, _, _ in specs}
    order = [spec for spec, _, _ in specs]
    for repeat in range(args.repeats):
        times: dict[str, list[float]] = {spec: [] for spec in order}
        for i, frame in enumerate(frames):
            shift = (i + repeat) % len(order)
            for spec in order[shift:] + order[:shift]:
                t0 = time.perf_counter()
                built[spec].ground(frame, vocabulary, score_threshold=0.10)
                times[spec].append((time.perf_counter() - t0) * 1e3)
        for spec, samples in times.items():
            arr = np.asarray(samples)
            row = {
                "p50_ms": round(float(np.percentile(arr, 50)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "mean_ms": round(float(arr.mean()), 2),
            }
            runs[spec].append(row)
            print(f"repeat {repeat} {spec}: {json.dumps(row)}", flush=True)

    summary: dict[str, Any] = {}
    for spec, rows in runs.items():
        p50 = statistics.median(r["p50_ms"] for r in rows)
        summary[spec] = {
            **meta[spec],
            "p50_ms": p50,
            "p95_ms": statistics.median(r["p95_ms"] for r in rows),
            "mean_ms": statistics.median(r["mean_ms"] for r in rows),
            "detections_per_second_back_to_back": round(
                1000.0 / statistics.median(r["mean_ms"] for r in rows), 2
            ),
            "lag_frames_at_30fps": math.ceil(p50 * 30 / 1000),
            "repeats": rows,
        }
    report = {
        "benchmark": "CPU edge detector latency, ground() interleaved",
        "provenance": common.provenance(SPLIT),
        "environment": {
            "cpu": _cpu_name(),
            "logical_cpus": os.cpu_count(),
            "platform": platform.platform(),
            "load_average_before": round(load_before, 2),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "protocol": {
            "frames": f"{args.frames} frames spread evenly over the 50 dev videos, preloaded",
            "prompts": list(vocabulary),
            "timed": "ground(): preprocessing, inference, postprocessing, NMS; text cached",
            "openvino": "LATENCY hint, hyper-threading off, inference_threads per arm",
            "cv2_threads": 1,
            "interleaving": "every frame goes through every arm, in rotating order",
            "repeats": args.repeats,
            "summary": "median over repeats",
        },
        "arms": summary,
    }
    common.write_artifact(args.out, report)


def _paced_once(
    grounder: Any,
    encoder: Any,
    frames: list[np.ndarray],
    vocabulary: tuple[str, ...],
    *,
    fps: float,
    motion_gate: bool,
) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if not motion_gate:
        overrides["motion_gate"] = MotionGateConfig(enabled=False)
    config = PipelineConfig.for_cpu_edge("cpu-edge-paced", **overrides)
    applied = 0
    ages: list[int] = []
    frame_ms: list[float] = []
    lateness_ms: list[float] = []
    with common.scratch_dir() as tmp:
        index = SemanticVideoIndex(Path(tmp) / "index.sqlite3", max_entries=5000)
        pipeline = hot_path.HotPathPipeline(
            config,
            grounder=grounder,
            encoder=encoder,
            index=index,
            tracker_backend="rust",
            publish_jpeg=False,
        )
        try:
            start = time.perf_counter()
            for i, image in enumerate(frames):
                due = start + i / fps
                wait = due - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                t0 = time.perf_counter()
                lateness_ms.append(max(0.0, (t0 - due) * 1e3))
                result = pipeline.process_frame(
                    VideoFrame(
                        frame_idx=i,
                        ts_ms=int(i * 1000 / fps),
                        frame_bgr=image,
                        cam_id="cpu-edge-paced",
                    ),
                    vocabulary,
                )
                frame_ms.append((time.perf_counter() - t0) * 1e3)
                if result.ran_grounder and result.detection_frame_idx is not None:
                    applied += 1
                    ages.append(i - result.detection_frame_idx)
            wall = max(time.perf_counter() - start, len(frames) / fps)
            drained = pipeline.drain_async(timeout_sec=30.0)
            embed_stats = pipeline.async_embed_stats()
        finally:
            pipeline.close()
            index.close()
    age = np.asarray(ages) if ages else np.asarray([0])
    return {
        "frames": len(frames),
        "wall_seconds": round(wall, 2),
        "stream_fps_processed": round(len(frames) / wall, 2),
        "detector_results_applied": applied,
        "detections_per_second": round(applied / wall, 2),
        "detection_age_frames_p50": float(np.percentile(age, 50)),
        "detection_age_frames_p95": float(np.percentile(age, 95)),
        "frame_compute_ms_p50": round(float(np.percentile(frame_ms, 50)), 2),
        "frame_compute_ms_p95": round(float(np.percentile(frame_ms, 95)), 2),
        "frame_lateness_ms_p95": round(float(np.percentile(lateness_ms, 95)), 2),
        "embeddings_indexed": int(embed_stats.get("indexed_total", 0)),
        "embed_jobs_dropped": int(embed_stats.get("dropped", 0)),
        "embed_queue_drained": bool(drained),
    }


def paced(args: argparse.Namespace) -> None:
    specs = [_parse_arm(s) for s in args.arms]
    comparison = json.loads(args.score_maps.read_text()) if args.score_maps else None
    vocabulary = tuple(common.load_queries()["index_vocabulary"])
    frames = _dev_frames(int(args.seconds * args.fps), spread=False)
    text_encoder = Siglip2Encoder(device="cpu", batch_size=8, estimated_vram_mb=0)
    text_encoder.load()
    encoder = Siglip2EdgeVisionEncoder(
        common.MODELS_DIR / "siglip2_vision.onnx",
        backend="openvino_cpu",
        require_cuda=False,
        batch_size=8,
        verify_sha256=True,
        strict_meta=True,
        text_encoder=text_encoder,
        estimated_vram_mb=0,
    )
    encoder.load()
    encoder.encode_crops([frames[0][:224, :224]])

    built: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    for spec, name, threads in specs:
        arm = arms.get_arm(name)
        grounder = arm.build(threads)
        anchors = None
        if comparison is not None and name in comparison["arms"]:
            anchors = comparison["arms"][name]["score_map"]
        if anchors is not None:
            grounder = arms.Mapped(grounder, anchors)
        for _ in range(5):
            grounder.ground(frames[0], vocabulary, score_threshold=0.18)
        built[spec] = grounder
        meta[spec] = {
            "description": arm.description,
            "model_fingerprint": arm.fingerprint(),
            "inference_threads": threads,
            "score_map": anchors,
        }

    load_before = _require_idle(args.max_load)
    runs: dict[str, list[dict[str, Any]]] = {spec: [] for spec, _, _ in specs}
    order = [spec for spec, _, _ in specs]
    for repeat in range(args.repeats):
        shift = repeat % len(order)
        for spec in order[shift:] + order[:shift]:
            time.sleep(5)
            row = _paced_once(
                built[spec],
                encoder,
                frames,
                vocabulary,
                fps=args.fps,
                motion_gate=args.motion_gate,
            )
            runs[spec].append(row)
            print(f"repeat {repeat} {spec}: {json.dumps(row)}", flush=True)

    report = {
        "benchmark": "CPU edge paced stream through HotPathPipeline",
        "provenance": common.provenance(SPLIT),
        "environment": {
            "cpu": _cpu_name(),
            "logical_cpus": os.cpu_count(),
            "platform": platform.platform(),
            "load_average_before": round(load_before, 2),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "protocol": {
            "frames": f"dev videos in name order, concatenated, {len(frames)} frames, preloaded",
            "offered_fps": args.fps,
            "pipeline": "PipelineConfig.for_cpu_edge, rust tracker",
            "motion_gate": "as in the profile" if args.motion_gate else "disabled (capacity)",
            "embedding": "async, SigLIP 2 vision on OpenVINO CPU FP32",
            "prompts": list(vocabulary),
            "detections_per_second": "detector results applied to the tracker / wall seconds",
            "repeats": args.repeats,
            "summary": "median over repeats",
        },
        "arms": {
            spec: {
                **meta[spec],
                **{
                    key: statistics.median(r[key] for r in rows)
                    for key in (
                        "stream_fps_processed",
                        "detections_per_second",
                        "detection_age_frames_p50",
                        "detection_age_frames_p95",
                        "frame_compute_ms_p50",
                        "frame_compute_ms_p95",
                    )
                },
                "repeats": rows,
            }
            for spec, rows in runs.items()
        },
    }
    common.write_artifact(args.out, report)


def main() -> None:
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(required=True)
    for name, fn in (("latency", latency), ("paced", paced)):
        p = sub.add_parser(name)
        p.add_argument("--arms", nargs="+", required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--repeats", type=int, default=3)
        p.add_argument("--max-load", type=float, default=1.0)
        p.set_defaults(fn=fn)
        if name == "latency":
            p.add_argument("--frames", type=int, default=200)
        else:
            p.add_argument("--seconds", type=float, default=60.0)
            p.add_argument("--fps", type=float, default=30.0)
            p.add_argument("--motion-gate", action="store_true")
            p.add_argument(
                "--score-maps", type=Path, default=None, help="dev comparison artifact to map by"
            )
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")
    args.fn(args)


if __name__ == "__main__":
    main()
