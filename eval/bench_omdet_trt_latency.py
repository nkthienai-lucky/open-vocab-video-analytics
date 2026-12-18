"""Interleaved `ground()` latency, and device memory, of OmDet-Turbo on TensorRT against OWLv2.

Both detectors get every dev frame of `split_recall.json` (3362) in each repeat, one after the
other on the same frame with the order alternating frame by frame, 15 prompts, pipeline threshold.
JPEG decoding is outside the timed region. The GPU must be otherwise idle: it is sampled with
`nvidia-smi` before and after every repeat and the artifact says whether it was (a run on a busy
GPU is still written, marked `gpu_idle: false`, and is not valid evidence for latency).

    PYTHONPATH=src:. data/venv-bakeoff/bin/python -m eval.bench_omdet_trt_latency --out <new.json>
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eval import davis_quality_common as common
from ov_analytics.adapters.omdet_trt import OmdetTurboTrtGrounder
from ov_analytics.adapters.owlv2 import CudaProbe, Owlv2Adapter, open_owlv2_vision_runner

SPLIT = common.SPLIT_PATH.with_name("split_recall.json")
OWLV2_ENGINE = "owlv2_vision_fp16.engine"


def gpu_state(samples: int = 5) -> dict[str, Any]:
    """Utilisation samples and compute processes other than this one."""
    util: list[int] = []
    # nvidia-smi reports utilisation over the last interval, so the first reading after this
    # process's own work would count that work; let it pass before sampling.
    time.sleep(1.5)
    for _ in range(samples):
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split(",")
        util.append(int(out[0]))
        mem = int(out[1])
        time.sleep(1.0)
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    others = [p for p in apps if p.isdigit() and int(p) != os.getpid()]
    return {
        "utilization_samples": util,
        "memory_used_mib": mem,
        "other_compute_processes": len(others),
        "idle": max(util) <= 5 and not others,
        "loadavg_1min": round(os.getloadavg()[0], 2),
    }


def percentile_summary(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(arr.mean()), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=None, help="slice for a timing check")
    parser.add_argument("--threshold", type=float, default=0.18)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")

    cv2.setNumThreads(1)
    vocabulary = list(common.load_queries()["index_vocabulary"])
    paths = [
        (name, p)
        for name in sorted(common.load_split(SPLIT)["dev"])
        for p in common.load_sequence(name).frame_paths
    ]
    if args.max_frames is not None:
        paths = paths[:: max(1, len(paths) // args.max_frames)][: args.max_frames]

    probe = CudaProbe()
    used_before = probe.used_device_memory_mb()
    owl = Owlv2Adapter(vision_runner=open_owlv2_vision_runner(common.MODELS_DIR / OWLV2_ENGINE))
    owl.load()
    omd = OmdetTurboTrtGrounder()
    omd.load()
    arms: dict[str, Any] = {"owlv2_trt_default": owl, "omdet_turbo_trt": omd}
    order = list(arms)
    warm = cv2.imread(str(paths[0][1]))
    for adapter in arms.values():
        for _ in range(10):
            adapter.ground(warm, vocabulary, score_threshold=args.threshold)

    used_loaded = probe.used_device_memory_mb()
    states: list[dict[str, Any]] = [gpu_state()]
    runs: dict[str, list[dict[str, float]]] = {name: [] for name in order}
    t_start = time.perf_counter()
    for repeat in range(args.repeats):
        times: dict[str, list[float]] = {name: [] for name in order}
        for idx, (_name, path) in enumerate(paths):
            frame = cv2.imread(str(path))
            for name in order[(idx + repeat) % 2 :] + order[: (idx + repeat) % 2]:
                t0 = time.perf_counter()
                arms[name].ground(frame, vocabulary, score_threshold=args.threshold)
                times[name].append((time.perf_counter() - t0) * 1e3)
        for name in order:
            runs[name].append(percentile_summary(times[name]))
            print(f"repeat {repeat} {name}: {runs[name][-1]}", flush=True)
        states.append(gpu_state(3))

    summary = {
        name: {
            key: round(statistics.median(r[key] for r in results), 3)
            for key in ("p50_ms", "p95_ms", "mean_ms")
        }
        for name, results in runs.items()
    }
    report = {
        "benchmark": "ground() latency, OmDet-Turbo TensorRT against OWLv2 TensorRT, interleaved",
        "provenance": common.provenance(SPLIT),
        "engine": {
            "omdet": omd.engine_path.name,
            "omdet_sha256": common._file_digest(omd.engine_path),
            "owlv2": OWLV2_ENGINE,
            "owlv2_sha256": common._file_digest(common.MODELS_DIR / OWLV2_ENGINE),
        },
        "protocol": {
            "frames": len(paths),
            "videos": "dev of split_recall.json, all frames"
            if args.max_frames is None
            else "slice",
            "prompts": len(vocabulary),
            "score_threshold": args.threshold,
            "repeats": args.repeats,
            "summary": "median over repeats of the per-repeat percentile",
            "jpeg_decode": "outside the timed region",
        },
        "gpu_idle": all(s["idle"] for s in states),
        "gpu_states": states,
        "device_memory_used_mib": {
            "before_load": round(used_before),
            "after_load_and_warmup": round(used_loaded),
        },
        "wall_seconds": round(time.perf_counter() - t_start, 1),
        "summary": summary,
        "runs": runs,
    }
    common.write_artifact(args.out, report)
    print(json.dumps({"gpu_idle": report["gpu_idle"], "summary": summary}, indent=2))
    owl.unload()
    omd.unload()


if __name__ == "__main__":
    main()
