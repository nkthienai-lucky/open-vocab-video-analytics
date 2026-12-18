"""Cost of the first use of vocabulary competition: encoding the distractor pool.

Every scenario runs in a fresh process, so nothing is warm that should not be. A process loads
OWLv2 (PyTorch BF16, or the TensorRT FP16 engine of the demo), then grounds the same DAVIS frame
several times with an optional pool encoding in the first call. `_ensure_distractors` and
`_distractor_inputs` are timed where they run, to show *where* the cost lands: inside the first
`ground()` call, under the adapter lock, after the model is loaded and before any frame result.
`pipeline` scenarios run `HotPathPipeline` on the first frames of a DAVIS sequence (synchronous
grounding, constant encoder) and report the latency of the first `process_frame` and the wall time
and frame at which the first track is emitted, for the classic profile and the new default.
Cold = an empty `OV_ANALYTICS_CACHE_DIR`; warm = the cache a previous cold process wrote.
nvidia-smi is read before and after the whole run and the run refuses to start on a busy GPU.

    PYTHONPATH=src:. python -m eval.bench_vocab_competition_coldstart --out <new.json>
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from eval import davis_quality_common as common

FRAME_SEQUENCE = "bike-packing"
ENGINE = "owlv2_vision_fp16.engine"


def vocabulary(size: int) -> tuple[str, ...]:
    if size == 15:
        return tuple(common.load_queries()["index_vocabulary"])
    from ov_analytics.adapters import vocab_competition as vc

    names = vc.load_pool("full").names
    step = len(names) // size
    return tuple(f"a {names[i * step]}" for i in range(size))


def _gpu() -> dict[str, int]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split(",")
    return {"utilization_pct": int(out[0]), "memory_used_mib": int(out[1])}


def child_ground(path: str, vocab_size: int, competition: bool) -> dict[str, Any]:
    prompts = vocabulary(vocab_size)
    kwargs: dict[str, Any] = {"engine": ENGINE} if path == "trt" else {}
    adapter = common.owlv2_grounder(device="cuda:0", **kwargs)
    t0 = time.perf_counter()
    adapter.load()
    load_ms = (time.perf_counter() - t0) * 1e3
    timings: dict[str, float] = {}
    if competition:
        adapter.enable_vocab_competition()
        for name in ("_ensure_distractors", "_distractor_inputs"):
            original = getattr(adapter, name)

            def timed(*a: Any, _o: Any = original, _n: str = name, **k: Any) -> Any:
                start = time.perf_counter()
                try:
                    return _o(*a, **k)
                finally:
                    timings.setdefault(_n, (time.perf_counter() - start) * 1e3)

            setattr(adapter, name, timed)
    frame = common.load_sequence(FRAME_SEQUENCE).read_frame(0)
    calls = []
    for _ in range(6):
        start = time.perf_counter()
        adapter.ground(frame, prompts, score_threshold=0.18)
        calls.append((time.perf_counter() - start) * 1e3)
    return {"load_ms": load_ms, "ground_ms": calls, "inner_first_call_ms": timings}


class _Encoder:
    estimated_vram_mb = 0
    dim = 768

    def encode_crops(self, crops: Any) -> Any:
        import numpy as np

        out = np.zeros((len(crops), 768), dtype=np.float32)
        out[:, 0] = 1.0
        return out


def child_pipeline(profile: str) -> dict[str, Any]:
    from cv_edge_sdk.ingest.protocol import VideoFrame

    from ov_analytics.index.semantic_store import SemanticVideoIndex
    from ov_analytics.pipeline import hot_path

    prompts = vocabulary(15)
    adapter = common.owlv2_grounder(device="cuda:0", engine=ENGINE)
    adapter.load()
    seq = common.load_sequence(FRAME_SEQUENCE)
    config = common.build_pipeline_config(
        FRAME_SEQUENCE,
        lag=0,
        pipeline_overrides={"enable_reid_recovery": False},
        tracker_overrides={},
        profile=profile,
    )
    frame_ms: list[float] = []
    first_track: dict[str, Any] = {}
    with common.scratch_dir() as tmp:
        index = SemanticVideoIndex(Path(tmp) / "index.sqlite3", max_entries=None)
        try:
            start = time.perf_counter()
            with hot_path.HotPathPipeline(
                config,
                grounder=adapter,
                encoder=_Encoder(),
                index=index,
                tracker_backend="rust",
                publish_jpeg=False,
            ) as pipeline:
                for i in range(40):
                    image = seq.read_frame(i)
                    t = time.perf_counter()
                    result = pipeline.process_frame(
                        VideoFrame(
                            frame_idx=i, ts_ms=int(i * 1000 / 24), frame_bgr=image, cam_id="c"
                        ),
                        prompts,
                    )
                    frame_ms.append((time.perf_counter() - t) * 1e3)
                    if result.tracks and not first_track:
                        first_track = {
                            "frame": i,
                            "wall_ms_since_first_frame_started": (time.perf_counter() - start)
                            * 1e3,
                        }
        finally:
            index.close()
    return {"process_frame_ms_first_5": frame_ms[:5], "first_track": first_track}


def run_child(args: list[str], cache_dir: str) -> dict[str, Any]:
    env = {**os.environ, "OV_ANALYTICS_CACHE_DIR": cache_dir}
    proc = subprocess.run(
        [sys.executable, "-m", "eval.bench_vocab_competition_coldstart", "_child", *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    parsed: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", nargs="?", default="run", choices=("run", "_child"))
    parser.add_argument("rest", nargs="*")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.mode == "_child":
        kind = args.rest[0]
        if kind == "ground":
            result = child_ground(args.rest[1], int(args.rest[2]), args.rest[3] == "on")
        else:
            result = child_pipeline(args.rest[1])
        print(json.dumps(result))
        return
    if args.out is None or args.out.exists():
        parser.error("--out is required and must not exist")
    before = _gpu()
    if before["utilization_pct"] > 5 or before["memory_used_mib"] > 1200:
        parser.error(f"GPU is not idle: {before}")

    scenarios: dict[str, Any] = {}
    for path in ("pytorch", "trt"):
        for vocab in (15, 64):
            for label, competition, cache in (
                ("competition_off", "off", None),
                ("competition_on_cold_cache", "on", "cold"),
                ("competition_on_warm_cache", "on", "warm"),
            ):
                runs = []
                for _ in range(args.repeats):
                    with tempfile.TemporaryDirectory() as tmp:
                        if cache == "warm":  # a cold process writes the cache first
                            run_child(["ground", path, str(vocab), "on"], tmp)
                        r = run_child(["ground", path, str(vocab), competition], tmp)
                        r["cache_files_after"] = len(list(Path(tmp).rglob("*.npy")))
                    runs.append(r)
                    print(path, vocab, label, round(r["ground_ms"][0]), "ms first call", flush=True)
                scenarios[f"{path}/{vocab}_prompts/{label}"] = {
                    "first_ground_ms_median": round(
                        statistics.median(r["ground_ms"][0] for r in runs), 1
                    ),
                    "second_ground_ms_median": round(
                        statistics.median(r["ground_ms"][1] for r in runs), 1
                    ),
                    "steady_ground_ms_median": round(
                        statistics.median(statistics.median(r["ground_ms"][2:]) for r in runs), 1
                    ),
                    "load_ms_median": round(statistics.median(r["load_ms"] for r in runs), 1),
                    "runs": runs,
                }
    pipeline: dict[str, Any] = {}
    for label, profile, cache in (
        ("classic", "classic", None),
        ("new_default_cold_cache", "default", "cold"),
        ("new_default_warm_cache", "default", "warm"),
    ):
        runs = []
        for _ in range(args.repeats):
            with tempfile.TemporaryDirectory() as tmp:
                if cache == "warm":
                    run_child(["pipeline", "default"], tmp)
                runs.append(run_child(["pipeline", profile], tmp))
        pipeline[label] = {
            "first_process_frame_ms_median": round(
                statistics.median(r["process_frame_ms_first_5"][0] for r in runs), 1
            ),
            "second_process_frame_ms_median": round(
                statistics.median(r["process_frame_ms_first_5"][1] for r in runs), 1
            ),
            "first_track_frame": [r["first_track"].get("frame") for r in runs],
            "first_track_wall_ms": [
                round(r["first_track"].get("wall_ms_since_first_frame_started", -1), 1)
                for r in runs
            ],
            "runs": runs,
        }
        print("pipeline", label, pipeline[label]["first_process_frame_ms_median"], flush=True)
    report = {
        "benchmark": "first use of vocabulary competition: encoding the distractor pool",
        "provenance": common.provenance(),
        "gpu_before": before,
        "gpu_after": _gpu(),
        "protocol": {
            "process": "a fresh process per run, 6 ground() calls on one 854x480 frame, repeats "
            f"{args.repeats}, median",
            "paths": {"pytorch": "Owlv2Adapter PyTorch BF16", "trt": ENGINE},
            "vocabularies": "15 = DAVIS index vocabulary; 64 = every 19th pool name, articled",
            "cold": "empty OV_ANALYTICS_CACHE_DIR; warm: a previous process wrote the cache",
            "pipeline": "HotPathPipeline, synchronous grounding, constant encoder, TensorRT, "
            "first 40 frames of bike-packing",
        },
        "ground": scenarios,
        "pipeline": pipeline,
    }
    common.write_artifact(args.out, report)
    print(
        json.dumps(
            {k: {m: v[m] for m in v if m.endswith("median")} for k, v in scenarios.items()},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
