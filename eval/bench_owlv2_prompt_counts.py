"""Device memory and latency of OWLv2 grounding when the number of prompts changes between calls.

Each measurement is a fresh process running either this checkout or `owlv2.py` as it was at a given
revision, alternated. It first grounds with 15 prompts, then adds prompt counts 14 down to 9 and
records how much device memory is in use after each, then times calls that cycle through all seven
counts.

    PYTHONPATH=src:. python -m eval.bench_owlv2_prompt_counts --out <new.json>
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from eval import davis_quality_common as common
from ov_analytics.adapters import owlv2

ENGINE = "owlv2_vision_fp16.engine"
THRESHOLD = 0.18
COUNTS = tuple(range(15, 8, -1))


def _child(revision: str, cycles: int) -> None:
    runner = owlv2.open_owlv2_vision_runner(common.MODELS_DIR / ENGINE)
    module: Any = owlv2 if revision == "checkout" else common.owlv2_module_at(revision)
    adapter = module.Owlv2Adapter(vision_runner=runner)
    adapter.load()
    probe = owlv2.CudaProbe()
    vocabulary = tuple(common.load_queries()["index_vocabulary"])
    frame = common.load_sequence("cows").read_frame(0)

    def ground(count: int) -> None:
        adapter.ground(frame, vocabulary[:count], score_threshold=THRESHOLD)

    for _ in range(10):
        ground(COUNTS[0])
    probe.synchronize()
    before = probe.used_device_memory_mb()
    added: dict[str, float] = {}
    for seen, count in enumerate(COUNTS[1:], start=2):
        ground(count)
        probe.synchronize()
        added[str(seen)] = round(probe.used_device_memory_mb() - before, 1)

    times: list[float] = []
    for _ in range(cycles):
        for count in COUNTS:
            t0 = time.perf_counter()
            ground(count)
            times.append((time.perf_counter() - t0) * 1e3)
    arr = np.asarray(times)
    result = {
        "device_mib_added_after_n_counts": added,
        "round_robin_over_7_counts": {
            "calls": len(times),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "mean_ms": round(float(arr.mean()), 2),
        },
    }
    print("RESULT " + json.dumps(result), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--child")
    parser.add_argument("--base", default="7328b69")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cycles", type=int, default=30)
    args = parser.parse_args()
    if args.child:
        _child(args.child, args.cycles)
        return
    if args.out is None or args.out.exists():
        parser.error("--out must name a file that does not exist yet")

    arms = (args.base, "checkout")
    runs: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms}
    for repeat in range(args.repeats):
        for arm in arms:
            command = [sys.executable, "-m", "eval.bench_owlv2_prompt_counts", "--child", arm]
            done = subprocess.run(
                [*command, "--cycles", str(args.cycles)],
                capture_output=True,
                text=True,
                timeout=900,
                check=False,
            )
            lines = [ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")]
            if not lines:
                raise RuntimeError(f"{arm} produced no result:\n{done.stderr[-2000:]}")
            runs[arm].append(json.loads(lines[-1].removeprefix("RESULT ")))
            print(f"repeat {repeat} {arm}: {json.dumps(runs[arm][-1])}", flush=True)

    summary = {
        arm: {
            "device_mib_added_after_7_counts": statistics.median(
                r["device_mib_added_after_n_counts"]["7"] for r in results
            ),
            **{
                key: statistics.median(r["round_robin_over_7_counts"][key] for r in results)
                for key in ("p50_ms", "p95_ms", "mean_ms")
            },
        }
        for arm, results in runs.items()
    }
    common.write_artifact(
        args.out,
        {
            "benchmark": "OWLv2 grounding with a changing number of prompts",
            "provenance": common.provenance(),
            "protocol": {
                "engine": ENGINE,
                "prompt_counts": list(COUNTS),
                "cycles": args.cycles,
                "base_revision": args.base,
                "summary": "median over repeats, each a fresh process, arms alternated",
            },
            "summary": summary,
            "runs": runs,
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
