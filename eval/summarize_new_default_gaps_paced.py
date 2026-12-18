"""Median-of-runs summary of the paced default-vs-classic runs (STATUS 2.17).

Reads `docs/benchmarks/new_default_gaps_paced_<arm>_<mode>_run<N>.json` and writes
`docs/benchmarks/new_default_gaps_paced_summary.json`: per mode and arm the individual runs and
the median of each metric, with the `gpu_idle` validity of every run.

    PYTHONPATH=src:. python -m eval.summarize_new_default_gaps_paced
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

BENCH = Path(__file__).resolve().parents[1] / "docs" / "benchmarks"
MODES = ("sync_b1", "async_b1")
ARMS = ("classic", "default")
METRICS = {
    "frames_processed": lambda r: r["aggregate"]["frames_processed"],
    "frames_dropped": lambda r: r["aggregate"]["frames_dropped"],
    "fresh_detection_hz": lambda r: r["aggregate"]["fresh_detection_hz_all_streams"],
    "detection_age_ms_p50": lambda r: r["aggregate"]["detection_age_ms_p50"],
    "detection_age_ms_p95": lambda r: r["aggregate"]["detection_age_ms_p95"],
    "ground_call_ms_p50": lambda r: r["adapter_call_ms"]["p50"],
    "ground_call_ms_p95": lambda r: r["adapter_call_ms"]["p95"],
    "ground_calls": lambda r: r["adapter_call_ms"]["calls"],
    "box_recall_realtime": lambda r: r["aggregate"]["box_recall_realtime"],
    "vram_peak_mb": lambda r: r["nvml_vram_mb"]["peak_during_run"],
    "vram_after_load_mb": lambda r: r["nvml_vram_mb"]["after_load_and_warmup"],
    "mean_batch_size": lambda r: r["batcher"]["mean_batch_size"],
}


def main() -> None:
    out: dict[str, Any] = {"modes": {}}
    for mode in MODES:
        out["modes"][mode] = {}
        for arm in ARMS:
            runs = []
            for path in sorted(BENCH.glob(f"new_default_gaps_paced_{arm}_{mode}_run*.json")):
                report = json.loads(path.read_text(encoding="utf-8"))
                run = report["runs"][mode]
                runs.append(
                    {
                        "file": path.name,
                        "git": report["git"],
                        "gpu_idle_valid": run["gpu_idle"]["valid"],
                        "loadavg_1min_before_run": run["loadavg_1min_before_run"],
                        **{name: fn(run) for name, fn in METRICS.items()},
                    }
                )
            out["modes"][mode][arm] = {
                "runs": runs,
                "median": {
                    name: round(statistics.median(r[name] for r in runs), 3) for name in METRICS
                },
                "all_runs_gpu_idle": all(r["gpu_idle_valid"] for r in runs),
            }
    target = BENCH / "new_default_gaps_paced_summary.json"
    target.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for mode in MODES:
        print(mode)
        for arm in ARMS:
            m = out["modes"][mode][arm]
            print(" ", arm, "idle", m["all_runs_gpu_idle"], json.dumps(m["median"]))
            for r in m["runs"]:
                print("     ", {k: v for k, v in r.items() if k not in ("git", "file")})


if __name__ == "__main__":
    main()
