"""Paired before/after comparison of two DAVIS quality artifacts.

Prints `after - before` for every metric with a 95% bootstrap CI that resamples the same videos in
both runs. Refuses to compare artifacts from different splits or query sets.

    PYTHONPATH=src:. python -m eval.compare_davis_quality before.json after.json
    PYTHONPATH=src:. python -m eval.compare_davis_quality dev.json dev.json \
        --before-variant default --after-variant top3
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ov_analytics.eval_metrics.bootstrap import paired_cluster_bootstrap_ci
from ov_analytics.eval_metrics.moment_retrieval import POSITIVE_METRICS
from ov_analytics.eval_metrics.tracking_eval import TRACKING_METRICS, TrackingCounts


def _deltas(
    before: Mapping[str, tuple[str, Any]],
    after: Mapping[str, tuple[str, Any]],
    metrics: Mapping[str, Callable[[Sequence[Any]], float]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, stat in metrics.items():
        b = stat([before[k][1] for k in sorted(before)])
        a = stat([after[k][1] for k in sorted(after)])
        ci = paired_cluster_bootstrap_ci(before, after, stat)
        out[name] = {
            "before": round(b, 4),
            "after": round(a, 4),
            "delta": round(a - b, 4),
            "delta_ci95": None if ci is None else [round(ci[0], 4), round(ci[1], 4)],
        }
    return out


def compare(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    before_variant: str,
    after_variant: str,
) -> dict[str, Any]:
    for key in ("benchmark", "split"):
        if before[key] != after[key]:
            raise ValueError(f"artifacts differ in {key}: {before[key]!r} vs {after[key]!r}")
    for key in ("split_sha256", "queries_sha256"):
        if before["provenance"][key] != after["provenance"][key]:
            raise ValueError(f"artifacts were produced with a different {key}")

    if "lags" in before:
        out: dict[str, Any] = {}
        for lag in sorted(before["lags"].keys() & after["lags"].keys(), key=int):
            runs = [
                {
                    seq: (seq, TrackingCounts(**counts))
                    for seq, counts in report["lags"][lag]["per_sequence"].items()
                }
                for report in (before, after)
            ]
            out[f"L={lag}"] = _deltas(runs[0], runs[1], TRACKING_METRICS)
        return out

    def _units(report: Mapping[str, Any], variant: str) -> dict[str, tuple[str, Any]]:
        return {
            row["id"]: (row["cluster"], (row["moment_rank"], row["video_rank"]))
            for row in report["variants"][variant]["queries"]
            if "cluster" in row
        }

    return _deltas(_units(before, before_variant), _units(after, after_variant), POSITIVE_METRICS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--before-variant", default="default")
    parser.add_argument("--after-variant", default="default")
    parser.add_argument("--out", type=Path, default=None, help="also write a new artifact")
    args = parser.parse_args()
    before = json.loads(args.before.read_text(encoding="utf-8"))
    after = json.loads(args.after.read_text(encoding="utf-8"))
    result = compare(
        before, after, before_variant=args.before_variant, after_variant=args.after_variant
    )
    if args.out is not None:
        report = {
            "split": before["split"],
            "ci": (
                "95% paired percentile bootstrap, 10000 resamples of clusters "
                "(tracking: videos; retrieval: target-video sets), seed 0"
            ),
            "before": {
                "artifact": args.before.name,
                "variant": args.before_variant,
                "provenance": before["provenance"],
            },
            "after": {
                "artifact": args.after.name,
                "variant": args.after_variant,
                "provenance": after["provenance"],
            },
            "deltas": result,
        }
        with args.out.open("x", encoding="utf-8") as fh:
            fh.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
