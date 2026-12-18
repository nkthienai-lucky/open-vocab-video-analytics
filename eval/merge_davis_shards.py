"""Merge the partial artifacts of sharded `bench_davis_tracking` / `..._absent_prompts` runs.

Both benchmarks keep exact per-sequence counts, so sharding the videos over processes and merging
gives the same artifact as one process would write (the bootstrap uses a fixed seed over the same
sorted sequences). Refuses shards that disagree on protocol, provenance or split, that overlap, or
that do not cover every sequence of the split.

    PYTHONPATH=src:. python -m eval.merge_davis_shards --out merged.json shard0.json shard1.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from eval import davis_quality_common as common
from ov_analytics.eval_metrics.tracking_eval import TrackingCounts, summarize_tracking


def _same(shards: Sequence[Mapping[str, Any]], *keys: str) -> None:
    for key in keys:
        first = json.dumps(shards[0].get(key), sort_keys=True)
        for other in shards[1:]:
            if json.dumps(other.get(key), sort_keys=True) != first:
                raise ValueError(f"shards disagree on {key!r}")


def merge(shards: Sequence[Mapping[str, Any]], *, split_file: Path | None = None) -> dict[str, Any]:
    if not shards:
        raise ValueError("nothing to merge")
    _same(shards, "benchmark", "protocol")
    if len({str(s["split"]).split(" (")[0] for s in shards}) != 1:
        raise ValueError("shards disagree on 'split'")
    _same_provenance = [json.dumps(s["provenance"], sort_keys=True) for s in shards]
    if len(set(_same_provenance)) != 1:
        raise ValueError("shards were produced by different code or splits")
    merged: dict[str, Any] = {k: v for k, v in shards[0].items() if k != "shard"}
    merged["merged_from_shards"] = [s.get("shard") for s in shards]
    merged["wall_seconds_sum_over_shards"] = round(
        sum(float(s.get("wall_seconds", 0.0)) for s in shards), 1
    )
    merged.pop("wall_seconds", None)
    if "lags" in shards[0]:
        lags: dict[str, Any] = {}
        for lag in shards[0]["lags"]:
            per: dict[str, TrackingCounts] = {}
            for shard in shards:
                for seq, counts in shard["lags"][lag]["per_sequence"].items():
                    if seq in per:
                        raise ValueError(f"sequence {seq} is in more than one shard")
                    per[seq] = TrackingCounts(**counts)
            lags[lag] = summarize_tracking(per)
        merged["lags"] = lags
        expected = {
            seq for shard in shards for seq in shard["lags"][next(iter(lags))]["per_sequence"]
        }
    else:
        results: dict[str, Any] = {}
        for label in shards[0]["results"]:
            per_seq: dict[str, Any] = {}
            for shard in shards:
                for seq, row in shard["results"][label]["per_sequence"].items():
                    if seq in per_seq:
                        raise ValueError(f"sequence {seq} is in more than one shard")
                    per_seq[seq] = row
            frames = sum(r["frames"] for r in per_seq.values())
            boxes = sum(r["boxes"] for r in per_seq.values())
            results[label] = {
                "frames": frames,
                "false_boxes": boxes,
                "false_boxes_per_frame": round(boxes / frames, 4),
                "false_tracks": sum(r["tracks"] for r in per_seq.values()),
                "videos_with_a_false_track": sum(r["tracks"] > 0 for r in per_seq.values()),
                "per_sequence": per_seq,
            }
        merged["results"] = results
        expected = set(next(iter(results.values()))["per_sequence"])
        merged["split"] = f"{shards[0]['split'].split(' (')[0]} ({len(expected)} videos)"
    if split_file is not None:
        # the split name is "<dev|test> of <file>" for absent runs and a plain "dev"/"test" for
        # tracking, so read the side from whichever it is
        side = str(shards[0]["split"]).split()[0]
        wanted = set(common.load_split(split_file)[side])
        if expected != wanted:
            raise ValueError(
                f"shards cover {len(expected)} sequences, the split has {len(wanted)}; "
                f"missing {sorted(wanted - expected)[:5]}"
            )
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, default=common.SPLIT_PATH)
    args = parser.parse_args()
    merged = merge(
        [json.loads(p.read_text(encoding="utf-8")) for p in args.shards],
        split_file=args.split_file,
    )
    common.write_artifact(args.out, merged)
    if "lags" in merged:
        for lag, summary in merged["lags"].items():
            line = {k: v for k, v in summary.items() if k != "per_sequence"}
            print(f"L={lag} {json.dumps(line)}")
    else:
        for label, row in merged["results"].items():
            print(label, json.dumps({k: v for k, v in row.items() if k != "per_sequence"}))


if __name__ == "__main__":
    main()
