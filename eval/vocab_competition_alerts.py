"""First-alert delay and ID switches of replay arms, paired against a reference arm.

For every ground-truth object the replay records the frames from its first appearance to the first
emitted box that matches it at IoU 0.5 (`first_alert_delays`). Objects alerted by both arms give a
paired delay difference; objects alerted by one arm only are counted. ID switches per 1k GT boxes
come with the paired bootstrap interval of `eval.vocab_competition_compare` (10000 resamples,
seed 0). Reads a result file of `eval.vocab_competition_replay` (dev only: there is no class-head
dump of the test videos).

    PYTHONPATH=src:. python -m eval.vocab_competition_alerts --results alert.jsonl \
        --reference classic --out docs/benchmarks/vocab_competition_alerts_dev.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from eval import davis_quality_common as common
from eval.vocab_competition_compare import compare_replay


def _rows(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        out[row["spec"]["name"]] = row
    return out


def _delays(row: dict[str, Any]) -> list[tuple[str, int, int | None]]:
    return [
        (v["video"], i, d)
        for v in row["videos"]
        for i, d in enumerate(v["counts"]["main"]["alert_delays"])
    ]


def analyse(results: Path, reference: str) -> dict[str, Any]:
    rows = _rows(results)
    ref = _delays(rows[reference])
    out: dict[str, Any] = {}
    for name, row in rows.items():
        cur = _delays(row)
        both = [
            (a[2], b[2])
            for a, b in zip(ref, cur, strict=True)
            if a[2] is not None and b[2] is not None
        ]
        only_cur = sum(
            1 for a, b in zip(ref, cur, strict=True) if a[2] is None and b[2] is not None
        )
        only_ref = sum(
            1 for a, b in zip(ref, cur, strict=True) if a[2] is not None and b[2] is None
        )
        diffs = [b - a for a, b in both]
        entry: dict[str, Any] = {
            "objects": len(cur),
            "alerted": sum(1 for c in cur if c[2] is not None),
            "alerted_only_by_this_arm": only_cur,
            "alerted_only_by_reference": only_ref,
            "alerted_by_both": len(both),
            "delay_difference_frames_median": statistics.median(diffs) if diffs else None,
            "delay_difference_frames_mean": round(statistics.fmean(diffs), 2) if diffs else None,
            "delay_median_frames_alerted": statistics.median(
                [c[2] for c in cur if c[2] is not None]
            ),
        }
        if name != reference:
            deltas = compare_replay(results, reference, name, "main")
            entry["id_switches_per_1k_gt"] = deltas["id_switches_per_1k_gt"]
            entry["recall"] = deltas["recall"]
            entry["precision"] = deltas["precision"]
        else:
            entry["id_switches_per_1k_gt"] = {
                "value": compare_replay(results, name, name, "main")["id_switches_per_1k_gt"][
                    "before"
                ]
            }
        out[name] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--reference", default="classic")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "benchmark": "first-alert delay and ID switches, replay of the real HotPathPipeline",
        "split": "dev of split_recall.json (50 videos); test has no class-head dump",
        "provenance": common.provenance(common.SPLIT_PATH.with_name("split_recall.json")),
        "definition": "delay = frames from the first frame an object is in the ground truth to the "
        "first frame an emitted box matches it at IoU >= 0.5; replay at L=0, "
        "Re-ID off, keyframe interval 5 with adaptive stride",
        "reference": args.reference,
        "arms": analyse(args.results, args.reference),
    }
    common.write_artifact(args.out, report)
    print(json.dumps(report["arms"], indent=1))


if __name__ == "__main__":
    main()
