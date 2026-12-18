"""Paired comparisons for the vocabulary-competition study.

`replay` compares two specs of a `eval.vocab_competition_replay` result file; `absent` compares the
false boxes per frame and false tracks of two `eval.bench_davis_absent_prompts` artifacts. Both
resample videos with the same seeded paired percentile bootstrap as `eval.compare_davis_quality`
(10000 resamples, seed 0, 95%).

    PYTHONPATH=src:. python -m eval.vocab_competition_compare replay --results r.jsonl \
        --before default --after live_c2 --vocab main
    PYTHONPATH=src:. python -m eval.vocab_competition_compare absent --before a.json \
        --after b.json --before-config default --after-config default --out cmp.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ov_analytics.eval_metrics.bootstrap import paired_cluster_bootstrap_ci
from ov_analytics.eval_metrics.tracking_eval import TRACKING_METRICS, TrackingCounts


def _round(x: float) -> float:
    return round(float(x), 4)


def tracking_deltas(
    before: Mapping[str, TrackingCounts], after: Mapping[str, TrackingCounts]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    units_b = {k: (k, v) for k, v in before.items()}
    units_a = {k: (k, v) for k, v in after.items()}
    for name, stat in TRACKING_METRICS.items():
        b = stat([before[k] for k in sorted(before)])
        a = stat([after[k] for k in sorted(after)])
        ci = paired_cluster_bootstrap_ci(units_b, units_a, stat)
        out[name] = {
            "before": _round(b),
            "after": _round(a),
            "delta": _round(a - b),
            "delta_ci95": None if ci is None else [_round(ci[0]), _round(ci[1])],
        }
    return out


def absent_deltas(
    before: Mapping[str, Mapping[str, int]], after: Mapping[str, Mapping[str, int]]
) -> dict[str, Any]:
    """False boxes per frame (pooled) and false tracks (count) of two absent-prompt runs."""

    def boxes_per_frame(sample: Sequence[Mapping[str, int]]) -> float:
        frames = sum(r["frames"] for r in sample)
        return sum(r["boxes"] for r in sample) / frames if frames else 0.0

    def tracks(sample: Sequence[Mapping[str, int]]) -> float:
        return float(sum(r["tracks"] for r in sample))

    units_b = {k: (k, v) for k, v in before.items()}
    units_a = {k: (k, v) for k, v in after.items()}
    out: dict[str, Any] = {}
    for name, stat in (("false_boxes_per_frame", boxes_per_frame), ("false_tracks", tracks)):
        b = stat([before[k] for k in sorted(before)])
        a = stat([after[k] for k in sorted(after)])
        ci = paired_cluster_bootstrap_ci(units_b, units_a, stat)
        out[name] = {
            "before": _round(b),
            "after": _round(a),
            "delta": _round(a - b),
            "delta_ci95": None if ci is None else [_round(ci[0]), _round(ci[1])],
        }
    return out


def load_replay(path: Path, name: str, vocab: str) -> dict[str, Any]:
    """Per-video counts of spec `name`, vocabulary `vocab`; the last matching line wins."""
    found: dict[str, Any] | None = None
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["spec"]["name"] == name:
            found = row
    if found is None:
        raise SystemExit(f"no spec named {name!r} in {path}")
    return {v["video"]: v["counts"][vocab] for v in found["videos"]}


def compare_replay(path: Path, before: str, after: str, vocab: str) -> dict[str, Any]:
    b, a = load_replay(path, before, vocab), load_replay(path, after, vocab)
    if vocab == "absent":
        return absent_deltas(b, a)

    def counts(rows: Mapping[str, Mapping[str, int]]) -> dict[str, TrackingCounts]:
        return {
            k: TrackingCounts(
                frames=r["frames"], gt=r["gt"], tp=r["tp"], fp=r["fp"], id_switches=r["idsw"]
            )
            for k, r in rows.items()
        }

    return tracking_deltas(counts(b), counts(a))


def export_replay(results: Path, dump: Path, out: Path, stage: str) -> None:
    """Write the replay result lines as one artifact with provenance and the dump's identity."""
    import hashlib

    from eval import davis_quality_common as common

    meta = json.loads((dump / "meta.json").read_text())
    files = sorted(p for p in dump.glob("*.npz") if p.name != "text.npz")
    runs = [json.loads(line) for line in results.read_text().splitlines()]
    report = {
        "benchmark": "vocabulary competition, offline replay of the real HotPathPipeline",
        "stage": stage,
        "split": "dev of split_recall.json (50 videos)",
        "provenance": common.provenance(common.SPLIT_PATH.with_name("split_recall.json")),
        "dump": {
            "producer": "eval/vocab_competition_dump.py",
            "floor": meta["floor"],
            "vocabularies": meta["vocab"],
            "videos": len(files),
            "text_sha256": hashlib.sha256((dump / "text.npz").read_bytes()).hexdigest(),
            "note": "raw class-head output of the real OWLv2 adapter; not committed (about 240 MB)",
        },
        "protocol": "Re-ID off, constant encoder, L=0; Pool/exclusion/margin applied as in "
        "Owlv2Adapter; only used to choose a configuration, see the selection rule",
        "runs": runs,
    }
    with out.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(report, separators=(",", ":")) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    rep = sub.add_parser("replay")
    rep.add_argument("--results", type=Path, required=True)
    rep.add_argument("--before", required=True)
    rep.add_argument("--after", required=True)
    rep.add_argument("--vocab", default="main")
    ex = sub.add_parser("export")
    ex.add_argument("--results", type=Path, required=True)
    ex.add_argument("--dump", type=Path, required=True)
    ex.add_argument("--out", type=Path, required=True)
    ex.add_argument("--stage", required=True)
    ab = sub.add_parser("absent")
    ab.add_argument("--before", type=Path, required=True)
    ab.add_argument("--after", type=Path, required=True)
    ab.add_argument("--before-config", default="default")
    ab.add_argument("--after-config", default="default")
    ab.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.mode == "export":
        export_replay(args.results, args.dump, args.out, args.stage)
        return
    if args.mode == "replay":
        result = compare_replay(args.results, args.before, args.after, args.vocab)
    else:
        b = json.loads(args.before.read_text())
        a = json.loads(args.after.read_text())
        for key in ("split",):
            if b[key] != a[key]:
                raise SystemExit(f"artifacts differ in {key}")
        result = absent_deltas(
            b["results"][args.before_config]["per_sequence"],
            a["results"][args.after_config]["per_sequence"],
        )
        if args.out is not None:
            report = {
                "split": b["split"],
                "ci": "95% paired percentile bootstrap over videos, 10000 resamples, seed 0",
                "before": {
                    "artifact": args.before.name,
                    "config": args.before_config,
                    "provenance": b["provenance"],
                },
                "after": {
                    "artifact": args.after.name,
                    "config": args.after_config,
                    "provenance": a["provenance"],
                },
                "deltas": result,
            }
            with args.out.open("x", encoding="utf-8") as fh:
                fh.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
