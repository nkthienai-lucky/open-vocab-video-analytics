"""Paired default-vs-classic summaries for STATUS 2.17 (prompt sets, retrieval, absent classes).

Reads `docs/benchmarks/new_default_gaps_{prompts,retrieval,absent}_*.json`, takes the paired deltas
(default minus classic) with the repository's 95 % paired bootstrap (`compare_davis_quality`), and
writes `docs/benchmarks/new_default_gaps_summary.json`. Nothing is thresholded: an entry is marked
`adverse` where the point estimate is worse for the new default and `distinguishable` where the
95 % CI excludes 0.

    PYTHONPATH=src:. python -m eval.summarize_new_default_gaps
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval.compare_davis_quality import compare

BENCH = Path(__file__).resolve().parents[1] / "docs" / "benchmarks"
SETS = ("hypernym3", "en3", "vi3", "attr_plain8", "attr8", "lvis64")
# True where a larger value is better.
HIGHER_IS_BETTER = {
    "recall": True,
    "precision": True,
    "f1": True,
    "mota": True,
    "fp_per_frame": False,
    "id_switches_per_1k_gt": False,
    "video_r_at_1": True,
    "video_r_at_5": True,
    "moment_r_at_1": True,
    "moment_r_at_5": True,
    "moment_mrr": True,
}


def _load(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((BENCH / name).read_text(encoding="utf-8"))
    return loaded


def _annotate(deltas: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for metric, row in deltas.items():
        good = HIGHER_IS_BETTER[metric]
        delta = row["delta"]
        ci = row["delta_ci95"]
        out[metric] = {
            **row,
            "adverse": bool(delta < 0 if good else delta > 0),
            "distinguishable": bool(ci is not None and (ci[0] > 0 or ci[1] < 0)),
        }
    return out


def _prompts() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in SETS:
        classic = _load(f"new_default_gaps_prompts_{name}_classic.json")
        default = _load(f"new_default_gaps_prompts_{name}_default.json")
        deltas = _annotate(
            compare(classic, default, before_variant="default", after_variant="default")["L=0"]
        )
        per_c = classic["lags"]["0"]["per_sequence"]
        per_d = default["lags"]["0"]["per_sequence"]
        tp_delta = {seq: per_d[seq]["tp"] - per_c[seq]["tp"] for seq in per_c}
        fp_delta = {seq: per_d[seq]["fp"] - per_c[seq]["fp"] for seq in per_c}
        out[name] = {
            "vocabulary": classic["protocol"]["vocabulary"],
            "classic": {k: v for k, v in classic["lags"]["0"].items() if k != "per_sequence"},
            "default": {k: v for k, v in default["lags"]["0"].items() if k != "per_sequence"},
            "delta_default_minus_classic": deltas,
            "per_video_true_positive_delta": {
                "videos_more": sum(v > 0 for v in tp_delta.values()),
                "videos_fewer": sum(v < 0 for v in tp_delta.values()),
                "videos_equal": sum(v == 0 for v in tp_delta.values()),
                "classic_videos_with_no_true_positive": sum(c["tp"] == 0 for c in per_c.values()),
                "default_videos_with_no_true_positive": sum(c["tp"] == 0 for c in per_d.values()),
                "largest_losses": sorted(
                    ((s, d) for s, d in tp_delta.items() if d < 0), key=lambda x: x[1]
                )[:5],
                "largest_gains": sorted(
                    ((s, d) for s, d in tp_delta.items() if d > 0), key=lambda x: -x[1]
                )[:5],
            },
            "per_video_false_positive_delta": {
                "videos_more": sum(v > 0 for v in fp_delta.values()),
                "videos_fewer": sum(v < 0 for v in fp_delta.values()),
            },
        }
    return out


def _retrieval() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for half in ("dev", "test"):
        classic = _load(f"new_default_gaps_retrieval_classic_{half}.json")
        default = _load(f"new_default_gaps_retrieval_default_{half}.json")
        nm = "no_confident_match"
        out[half] = {
            "positive_queries": {
                arm: report["variants"]["default"]["all_positive"]
                for arm, report in (("classic", classic), ("default", default))
            },
            "by_kind": {
                arm: report["variants"]["default"]["by_kind"]
                for arm, report in (("classic", classic), ("default", default))
            },
            "delta_default_minus_classic": _annotate(
                compare(classic, default, before_variant="default", after_variant="default")
            ),
            nm: {
                arm: {
                    k: report["variants"]["default"][nm][k]
                    for k in (
                        "threshold_calibrated_score",
                        "false_accept_rate",
                        "positive_accept_rate",
                        "auroc_positive_vs_absent_top1",
                        "absent_queries",
                    )
                }
                for arm, report in (("classic", classic), ("default", default))
            },
            "index": {
                arm: report["index"] for arm, report in (("classic", classic), ("default", default))
            },
        }
    return out


def _absent() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("english", "vietnamese"):
        report = _load(f"new_default_gaps_absent_{name}.json")
        out[name] = {
            "vocabulary": report["protocol"]["vocabulary"],
            "results": {
                arm: {k: v for k, v in row.items() if k != "per_sequence"}
                for arm, row in report["results"].items()
            },
        }
    return out


def main() -> None:
    report = {
        "description": "default (for_open_vocab) minus classic (for_open_vocab_classic); see "
        "eval/davis_quality/protocol_new_default_gaps.md",
        "prompts_dev": _prompts(),
        "retrieval": _retrieval(),
        "absent": _absent(),
    }
    (BENCH / "new_default_gaps_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for name, row in report["prompts_dev"].items():
        print(name, row["vocabulary"][:4])
        for arm in ("classic", "default"):
            r = row[arm]
            print(
                f"  {arm:8s} R {r['recall']['value']} P {r['precision']['value']} F1 "
                f"{r['f1']['value']} FP/f {r['fp_per_frame']['value']} IDsw "
                f"{r['id_switches_per_1k_gt']['value']} MOTA {r['mota']['value']} "
                f"TP {r['true_positives']} FP {r['false_positives']}"
            )
        for metric, d in row["delta_default_minus_classic"].items():
            flags = (" ADVERSE" if d["adverse"] else "") + (
                " (CI excludes 0)" if d["distinguishable"] else ""
            )
            print(f"    d{metric}: {d['delta']:+.4f} {d['delta_ci95']}{flags}")
        print("   per-video TP:", row["per_video_true_positive_delta"])
    print(json.dumps(report["retrieval"], indent=1)[:6000])
    print(json.dumps(report["absent"], indent=1))


if __name__ == "__main__":
    main()
