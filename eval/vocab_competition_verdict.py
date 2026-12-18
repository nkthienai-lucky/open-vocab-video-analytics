"""Apply the criteria of `eval/davis_quality/selection_rule_vocab_competition.json` to artifacts.

`dev` checks V1-V5, G_unseen is checked by `unseen` and the test criteria by `test`; each prints
every number the criterion reads and whether it holds, and writes the same as JSON. The criteria
are copied from the rule, not tuned: a change here is a change of the rule and needs an amendment.

    PYTHONPATH=src:. python -m eval.vocab_competition_verdict dev --dir docs/benchmarks \
        --out docs/benchmarks/vocab_competition_dev_verdict.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval.vocab_competition_compare import absent_deltas, tracking_deltas
from ov_analytics.eval_metrics.tracking_eval import TrackingCounts


def _tracking(path: Path, lag: str = "0") -> dict[str, TrackingCounts]:
    report = json.loads(path.read_text())
    return {
        seq: TrackingCounts(**counts) for seq, counts in report["lags"][lag]["per_sequence"].items()
    }


def _absent(path: Path, config: str) -> dict[str, dict[str, int]]:
    report = json.loads(path.read_text())
    per: dict[str, dict[str, int]] = report["results"][config]["per_sequence"]
    return per


def _check(name: str, ok: bool, **numbers: Any) -> dict[str, Any]:
    return {"criterion": name, "holds": bool(ok), **numbers}


def _tracking_pair(before: Path, after: Path, lag: str) -> dict[str, Any]:
    deltas: dict[str, Any] = tracking_deltas(_tracking(before, lag), _tracking(after, lag))
    return deltas


def dev(directory: Path, prefix: str = "vocab_competition_dev") -> dict[str, Any]:
    d = directory
    out: dict[str, Any] = {"checks": []}
    l0 = _tracking_pair(d / f"{prefix}_default_L0.json", d / f"{prefix}_live_c3_L0.json", "0")
    l3 = _tracking_pair(d / f"{prefix}_default_L3.json", d / f"{prefix}_live_c3_L3.json", "3")
    out["live_c3_vs_default"] = {"L=0": l0, "L=3": l3}
    rec, prec, f1 = l0["recall"], l0["precision"], l0["f1"]
    out["checks"].append(
        _check(
            "V1 recall",
            rec["delta"] >= 0.08 and rec["delta_ci95"][0] > 0 and l3["recall"]["delta"] >= 0,
            recall_L0=rec,
            recall_L3=l3["recall"],
        )
    )
    out["checks"].append(
        _check(
            "V2 precision",
            prec["delta"] >= -0.01 and prec["delta_ci95"][0] >= -0.06,
            precision_L0=prec,
        )
    )
    absent_path = d / "vocab_competition_absent_dev.json"
    ab = absent_deltas(_absent(absent_path, "default"), _absent(absent_path, "live_c3"))
    out["absent_live_c3_vs_default"] = ab
    out["checks"].append(
        _check(
            "V3 absent",
            ab["false_tracks"]["after"] <= ab["false_tracks"]["before"]
            and ab["false_boxes_per_frame"]["delta"] <= 0
            and ab["false_boxes_per_frame"]["delta_ci95"][1] <= 0.02,
            absent=ab,
        )
    )
    out["checks"].append(_check("V4 F1", f1["delta"] >= 0.05, f1_L0=f1))
    syn = _tracking_pair(
        d / f"{prefix}_syn_default_L0.json", d / f"{prefix}_syn_live_c3_L0.json", "0"
    )
    out["synonym_vocabulary_live_c3_vs_default"] = syn
    out["checks"].append(
        _check(
            "V5 synonyms",
            syn["recall"]["delta"] >= 0 and syn["precision"]["delta"] >= -0.03,
            recall=syn["recall"],
            precision=syn["precision"],
        )
    )
    s0 = _tracking_pair(d / f"{prefix}_search_ref_L0.json", d / f"{prefix}_search_c_L0.json", "0")
    sab = absent_deltas(_absent(absent_path, "search"), _absent(absent_path, "search_c"))
    out["search_c_vs_search_ref"] = {"L=0": s0, "absent": sab}
    out["checks"].append(
        _check(
            "search profile takes the competition",
            s0["recall"]["delta"] >= -0.02
            and s0["precision"]["delta"] >= -0.01
            and sab["false_tracks"]["after"] <= sab["false_tracks"]["before"]
            and sab["false_boxes_per_frame"]["delta_ci95"][1] <= 0.02,
            recall=s0["recall"],
            precision=s0["precision"],
            absent=sab,
        )
    )
    dc = absent_deltas(_absent(absent_path, "default"), _absent(absent_path, "default_c"))
    out["ablation_default_c_absent_vs_default"] = dc
    return out


def on_test(directory: Path, prefix: str = "vocab_competition_test") -> dict[str, Any]:
    d = directory
    out: dict[str, Any] = {"checks": []}
    l0 = _tracking_pair(d / f"{prefix}_default_L0.json", d / f"{prefix}_live_c3_L0.json", "0")
    l3 = _tracking_pair(d / f"{prefix}_default_L3.json", d / f"{prefix}_live_c3_L3.json", "3")
    out["live_c3_vs_default"] = {"L=0": l0, "L=3": l3}
    rec, prec = l0["recall"], l0["precision"]
    out["checks"].append(
        _check("T1 recall", rec["delta"] >= 0.05 and rec["delta_ci95"][0] > 0, recall_L0=rec)
    )
    out["checks"].append(_check("T2 precision", prec["delta"] >= -0.03, precision_L0=prec))
    out["checks"].append(
        _check(
            "T3 F1",
            l0["f1"]["delta"] >= 0 and l3["f1"]["delta"] >= 0,
            f1_L0=l0["f1"],
            f1_L3=l3["f1"],
        )
    )
    absent_path = d / "vocab_competition_absent_test.json"
    ab = absent_deltas(_absent(absent_path, "default"), _absent(absent_path, "live_c3"))
    out["absent_live_c3_vs_default"] = ab
    out["checks"].append(
        _check(
            "T4 absent",
            ab["false_tracks"]["after"] <= ab["false_tracks"]["before"]
            and ab["false_boxes_per_frame"]["delta_ci95"][1] <= 0.02,
            absent=ab,
        )
    )
    s0 = _tracking_pair(d / f"{prefix}_search_ref_L0.json", d / f"{prefix}_search_c_L0.json", "0")
    sab = absent_deltas(_absent(absent_path, "search"), _absent(absent_path, "search_c"))
    out["search_c_vs_search_ref"] = {"L=0": s0, "absent": sab, "note": "report only"}
    return out


def unseen(directory: Path) -> dict[str, Any]:
    d = directory
    delta = _tracking_pair(
        d / "vocab_competition_unseen_default_L0.json",
        d / "vocab_competition_unseen_live_c3_L0.json",
        "0",
    )
    return {
        "live_c3_vs_default": {"L=0": delta},
        "checks": [_check("G_unseen F1", delta["f1"]["delta"] >= -0.05, f1=delta["f1"])],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("dev", "test", "unseen"))
    parser.add_argument("--dir", type=Path, default=Path("docs/benchmarks"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = {"dev": dev, "test": on_test, "unseen": unseen}[args.mode](args.dir)
    result["all_hold"] = all(c["holds"] for c in result["checks"])
    with args.out.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(result, indent=2) + "\n")
    for check in result["checks"]:
        print(("PASS " if check["holds"] else "FAIL ") + check["criterion"])
    print("all hold:", result["all_hold"])


if __name__ == "__main__":
    main()
