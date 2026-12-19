"""Write eval/davis_quality/selected_student_distill.json from the dev artifacts of this phase.

Applies selection_rule_student_distill.json to the dev comparison, the interleaved latency, the
paced run and the U1 comparison on the selection half, and records the frozen operating points,
model hashes and the strict fingerprint of every arm that will be run on the test split. It does not
read any test video. Commit the output before running anything on the test split.

    PYTHONPATH=src:. python -m eval.make_student_distill_freeze --comparison <dev.json> \
        --latency <lat.json> --paced <paced.json> --u1 <u1.json> --out <new.json>
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from eval import cpu_edge_arms as arms
from eval import davis_quality_common as common

P50_LIMIT = 100.0
PACED_LIMIT = 10.0
RECALL_FLOOR = 0.30
LOWER_BOUND = -0.050
TIE = 0.010
B_ARM = "owlvit768_shipped"


def files_sha(arm: arms.Arm) -> dict[str, str]:
    import hashlib

    out = {}
    for path in arm.files:
        with path.open("rb") as fh:
            out[str(path.relative_to(common.REPO_ROOT))] = hashlib.file_digest(
                fh, "sha256"
            ).hexdigest()
    return out


def entry(
    name: str,
    row: dict[str, Any],
    latency: dict[str, Any],
    paced: dict[str, Any],
    u1: dict[str, Any] | None,
) -> dict[str, Any]:
    arm = arms.get_arm(name)
    lat = latency["arms"].get(name, {})
    pac = paced["arms"].get(name, {}) if "arms" in paced else {}
    out: dict[str, Any] = {
        "arm": name,
        "description": arm.description,
        "model_fingerprint": arm.fingerprint(),
        "strict_fingerprint": arm.strict_fingerprint(),
        "model_files_sha256": files_sha(arm),
        "dev_recall_star": row["recall_star"],
        "t_star": row["t_star"],
        "score_map": row["score_map"],
        "p50_ms": lat.get("p50_ms"),
        "paced_detections_per_second": pac.get("detections_per_second"),
    }
    if "recall_star_delta_vs_B" in row:
        out["dev_delta_vs_B"] = row["recall_star_delta_vs_B"]
    if u1 is not None:
        out["u1_selection_half"] = u1
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--latency", type=Path, required=True)
    parser.add_argument("--paced", type=Path, required=True)
    parser.add_argument("--u1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists")
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    latency = json.loads(args.latency.read_text(encoding="utf-8"))
    paced = json.loads(args.paced.read_text(encoding="utf-8"))
    u1 = json.loads(args.u1.read_text(encoding="utf-8"))
    rows = comparison["arms"]
    if comparison["comparison_baseline_B"] != B_ARM:
        raise SystemExit("B must be the shipped-prompt baseline")

    table: dict[str, Any] = {}
    eligible: list[str] = []
    for name, row in rows.items():
        if not name.startswith("distill"):
            continue
        delta = row["recall_star_delta_vs_B"]
        lat = latency["arms"].get(name, {}).get("p50_ms")
        pac = paced["arms"].get(name, {}).get("detections_per_second") if "arms" in paced else None
        u = u1["arms"].get(name)
        checks = {
            "p50": lat is not None and lat <= P50_LIMIT,
            "paced": pac is not None and pac >= PACED_LIMIT,
            "recall_floor": row["recall_star"] >= RECALL_FLOOR,
            "accuracy_gate": delta["ci95"][0] >= LOWER_BOUND,
            "U1": bool(u and u["passes_U1"]),
        }
        table[name] = {
            "recall_star": row["recall_star"],
            "delta_vs_B": delta["delta"],
            "delta_ci95": delta["ci95"],
            "p50_ms": lat,
            "paced": pac,
            "u1": u,
            "checks": checks,
            "eligible": all(checks.values()),
        }
        if all(checks.values()):
            eligible.append(name)

    selected: str | None = None
    if eligible:
        best = max(table[n]["recall_star"] for n in eligible)
        tied = [n for n in eligible if best - table[n]["recall_star"] <= TIE]
        selected = min(tied, key=lambda n: table[n]["p50_ms"])
    pool = [n for n in table if (table[n]["p50_ms"] or 1e9) <= P50_LIMIT]
    report_only = None if selected or not pool else max(pool, key=lambda n: table[n]["recall_star"])

    sha = subprocess.run(
        ["git", "-C", str(common.REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    frozen: dict[str, Any] = {
        "frozen_at": "see git log of this file; after the dev comparison, latency, paced run and "
        "U1 on the selection half, before any test video, confirmation-half image or "
        "unseen-12 sequence was read by this phase's arms",
        "rule": "eval/davis_quality/selection_rule_student_distill.json",
        "code_revision": sha,
        "selected": None,
        "B": entry(
            B_ARM,
            rows[B_ARM],
            latency,
            paced,
            None,
        ),
        "dev_table": table,
        "eligible": eligible,
    }
    b_t = json.loads(
        Path(common.REPO_ROOT / "eval/davis_quality/selected_cpu_edge.json").read_text()
    )
    frozen["B"]["p50_ms"] = b_t["B"]["p50_ms"]
    frozen["B"]["paced_detections_per_second"] = b_t["B"]["paced_detections_per_second"]
    if selected:
        frozen["selected"] = entry(selected, rows[selected], latency, paced, table[selected]["u1"])
        frozen["selected_reason"] = (
            f"{selected} meets every criterion of the rule; ties within {TIE} of the best "
            "Recall* go to the lower p50"
        )
    else:
        frozen["selected_reason"] = "no arm meets every criterion of the rule"
        if report_only:
            frozen["report_only"] = entry(
                report_only,
                rows[report_only],
                latency,
                paced,
                table[report_only]["u1"],
            )
            frozen["report_only"]["status"] = (
                "report-only: it fails the rule on dev, so it cannot become selected or a "
                "default whatever the test shows"
            )
    args.out.write_text(json.dumps(frozen, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: frozen[k] for k in ("selected_reason", "eligible")}, indent=1))


if __name__ == "__main__":
    main()
