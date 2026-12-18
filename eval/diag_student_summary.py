"""Print the tables of a `diag_student_proposals_vs_embedding` result file."""

from __future__ import annotations

import json
import sys

import numpy as np

res = json.load(open(sys.argv[1]))
for key in ("unseen", "trained"):
    if key not in res:
        continue
    print(f"\n##### {key}: names {res['scored'][key]}")
    for label, r in res[key].items():
        print(
            f"\n== {label}: GT boxes {r['gt_boxes']}, matched in top-100 {r['matched_boxes_top100']}"
        )
        print(
            "recall top-100 by floor:",
            {k: round(v, 3) for k, v in r["recall_top100_by_floor"].items()},
            "all queries:",
            round(r["recall_all_queries"], 3),
        )
        for tag in (
            "rank_among_all_names",
            "rank_among_all_names_best_of_matched",
            "rank_among_set_names",
        ):
            a = r[tag]
            print(
                f"  {tag}: n={a['n']} top1={a['top1']:.3f} top5={a['top5']:.3f} top10={a['top10']:.3f} median={a['median_rank']}"
            )
        g = r["gt_rows"]
        rel = np.asarray([x["area"] / x["img_area"] for x in g])
        hit = np.asarray([x["top100_any"] for x in g])
        out = []
        for lo, hi in ((0, 0.001), (0.001, 0.01), (0.01, 0.05), (0.05, 1.01)):
            m = (rel >= lo) & (rel < hi)
            out.append(f"[{lo},{hi}) n={int(m.sum())} rec={hit[m].mean():.3f}" if m.any() else "-")
        print("  recall by rel. box area:", " | ".join(out))
        names = sorted({x["name"] for x in g})
        print(
            "  per-name recall/top1/top5(matched):",
            {
                n: (
                    round(float(np.mean([x["top100_any"] for x in g if x["name"] == n])), 2),
                    round(r["per_name"].get(n, {}).get("top1", float("nan")), 2),
                    round(r["per_name"].get(n, {}).get("top5", float("nan")), 2),
                )
                for n in names
            },
        )
