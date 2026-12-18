"""Does search ranking read the stored detector score or the `recovered` flag? (STATUS 2.17)

Builds the retrieval index of `eval/bench_davis_retrieval.py` for one profile, ranks every query
in the committed query file, then ranks them again on copies of the database in which the stored
`conf` of every observation is replaced (a constant, then `1 - conf`) and the `recovered` flag is
cleared or flipped. If ranking only reads embeddings and label text the ranked uid lists are
identical. Also reports how many stored observations are recovered ones, how many of the top-50
results are, and how often a recovered result is a moment hit compared with the others.

    PYTHONPATH=src:. python -m eval.check_retrieval_rank_independence --profile default \
        --out <new.json>
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import cv2

from eval import bench_davis_retrieval as retrieval
from eval import davis_quality_common as common
from ov_analytics.eval_metrics.moment_retrieval import box_iou
from ov_analytics.index.semantic_store import SemanticVideoIndex, encoder_identity
from ov_analytics.schemas import NaturalLanguageQuery


def _rank_all(
    db_path: Path, queries: list[dict[str, Any]], encoder: common.CachedEncoder
) -> dict[str, list[dict[str, Any]]]:
    index = SemanticVideoIndex(
        db_path,
        max_entries=None,
        siglip_logit_scale=encoder.logit_scale,
        siglip_logit_bias=encoder.logit_bias,
    )
    identity = encoder_identity(encoder)
    if identity is not None:
        index.bind_encoder(*identity)
    out: dict[str, list[dict[str, Any]]] = {}
    try:
        for q in queries:
            matches = index.query(
                NaturalLanguageQuery(
                    query_text=q["text"], top_k=retrieval.TOP_K_TRACKS, deduplicate_tracks=True
                ),
                encoder.encode_text([q["text"]])[0],
            )
            out[q["id"]] = [
                {
                    "uid": m.uid,
                    "cam_id": m.cam_id,
                    "frame_idx": m.frame_idx,
                    "box": m.bbox_xyxy,
                    "recovered": bool(m.recovered),
                    "score": m.calibrated_score,
                }
                for m in matches
            ]
    finally:
        index.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=sorted(common.PROFILES), default="default")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")
    args.pipeline_json = {}
    args.tracker_json = {}

    cv2.setNumThreads(1)
    split = common.load_split()
    names = sorted(split["dev"] + split["test"])
    sequences = {name: common.load_sequence(name) for name in names}
    query_file = common.load_queries()
    queries = [q for q in query_file["queries"] if q["targets"]]
    vocabulary = tuple(query_file["index_vocabulary"])
    grounder = common.CachedGrounder(
        kwargs={}, device=args.device, cache_path=common.CACHE_DIR / "detections.sqlite3"
    )
    encoder = common.CachedEncoder(
        device=args.device, cache_path=common.CACHE_DIR / "embeddings.sqlite3"
    )
    report: dict[str, Any]
    with common.scratch_dir() as tmp:
        base = Path(tmp) / "index.sqlite3"
        try:
            stats = retrieval._build_index(
                base,
                sequences,
                args=args,
                grounder=grounder,
                encoder=encoder,
                vocabulary=vocabulary,
            )
            reference = _rank_all(base, queries, encoder)
        finally:
            grounder.close()

        db = sqlite3.connect(base)
        total_obs, recovered_obs = db.execute(
            "SELECT COUNT(*), SUM(recovered) FROM observations"
        ).fetchone()
        conf_min, conf_max = db.execute("SELECT MIN(conf), MAX(conf) FROM observations").fetchone()
        db.close()

        variants: dict[str, str] = {
            "conf_constant_recovered_cleared": "UPDATE observations SET conf = 0.5, recovered = 0",
            "conf_inverted_recovered_flipped": (
                "UPDATE observations SET conf = 1.0 - conf, recovered = 1 - recovered"
            ),
        }
        compared: dict[str, Any] = {}
        for label, sql in variants.items():
            copy = Path(tmp) / f"{label}.sqlite3"
            shutil.copy(base, copy)
            for suffix in ("-wal", "-shm"):
                src = Path(str(base) + suffix)
                if src.exists():
                    shutil.copy(src, Path(str(copy) + suffix))
            db = sqlite3.connect(copy)
            db.execute(sql)
            db.commit()
            db.close()
            ranked = _rank_all(copy, queries, encoder)
            changed = [
                q["id"]
                for q in queries
                if [m["uid"] for m in ranked[q["id"]]] != [m["uid"] for m in reference[q["id"]]]
            ]
            compared[label] = {
                "queries": len(queries),
                "queries_with_a_different_ranked_uid_list": len(changed),
                "ids": changed,
                "scores_identical": all(
                    [m["score"] for m in ranked[q["id"]]]
                    == [m["score"] for m in reference[q["id"]]]
                    for q in queries
                ),
            }
        encoder.close()

    top_total = sum(len(v) for v in reference.values())
    top_recovered = sum(m["recovered"] for v in reference.values() for m in v)
    hits = {"recovered": [0, 0], "not_recovered": [0, 0]}
    for q in queries:
        targets = {seq: frozenset(ids) for seq, ids in q["targets"].items()}
        for m in reference[q["id"]]:
            key = "recovered" if m["recovered"] else "not_recovered"
            hits[key][1] += 1
            gt = sequences[m["cam_id"]].gt[m["frame_idx"]] if m["cam_id"] in targets else {}
            if m["cam_id"] in targets and any(
                box_iou(tuple(m["box"]), gt[obj]) >= retrieval.IOU_THRESHOLD
                for obj in targets[m["cam_id"]]
                if obj in gt
            ):
                hits[key][0] += 1
    report = {
        "benchmark": "retrieval ranking independence of stored conf / recovered flag",
        "provenance": common.provenance(),
        "profile": args.profile,
        "queries": "all positive queries of retrieval_queries.json (dev and test halves)",
        "index": stats,
        "stored": {
            "observations": int(total_obs),
            "recovered_observations": int(recovered_obs or 0),
            "recovered_share": round((recovered_obs or 0) / max(1, total_obs), 4),
            "conf_min": conf_min,
            "conf_max": conf_max,
        },
        "ranking": compared,
        "top50_results": {
            "total": top_total,
            "recovered": int(top_recovered),
            "recovered_share": round(top_recovered / max(1, top_total), 4),
            "moment_hit_rate": {
                key: {
                    "hits": v[0],
                    "results": v[1],
                    "rate": round(v[0] / max(1, v[1]), 4),
                }
                for key, v in hits.items()
            },
            "note": "a result is a moment hit if it is in a target video with IoU >= "
            f"{retrieval.IOU_THRESHOLD} to a target object's box; any rank within the top 50 "
            "tracks, so these are rates over returned results, not retrieval metrics",
        },
    }
    common.write_artifact(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
