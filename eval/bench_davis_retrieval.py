"""End-to-end text -> moment retrieval over the 30 DAVIS-2017 val videos.

Every video goes through `HotPathPipeline` (OWLv2 -> tracker -> SigLIP 2) into one
`SemanticVideoIndex`; the committed queries in `eval/davis_quality/retrieval_queries.json` are then
run against that index. All 30 videos are always indexed; `--split` selects which queries are
scored. Scoring variants reuse the same index, which is reopened from disk for each of them.

    PYTHONPATH=src:. python -m eval.bench_davis_retrieval --split dev --out <new.json>
    PYTHONPATH=src:. python -m eval.bench_davis_retrieval --split test \
        --threshold-from <dev.json> --out <new.json>
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2

from eval import davis_quality_common as common
from ov_analytics.eval_metrics.moment_retrieval import (
    RetrievedMoment,
    accept_rate,
    auroc,
    first_hit_ranks,
    summarize_positive_queries,
    threshold_for_false_accept_rate,
)
from ov_analytics.index.semantic_store import SemanticVideoIndex, encoder_identity
from ov_analytics.schemas import NaturalLanguageQuery

TOP_K_TRACKS = 50
IOU_THRESHOLD = 0.3


def _build_index(
    db_path: Path,
    sequences: Mapping[str, common.DavisSequence],
    *,
    args: argparse.Namespace,
    grounder: common.CachedGrounder,
    encoder: common.CachedEncoder,
    vocabulary: Sequence[str],
) -> dict[str, Any]:
    index = SemanticVideoIndex(db_path, max_entries=None)
    try:
        for name, sequence in sequences.items():
            config = common.build_pipeline_config(
                name,
                lag=0,
                pipeline_overrides=args.pipeline_json,
                tracker_overrides=args.tracker_json,
                profile=args.profile,
            )
            common.run_sequence(
                sequence,
                config,
                lag=0,
                grounder=grounder,
                encoder=encoder,
                index=index,
                vocabulary=vocabulary,
            )
            print(f"indexed {name}: {index.observation_count()} observations so far", flush=True)
        return {
            "frames": sum(len(s.frame_paths) for s in sequences.values()),
            "observations": index.observation_count(),
            "tracks": index.track_count(),
        }
    finally:
        index.close()


def _ranked_moments(
    index: SemanticVideoIndex,
    db: sqlite3.Connection,
    text: str,
    encoder: common.CachedEncoder,
) -> tuple[list[RetrievedMoment], float | None, float | None]:
    matches = index.query(
        NaturalLanguageQuery(query_text=text, top_k=TOP_K_TRACKS, deduplicate_tracks=True),
        encoder.encode_text([text])[0],
    )
    moments: list[RetrievedMoment] = []
    for match in matches:
        row = db.execute(
            "SELECT frame_idx, x1, y1, x2, y2 FROM observations WHERE uid = ?", (match.uid,)
        ).fetchone()
        moments.append(
            RetrievedMoment(
                sequence=match.cam_id,
                frame_idx=int(row[0]),
                box=(float(row[1]), float(row[2]), float(row[3]), float(row[4])),
            )
        )
    if not matches:
        return moments, None, None
    return moments, matches[0].calibrated_score, matches[0].raw_cosine


def _score_variant(
    db_path: Path,
    sequences: Mapping[str, common.DavisSequence],
    queries: Sequence[Mapping[str, Any]],
    *,
    variant: Mapping[str, Any],
    device: str,
    split: str,
    max_far: float,
    frozen_threshold: float | None,
) -> dict[str, Any]:
    encoder = common.CachedEncoder(
        device=device,
        cache_path=common.CACHE_DIR / "embeddings.sqlite3",
        text_kwargs=variant.get("text_encoder", {}),
    )
    index = SemanticVideoIndex(
        db_path,
        max_entries=None,
        siglip_logit_scale=encoder.logit_scale,
        siglip_logit_bias=encoder.logit_bias,
        **variant.get("index", {}),
    )
    db = sqlite3.connect(db_path)
    identity = encoder_identity(encoder)
    if identity is not None:
        index.bind_encoder(*identity)
    rows: list[dict[str, Any]] = []
    try:
        for query in queries:
            moments, top_score, top_cosine = _ranked_moments(index, db, query["text"], encoder)
            row: dict[str, Any] = {
                "id": query["id"],
                "text": query["text"],
                "kind": query["kind"],
                "top1_score": top_score,
                "top1_raw_cosine": top_cosine,
                "top1_sequence": moments[0].sequence if moments else None,
            }
            if query["targets"]:
                targets = {seq: frozenset(ids) for seq, ids in query["targets"].items()}
                moment_rank, video_rank = first_hit_ranks(
                    moments,
                    targets,
                    lambda seq, idx: sequences[seq].gt[idx],
                    iou_threshold=IOU_THRESHOLD,
                )
                row["cluster"] = "+".join(sorted(targets))
                row["moment_rank"] = moment_rank
                row["video_rank"] = video_rank
            rows.append(row)
    finally:
        db.close()
        index.close()
        encoder.close()

    positives = [r for r in rows if "cluster" in r]
    absent = [r for r in rows if "cluster" not in r]

    def _units(subset: Sequence[Mapping[str, Any]]) -> list[tuple[str, Any]]:
        return [(r["cluster"], (r["moment_rank"], r["video_rank"])) for r in subset]

    out: dict[str, Any] = {
        "settings": dict(variant),
        "all_positive": summarize_positive_queries(_units(positives)),
        "by_kind": {
            kind: summarize_positive_queries(_units([r for r in positives if r["kind"] == kind]))
            for kind in ("category", "attribute")
        },
    }
    pos_scores = [r["top1_score"] for r in positives]
    neg_scores = [r["top1_score"] for r in absent]
    if frozen_threshold is not None:
        threshold, source = frozen_threshold, "chosen on dev"
    elif split == "dev":
        threshold = threshold_for_false_accept_rate(
            [s for s in neg_scores if s is not None], max_far
        )
        source = f"chosen on these dev absent queries for false-accept rate <= {max_far}"
    else:
        raise ValueError("the test split needs a threshold chosen on dev")
    out["no_confident_match"] = {
        "threshold_calibrated_score": threshold,
        "threshold_source": source,
        "absent_queries": len(absent),
        "false_accept_rate": round(accept_rate(neg_scores, threshold), 4),
        "false_accepts": [
            r["text"]
            for r in absent
            if r["top1_score"] is not None and r["top1_score"] >= threshold
        ],
        "positive_accept_rate": round(accept_rate(pos_scores, threshold), 4),
        "auroc_positive_vs_absent_top1": auroc(
            [s for s in pos_scores if s is not None], [s for s in neg_scores if s is not None]
        ),
    }
    out["queries"] = rows
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--profile",
        choices=sorted(common.PROFILES),
        default="default",
        help="PipelineConfig factory the overrides are applied to",
    )
    parser.add_argument("--pipeline-json", type=json.loads, default={})
    parser.add_argument("--tracker-json", type=json.loads, default={})
    parser.add_argument("--grounder-json", type=json.loads, default={})
    parser.add_argument(
        "--variants-json",
        type=json.loads,
        default={"default": {}},
        help='scoring variants: {"name": {"index": {...}, "text_encoder": {...}}}',
    )
    parser.add_argument("--max-far", type=float, default=0.10)
    parser.add_argument(
        "--threshold-from",
        type=Path,
        default=None,
        help="dev artifact to take each variant's no-confident-match threshold from",
    )
    args = parser.parse_args()

    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")
    if (args.split == "test") != (args.threshold_from is not None):
        parser.error("--threshold-from is required for --split test and not allowed for dev")

    frozen: dict[str, float] = {}
    if args.threshold_from is not None:
        dev_report = json.loads(args.threshold_from.read_text(encoding="utf-8"))
        if dev_report["split"] != "dev":
            parser.error(f"{args.threshold_from} is not a dev artifact")
        for name in args.variants_json:
            if name not in dev_report["variants"]:
                parser.error(f"variant '{name}' has no threshold in {args.threshold_from}")
            frozen[name] = dev_report["variants"][name]["no_confident_match"][
                "threshold_calibrated_score"
            ]

    cv2.setNumThreads(1)
    t0 = time.perf_counter()
    split = common.load_split()
    names = sorted(split["dev"] + split["test"])
    sequences = {name: common.load_sequence(name) for name in names}
    query_file = common.load_queries()
    queries = [q for q in query_file["queries"] if q["split"] == args.split]
    vocabulary = tuple(query_file["index_vocabulary"])

    grounder = common.CachedGrounder(
        kwargs=args.grounder_json,
        device=args.device,
        cache_path=common.CACHE_DIR / "detections.sqlite3",
    )
    encoder = common.CachedEncoder(
        device=args.device, cache_path=common.CACHE_DIR / "embeddings.sqlite3"
    )
    with common.scratch_dir() as tmp:
        db_path = Path(tmp) / "index.sqlite3"
        try:
            index_stats = _build_index(
                db_path,
                sequences,
                args=args,
                grounder=grounder,
                encoder=encoder,
                vocabulary=vocabulary,
            )
        finally:
            grounder.close()
            encoder.close()
        variants = {
            name: _score_variant(
                db_path,
                sequences,
                queries,
                variant=variant,
                device=args.device,
                split=args.split,
                max_far=args.max_far,
                frozen_threshold=frozen.get(name),
            )
            for name, variant in args.variants_json.items()
        }

    report: dict[str, Any] = {
        "benchmark": "davis2017-val text->moment retrieval",
        "split": args.split,
        "provenance": common.provenance(),
        "protocol": {
            "indexed_videos": len(names),
            "index_vocabulary": list(vocabulary),
            "pipeline": "HotPathPipeline, sync grounding",
            "profile": args.profile,
            "overrides": {
                "pipeline": args.pipeline_json,
                "tracker": args.tracker_json,
                "grounder": args.grounder_json,
            },
            "device": args.device,
            "ranking": f"top {TOP_K_TRACKS} tracks, deduplicated by track",
            "moment_hit": (
                f"target video and IoU >= {IOU_THRESHOLD} between the box of the returned "
                "observation and the tight box of a target object's GT mask in that frame"
            ),
            "ci": (
                "95% percentile bootstrap, 10000 resamples of query groups sharing a "
                "target-video set, seed 0"
            ),
            "queries": query_file["authorship"],
        },
        "index": index_stats,
        "variants": variants,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    common.write_artifact(args.out, report)
    summary = {
        name: {
            "all_positive": v["all_positive"],
            "no_confident_match": v["no_confident_match"],
        }
        for name, v in variants.items()
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
