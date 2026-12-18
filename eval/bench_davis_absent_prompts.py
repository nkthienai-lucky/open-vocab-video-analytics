"""False tracks when none of the prompted classes is in the video.

The tracking benchmark matches boxes class-agnostically, so it cannot see a track that sits on a
real object under the wrong label. Here the pipeline is prompted only with classes that are not in
the selected videos: every emitted track box is a false alarm. `search_without_recovery` is the
search profile with only objectness recovery switched off, to attribute the difference.

    PYTHONPATH=src:. python -m eval.bench_davis_absent_prompts --split dev --out <new.json>
    PYTHONPATH=src:. python -m eval.bench_davis_absent_prompts --split test \
        --split-file eval/davis_quality/split_recall.json --out <new.json>
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eval import davis_quality_common as common
from ov_analytics.index.semantic_store import SemanticVideoIndex

ABSENT_PROMPTS = (
    "an elephant",
    "a giraffe",
    "a zebra",
    "a penguin",
    "a piano",
    "a violin",
    "a refrigerator",
    "a microwave oven",
    "a pizza",
    "a submarine",
)

_RECOVERY = {"objectness_recovery": {"enabled": True}}
_COMPETITION = {"vocab_competition": {"enabled": True}}
# What `default` and `search` mean follows `for_open_vocab` and `for_open_vocab_search`. The
# artifacts of STATUS 2.9-2.14 were made when those had no recovery and no competition; their
# `default` is `classic` here and their `search` is `search_without_competition`.
CONFIGS: dict[str, dict[str, Any]] = {
    "classic": {"profile": "classic", "pipeline": {}},
    "default": {"profile": "default", "pipeline": {}},
    "search": {"profile": "search", "pipeline": {}},
    "search_without_competition": {
        "profile": "search",
        "pipeline": {"vocab_competition": {"enabled": False}},
    },
    "search_without_recovery": {
        "profile": "search",
        "pipeline": {
            "objectness_recovery": {"enabled": False},
            "vocab_competition": {"enabled": False},
        },
    },
    # STATUS 2.15: the live candidate and its ablation, defined on `classic` so they do not move
    # with the defaults, and the search profile with competition spelled out.
    "live_c3": {
        "profile": "classic",
        "pipeline": {**_RECOVERY, **_COMPETITION},
        "tracker": {"min_consecutive_frames": 3},
    },
    "default_c": {"profile": "classic", "pipeline": _COMPETITION},
    "search_c": {"profile": "search", "pipeline": _COMPETITION},
}


class _NullEncoder:
    """Emitted boxes do not depend on embeddings once Re-ID is off."""

    estimated_vram_mb = 0
    dim = 768

    def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> Any:
        out = np.zeros((len(crops_bgr), self.dim), dtype=np.float32)
        out[:, 0] = 1.0
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--split-file", type=Path, default=common.SPLIT_PATH)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--configs", nargs="+", choices=sorted(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--grounder-json", type=json.loads, default={})
    parser.add_argument(
        "--prompts-json",
        type=json.loads,
        default=None,
        help="prompts to use instead of the ten English ABSENT_PROMPTS (e.g. their translations)",
    )
    parser.add_argument(
        "--shard",
        default=None,
        metavar="I/N",
        help="run only sequences I, I+N, ... of the sorted split; merge with "
        "eval/merge_davis_shards.py",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")

    cv2.setNumThreads(1)
    names = sorted(common.load_split(args.split_file)[args.split])
    shard = common.parse_shard(args.shard)
    if shard is not None:
        names = names[shard[0] :: shard[1]]
    prompts = tuple(args.prompts_json) if args.prompts_json is not None else ABSENT_PROMPTS
    grounder = common.CachedGrounder(
        kwargs=args.grounder_json,
        device=args.device,
        cache_path=common.CACHE_DIR / "detections.sqlite3",
    )
    results: dict[str, Any] = {}
    try:
        for label in args.configs:
            spec = CONFIGS[label]
            per_sequence: dict[str, dict[str, int]] = {}
            for name in names:
                sequence = common.load_sequence(name)
                config = common.build_pipeline_config(
                    name,
                    lag=0,
                    pipeline_overrides={**spec["pipeline"], "enable_reid_recovery": False},
                    tracker_overrides=spec.get("tracker", {}),
                    profile=spec["profile"],
                )
                with common.scratch_dir() as tmp:
                    index = SemanticVideoIndex(Path(tmp) / "index.sqlite3", max_entries=None)
                    try:
                        emitted = common.run_sequence(
                            sequence,
                            config,
                            lag=0,
                            grounder=grounder,
                            encoder=_NullEncoder(),
                            index=index,
                            vocabulary=prompts,
                        )
                    finally:
                        index.close()
                per_sequence[name] = {
                    "frames": len(emitted),
                    "boxes": sum(len(frame) for frame in emitted),
                    "tracks": len({tid for frame in emitted for tid, _box in frame}),
                }
            frames = sum(row["frames"] for row in per_sequence.values())
            boxes = sum(row["boxes"] for row in per_sequence.values())
            results[label] = {
                "frames": frames,
                "false_boxes": boxes,
                "false_boxes_per_frame": round(boxes / frames, 4),
                "false_tracks": sum(row["tracks"] for row in per_sequence.values()),
                "videos_with_a_false_track": sum(
                    row["tracks"] > 0 for row in per_sequence.values()
                ),
                "per_sequence": per_sequence,
            }
            summary = {k: v for k, v in results[label].items() if k != "per_sequence"}
            print(label, json.dumps(summary), flush=True)
    finally:
        grounder.close()

    report = {
        "benchmark": "davis2017 false tracks under prompts for absent classes",
        "split": f"{args.split} of {args.split_file.name} ({len(names)} videos)",
        "shard": args.shard,
        "provenance": common.provenance(args.split_file),
        "protocol": {
            "vocabulary": list(prompts),
            "lag": 0,
            "configs": {label: CONFIGS[label] for label in args.configs},
            "grounder": args.grounder_json,
            "note": "Re-ID off and a constant encoder; absence of the classes is by construction "
            "of the prompt list and was not checked frame by frame.",
        },
        "results": results,
    }
    common.write_artifact(args.out, report)


if __name__ == "__main__":
    main()
