"""Cache the raw OWLv2 class-head output of dev frames for offline replay of vocabulary competition.

For every frame the real adapter's vision tower and class head run once, and the patches whose best
score over any of the prompt vocabularies is at least FLOOR are kept with their pixel box, their
objectness, their logits for each vocabulary and their logits against the whole distractor pool
(all computed by the model's own `class_predictor`, in the adapter's dtype, on the full patch grid).
`eval/vocab_competition_replay.py` then applies any pool, exclusion rule and margin to these
arrays and runs the real `HotPathPipeline` on the result. Used to choose configurations only; every
reported number comes from the real adapter.

    PYTHONPATH=src:. python -m eval.vocab_competition_dump --out <dir> [--split dev] [--shard i/n]
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

from eval import davis_quality_common as common
from eval.bench_davis_absent_prompts import ABSENT_PROMPTS
from ov_analytics.adapters import owlv2 as owl
from ov_analytics.adapters import vocab_competition as vc

FLOOR = 0.10
SYNONYM_PROMPTS = (
    "a man",
    "an automobile",
    "a pushbike",
    "a motorbike",
    "a puppy",
    "a pony",
    "a bull",
    "a dromedary",
    "a billy goat",
    "a hog",
    "a trout",
    "a sparrow",
    "a carton",
    "a rucksack",
    "a rifle",
)
UNSEEN_PROMPTS = (
    "bear",
    "boat",
    "bus",
    "elephant",
    "koala",
    "airplane",
    "rhino",
    "sheep",
    "ball",
    "tractor",
    "train",
    "lizard",
    "person",
    "car",
    "dog",
)


def vocabularies() -> dict[str, tuple[str, ...]]:
    return {
        "main": tuple(common.load_queries()["index_vocabulary"]),
        "absent": ABSENT_PROMPTS,
        "syn": SYNONYM_PROMPTS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument(
        "--split-file", type=Path, default=common.SPLIT_PATH.with_name("split_recall.json")
    )
    parser.add_argument("--shard", default="0/1", help="i/n: process every n-th video from i")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))

    adapter = owl.Owlv2Adapter(device="cuda:0", compute_objectness=True)
    vocab = vocabularies()
    if not (args.out / "text.npz").exists():
        np.savez(args.out / "text.npz", **adapter.competition_text(vocab))
        (args.out / "meta.json").write_text(
            json.dumps(
                {
                    "vocab": {k: list(v) for k, v in vocab.items()},
                    "pool": list(vc.load_pool("full").names),
                    "floor": FLOOR,
                }
            )
        )
    names = sorted(common.load_split(args.split_file)[args.split])[shard_i::shard_n]
    if args.limit:
        names = names[: args.limit]
    t0 = time.perf_counter()
    for name in names:
        out_path = args.out / f"{name}.npz"
        if out_path.exists():
            continue
        seq = common.load_sequence(name)
        cols: dict[str, list[np.ndarray]] = {}
        crcs = []
        h = w = 0
        for idx in range(len(seq.frame_paths)):
            frame = seq.read_frame(idx)
            h, w = frame.shape[:2]
            crcs.append(zlib.crc32(frame.tobytes()))
            patches = adapter.competition_patches(frame, vocab, floor=FLOOR)
            n = len(patches["obj"])
            cols.setdefault("frame", []).append(np.full(n, idx, dtype=np.int32))
            for key, value in patches.items():
                cols.setdefault(key, []).append(value)
        np.savez(
            out_path,
            crc=np.array(crcs, dtype=np.uint32),
            hw=np.array([h, w]),
            **{k: np.concatenate(v) for k, v in cols.items()},
        )
        print(f"{name} {len(crcs)} frames ({time.perf_counter() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
