"""CPU replay of the dev recall protocol from the cache of `eval/vocab_competition_dump.py`.

The real `HotPathPipeline` (tracker, objectness recovery, CMC, adaptive stride, vocabulary
competition filter, scoring) runs unchanged; only the detector is replaced by arrays: patches,
boxes, objectness and the logits the real class head produced for the prompts and for the full
distractor pool. A pool, an exclusion rule and a margin are applied here exactly as
`Owlv2Adapter` applies them. Videos are sharded over processes; results are per-video counts so
paired bootstrap intervals can be computed afterwards. Re-ID is off and the encoder constant, as in
`eval/bench_davis_absent_prompts.py` (they do not change emitted boxes).

    PYTHONPATH=src:. python -m eval.vocab_competition_replay --dump <dir> \
        --specs s.json --out r.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from collections.abc import Mapping, Sequence
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from eval import davis_quality_common as common
from ov_analytics.adapters import vocab_competition as vc
from ov_analytics.adapters.owlv2 import filter_and_nms_detections
from ov_analytics.eval_metrics.moment_retrieval import box_iou
from ov_analytics.eval_metrics.tracking_eval import TrackingCounts, score_tracking_sequence
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.schemas import OpenVocabDetection

RECOVERY = {"objectness_recovery": {"enabled": True}}
COMPETITION = {"vocab_competition": {"enabled": True}}
# `classic` is `for_open_vocab` as it was before this study (STATUS 2.15); the arms are spelled out
# on top of it so they do not move with the defaults. `search_ref` is the search profile without
# competition.
ARMS: dict[str, dict[str, Any]] = {
    "default": {"profile": "classic"},
    "default_c": {"profile": "classic", "pipeline": COMPETITION},
    "live_r2": {"profile": "classic", "pipeline": RECOVERY},
    "live_c2": {"profile": "classic", "pipeline": {**RECOVERY, **COMPETITION}},
    "live_c3": {
        "profile": "classic",
        "pipeline": {**RECOVERY, **COMPETITION},
        "tracker": {"min_consecutive_frames": 3},
    },
    "search_ref": {"profile": "search", "pipeline": {"vocab_competition": {"enabled": False}}},
    "search_c": {"profile": "search", "pipeline": COMPETITION},
}
MAX_MARGIN = 1000.0


class Dump:
    """Cached class-head output of one video."""

    def __init__(self, root: Path, name: str) -> None:
        z = np.load(root / f"{name}.npz")
        self.arrays = {k: z[k] for k in z.files}
        n = len(self.arrays["crc"])
        self.offsets = np.searchsorted(self.arrays["frame"], np.arange(n + 1))
        self.crc_to_idx = {int(c): i for i, c in enumerate(self.arrays["crc"])}
        self.hw = (int(self.arrays["hw"][0]), int(self.arrays["hw"][1]))


class Text:
    """Text-side arrays shared by all videos."""

    def __init__(self, root: Path) -> None:
        z = np.load(root / "text.npz")
        self.bank_unit = z["bank_unit"]
        self.prompt_unit = {k[len("unit_") :]: z[k] for k in z.files if k.startswith("unit_")}
        meta = json.loads((root / "meta.json").read_text())
        self.vocab: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in meta["vocab"].items()}


def allowed_columns(
    text: Text, vocab: str, pool_spec: str, *, similarity: float | None, names: bool
) -> np.ndarray:
    """Columns of the full-pool logits that compete with `vocab` under pool `pool_spec`."""
    pool = vc.load_pool(pool_spec)
    rows = np.asarray(vc.full_pool_rows(pool_spec))
    excluded = (
        vc.excluded_by_name(pool, text.vocab[vocab]) if names else np.zeros(len(pool), dtype=bool)
    )
    if similarity is not None:
        excluded = excluded | vc.excluded_by_similarity(
            text.bank_unit[rows], text.prompt_unit[vocab], similarity
        )
    return np.asarray(rows[~excluded])


class ReplayGrounder:
    estimated_vram_mb = 0

    def __init__(
        self,
        dump: Dump,
        text: Text,
        vocab: str,
        *,
        pool: str,
        similarity: float | None,
        names: bool,
    ) -> None:
        self.dump = dump
        self.vocab = vocab
        self.prompts = text.vocab[vocab]
        self.objectness_on = False
        self.competition_on = False
        self._margin: np.ndarray | None = None
        self._cols = allowed_columns(text, vocab, pool, similarity=similarity, names=names)

    def enable_objectness(self) -> None:
        self.objectness_on = True

    def enable_vocab_competition(self) -> None:
        self.competition_on = True

    def margins(self) -> np.ndarray:
        if self._margin is None:
            a = self.dump.arrays
            z = a[f"l_{self.vocab}"].max(-1)
            if len(self._cols) == 0:
                self._margin = np.full(len(z), MAX_MARGIN, dtype=np.float32)
            else:
                competitor = a["ld"][:, self._cols].max(-1)
                self._margin = np.clip(z - competitor, -MAX_MARGIN, MAX_MARGIN).astype(np.float32)
        return self._margin

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        assert tuple(prompts) == self.prompts, "replay grounder serves one vocabulary"
        d = self.dump
        fidx = d.crc_to_idx[zlib.crc32(frame_bgr.tobytes())]
        sl = slice(int(d.offsets[fidx]), int(d.offsets[fidx + 1]))
        logits = d.arrays[f"l_{self.vocab}"][sl]
        z = logits.max(-1)
        label = logits.argmax(-1)
        conf = (1.0 / (1.0 + np.exp(-z.astype(np.float32)))).astype(np.float32)
        keep = np.nonzero(conf > np.float32(score_threshold))[0]
        h, w = d.hw
        boxes = d.arrays["box"][sl]
        obj = d.arrays["obj"][sl]
        margin = self.margins()[sl] if self.competition_on else None
        out: list[OpenVocabDetection] = []
        for i in keep:
            x1, y1, x2, y2 = (float(v) for v in boxes[i])
            x1, x2 = max(0.0, min(float(w), x1)), max(0.0, min(float(w), x2))
            y1, y2 = max(0.0, min(float(h), y1)), max(0.0, min(float(h), y2))
            if x2 <= x1 or y2 <= y1:
                continue
            out.append(
                OpenVocabDetection(
                    xyxy=(x1, y1, x2, y2),
                    conf=min(1.0, max(0.0, float(conf[i]))),
                    label=self.prompts[int(label[i])],
                    prompt_index=int(label[i]),
                    objectness=min(1.0, max(0.0, float(obj[i]))) if self.objectness_on else None,
                    margin=None if margin is None else float(margin[i]),
                )
            )
        return filter_and_nms_detections(out, (w, h))


class NullEncoder:
    estimated_vram_mb = 0
    dim = 768

    def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> Any:
        out = np.zeros((len(crops_bgr), self.dim), dtype=np.float32)
        out[:, 0] = 1.0
        return out


def run_video(
    name: str, text: Text, root: Path, spec: dict[str, Any], vocab: str, lag: int = 0
) -> tuple[Any, list[list[tuple[int, tuple[float, float, float, float]]]]]:
    import cv2

    cv2.setNumThreads(1)
    arm = ARMS[spec["arm"]]
    seq = common.load_sequence(name)
    grounder = ReplayGrounder(
        Dump(root, name),
        text,
        vocab,
        pool=spec.get("pool", "full"),
        similarity=spec.get("similarity"),
        names=spec.get("names", True),
    )
    config = common.build_pipeline_config(
        name,
        lag=lag,
        pipeline_overrides={
            "enable_reid_recovery": False,
            **arm.get("pipeline", {}),
            **spec.get("pipeline", {}),
        },
        tracker_overrides={**arm.get("tracker", {}), **spec.get("tracker", {})},
        profile=arm["profile"],
    )
    with common.scratch_dir() as tmp:
        index = SemanticVideoIndex(Path(tmp) / "index.sqlite3", max_entries=None)
        try:
            emitted = common.run_sequence(
                seq,
                config,
                lag=lag,
                grounder=grounder,
                encoder=NullEncoder(),
                index=index,
                vocabulary=text.vocab[vocab],
            )
        finally:
            index.close()
    return seq, emitted


def first_alert_delays(
    gt: Sequence[Mapping[int, Any]], emitted: Sequence[Sequence[tuple[int, Any]]]
) -> list[int | None]:
    """Per GT object: frames from its first appearance to the first emitted box that matches it
    (IoU >= 0.5), or None if it is never matched. What a live alert on the object would wait."""
    first: dict[int, int] = {}
    for f, objects in enumerate(gt):
        for obj in objects:
            first.setdefault(obj, f)
    delays: dict[int, int | None] = {obj: None for obj in first}
    for f, (objects, boxes) in enumerate(zip(gt, emitted, strict=True)):
        for obj, box in objects.items():
            if delays[obj] is None and any(box_iou(box, b) >= 0.5 for _, b in boxes):
                delays[obj] = f - first[obj]
    return [delays[obj] for obj in sorted(delays)]


def _task(args: tuple[str, Path, dict[str, Any]]) -> dict[str, Any]:
    name, root, spec = args
    text = Text(root)
    out: dict[str, Any] = {}
    for vocab in spec.get("vocabs", ["main", "absent"]):
        seq, emitted = run_video(name, text, root, spec, vocab)
        if vocab == "absent":
            out[vocab] = {
                "frames": len(emitted),
                "boxes": sum(len(f) for f in emitted),
                "tracks": len({t for f in emitted for t, _ in f}),
            }
        else:
            c: TrackingCounts = score_tracking_sequence(
                list(zip(seq.gt, emitted, strict=True)), iou_threshold=0.5
            )
            out[vocab] = {
                "frames": c.frames,
                "gt": c.gt,
                "tp": c.tp,
                "fp": c.fp,
                "idsw": c.id_switches,
                "alert_delays": first_alert_delays(seq.gt, emitted),
            }
    return {"video": name, "counts": out}


def summarize(videos: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pooled recall, precision, F1, absent tracks and boxes per frame over `videos`."""
    summary: dict[str, Any] = {}
    for vocab in videos[0]["counts"]:
        rows = [v["counts"][vocab] for v in videos]
        if vocab == "absent":
            frames = sum(r["frames"] for r in rows)
            summary[vocab] = {
                "tracks": sum(r["tracks"] for r in rows),
                "videos_with_track": sum(r["tracks"] > 0 for r in rows),
                "boxes_per_frame": round(sum(r["boxes"] for r in rows) / frames, 4),
            }
        else:
            gt = sum(r["gt"] for r in rows)
            tp = sum(r["tp"] for r in rows)
            fp = sum(r["fp"] for r in rows)
            recall = tp / gt
            precision = tp / max(1, tp + fp)
            delays = [d for r in rows for d in r.get("alert_delays", [])]
            alerts: dict[str, Any] = {}
            if delays:
                got = sorted(d for d in delays if d is not None)
                alerts = {
                    "objects": len(delays),
                    "objects_alerted": len(got),
                    "alert_delay_median_frames": float(got[len(got) // 2]) if got else None,
                    "alert_delay_mean_frames": round(sum(got) / len(got), 2) if got else None,
                }
            summary[vocab] = {
                **alerts,
                "recall": round(recall, 4),
                "precision": round(precision, 4),
                "f1": round(2 * recall * precision / max(1e-9, recall + precision), 4),
                "idsw": sum(r["idsw"] for r in rows),
            }
    return summary


def dev_names() -> list[str]:
    split = common.load_split(common.SPLIT_PATH.with_name("split_recall.json"))
    return sorted(split["dev"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--specs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--procs", type=int, default=14)
    parser.add_argument("--videos", nargs="*")
    args = parser.parse_args()
    specs = json.loads(args.specs.read_text())
    names = args.videos or dev_names()
    t0 = time.perf_counter()
    with Pool(args.procs) as pool, args.out.open("a") as fh:
        for spec in specs:
            videos = pool.map(_task, [(n, args.dump, spec) for n in names], chunksize=1)
            summary = summarize(videos)
            fh.write(json.dumps({"spec": spec, "summary": summary, "videos": videos}) + "\n")
            fh.flush()
            parts = []
            for vocab, row in summary.items():
                parts.append(f"{vocab}: " + " ".join(f"{k}={v}" for k, v in row.items()))
            print(
                f"{spec['name']:34s} " + " | ".join(parts) + f"  [{time.perf_counter() - t0:.0f}s]",
                flush=True,
            )


if __name__ == "__main__":
    main()
