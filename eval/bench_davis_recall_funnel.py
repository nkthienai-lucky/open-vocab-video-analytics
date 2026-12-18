"""Where ground-truth boxes are lost between OWLv2 and the emitted tracks.

Runs OWLv2 once per frame at a low score floor without NMS, then re-scores the same frames with
stages of the synchronous pipeline switched on one at a time: score threshold, adapter NMS, spawn
threshold, tentative confirmation, keyframe stride and motion gate. Raw rungs score detector boxes
on every frame; tracker rungs run the real `HotPathPipeline` on detections derived from the same
cache. The `default` rung must reproduce the tracking benchmark's counts.

    PYTHONPATH=src:. python -m eval.bench_davis_recall_funnel --split dev --out <new.json>
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eval import davis_quality_common as common
from ov_analytics.adapters.owlv2 import filter_and_nms_detections
from ov_analytics.eval_metrics.tracking_eval import (
    TrackingCounts,
    score_tracking_sequence,
    summarize_tracking,
)
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.schemas import OpenVocabDetection

FLOOR = 0.05
RAW_KWARGS: dict[str, Any] = {
    "iou_nms": 1.0,
    "class_agnostic_nms_iou": 1.0,
    "same_class_nested_area_ratio": 0.0,
    "min_box_area_px": 0.0,
    "max_box_area_ratio": 1.0,
    "max_detections": 4000,
}

RAW_RUNGS: dict[str, dict[str, Any]] = {
    "owlv2_0.05_no_nms": {"threshold": 0.05, "nms": None},
    "owlv2_0.05": {"threshold": 0.05, "nms": {}},
    "owlv2_0.10": {"threshold": 0.10, "nms": {}},
    "owlv2_0.18": {"threshold": 0.18, "nms": {}},
    "owlv2_0.18_no_cross_class_nms": {
        "threshold": 0.18,
        "nms": {"class_agnostic_nms_iou": 1.0},
    },
    "owlv2_0.30": {"threshold": 0.30, "nms": {}},
}

_EVERY_FRAME: dict[str, Any] = {
    "keyframe_interval": 1,
    "adaptive_keyframe_stride": False,
    "motion_gate": {"enabled": False},
}
TRACKER_RUNGS: dict[str, dict[str, dict[str, Any]]] = {
    "tracker_every_frame_open": {
        "pipeline": _EVERY_FRAME,
        "tracker": {"activation_thres": 0.18, "high_conf": 0.18, "min_consecutive_frames": 1},
    },
    "tracker_every_frame_no_confirmation": {
        "pipeline": _EVERY_FRAME,
        "tracker": {"min_consecutive_frames": 1},
    },
    "tracker_every_frame": {"pipeline": _EVERY_FRAME, "tracker": {}},
    "tracker_stride_no_gate": {"pipeline": {"motion_gate": {"enabled": False}}, "tracker": {}},
    "default": {"pipeline": {}, "tracker": {}},
    "default_class_aware_tracks": {"pipeline": {"class_aware_tracks": True}, "tracker": {}},
}


class DerivedGrounder:
    """Serves `ground()` at any threshold >= FLOOR from one cached low-threshold, no-NMS pass."""

    estimated_vram_mb = 0

    def __init__(self, raw: common.CachedGrounder) -> None:
        self._raw = raw

    def candidates(self, frame_bgr: np.ndarray, prompts: Sequence[str]) -> list[OpenVocabDetection]:
        return self._raw.ground(frame_bgr, prompts, score_threshold=FLOOR)

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        if score_threshold < FLOOR:
            raise ValueError(f"score_threshold {score_threshold} is below the cached floor {FLOOR}")
        kept = [d for d in self.candidates(frame_bgr, prompts) if d.conf >= score_threshold]
        h, w = frame_bgr.shape[:2]
        return filter_and_nms_detections(kept, (w, h))


class _NullEncoder:
    """Boxes do not depend on embeddings, so the funnel does not run SigLIP 2."""

    estimated_vram_mb = 0
    dim = 768

    def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> Any:
        out = np.zeros((len(crops_bgr), self.dim), dtype=np.float32)
        out[:, 0] = 1.0
        return out


def _raw_boxes(
    candidates: Sequence[OpenVocabDetection],
    frame_wh: tuple[int, int],
    rung: Mapping[str, Any],
) -> list[tuple[int, tuple[float, float, float, float]]]:
    kept = [d for d in candidates if d.conf >= rung["threshold"]]
    if rung["nms"] is not None:
        kept = filter_and_nms_detections(kept, frame_wh, **rung["nms"])
    return [(i, d.xyxy) for i, d in enumerate(kept)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev",), required=True)
    parser.add_argument(
        "--split-file",
        type=Path,
        default=common.SPLIT_PATH.with_name("split_recall.json"),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")

    cv2.setNumThreads(1)
    t0 = time.perf_counter()
    names = sorted(common.load_split(args.split_file)[args.split])
    vocabulary = tuple(common.load_queries()["index_vocabulary"])
    raw = common.CachedGrounder(
        kwargs=RAW_KWARGS,
        device=args.device,
        cache_path=common.CACHE_DIR / "detections_raw.sqlite3",
    )
    grounder = DerivedGrounder(raw)
    counts: dict[str, dict[str, TrackingCounts]] = {
        rung: {} for rung in (*RAW_RUNGS, *TRACKER_RUNGS)
    }
    try:
        for name in names:
            sequence = common.load_sequence(name)
            frames: dict[str, list[Any]] = {rung: [] for rung in RAW_RUNGS}
            for idx in range(len(sequence.frame_paths)):
                image = sequence.read_frame(idx)
                h, w = image.shape[:2]
                candidates = grounder.candidates(image, vocabulary)
                for rung, spec in RAW_RUNGS.items():
                    frames[rung].append((sequence.gt[idx], _raw_boxes(candidates, (w, h), spec)))
            for rung, rows in frames.items():
                counts[rung][name] = score_tracking_sequence(rows, iou_threshold=0.5)
            for rung, rung_spec in TRACKER_RUNGS.items():
                config = common.build_pipeline_config(
                    name,
                    lag=0,
                    pipeline_overrides={**rung_spec["pipeline"], "enable_reid_recovery": False},
                    tracker_overrides=rung_spec["tracker"],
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
                            vocabulary=vocabulary,
                        )
                    finally:
                        index.close()
                counts[rung][name] = score_tracking_sequence(
                    list(zip(sequence.gt, emitted, strict=True)), iou_threshold=0.5
                )
            print(f"{name} done ({time.perf_counter() - t0:.0f}s)", flush=True)
    finally:
        raw.close()

    rungs: dict[str, Any] = {}
    for rung, per_sequence in counts.items():
        summary = summarize_tracking(per_sequence, n_boot=2000)
        summary.pop("per_sequence")
        summary.pop("id_switches")
        summary.pop("id_switches_per_1k_gt")
        summary.pop("mota")
        rungs[rung] = summary
        print(
            f"{rung:38s} recall {summary['recall']['value']:.3f}  "
            f"precision {summary['precision']['value']:.3f}  "
            f"fp/frame {summary['fp_per_frame']['value']:.2f}"
        )
    report = {
        "benchmark": "davis2017-trainval recall funnel, synchronous path",
        "split": args.split,
        "provenance": common.provenance(args.split_file),
        "protocol": {
            "vocabulary": list(vocabulary),
            "matching": "class-agnostic, IoU >= 0.5, every frame",
            "raw_rungs": RAW_RUNGS,
            "tracker_rungs": TRACKER_RUNGS,
            "note": (
                "Raw rungs match detector boxes of each frame one-to-one. Tracker rungs run "
                "HotPathPipeline without Re-ID and with a constant encoder; neither changes boxes."
            ),
        },
        "rungs": rungs,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    common.write_artifact(args.out, report)


if __name__ == "__main__":
    main()
