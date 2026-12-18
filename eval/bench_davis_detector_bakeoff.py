"""Open-vocabulary detector bake-off on the DAVIS recall protocol.

`run` measures one detector: every frame of a split with the 15-prompt index vocabulary and again
with the 10 absent-class prompts, stored as per-video score histograms, plus `ground()` latency and
peak memory on the runtime that detector was run on. `compare` applies section C of
`eval/davis_quality/selection_rule_infer.json` to the stored runs.

    PYTHONPATH=src:. python -m eval.bench_davis_detector_bakeoff run \
        --detector owlv2_base_trt --split dev --out <new.json>
    PYTHONPATH=src:. python -m eval.bench_davis_detector_bakeoff compare \
        --reference <ref.json> --candidates <a.json> <b.json> --out <new.json>

OmDet-Turbo needs `timm`, which is not a dependency of this project; run it from an environment
that has it.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eval import davis_quality_common as common
from eval.bench_davis_absent_prompts import ABSENT_PROMPTS
from ov_analytics.adapters import owlv2
from ov_analytics.adapters.grounding_dino import HfZeroShotGrounder
from ov_analytics.eval_metrics import detector_curves as curves

SPLIT = common.SPLIT_PATH.with_name("split_recall.json")
FLOOR = 0.02
REFERENCE_THRESHOLD = 0.18


def _hf(model_id: str, revision: str) -> Callable[[], Any]:
    return lambda: HfZeroShotGrounder(model_id, revision=revision)


DETECTORS: dict[str, dict[str, Any]] = {
    "owlv2_base_trt": {
        "model": "google/owlv2-base-patch16-ensemble",
        "license": "Apache-2.0",
        "runtime": "TensorRT 10.16 FP16 vision engine (square 960), PyTorch BF16 heads",
        "factory": lambda: common.owlv2_grounder(
            device="cuda:0", engine="owlv2_vision_fp16.engine", fast_path=False
        ),
    },
    "owlv2_base_pytorch": {
        "model": "google/owlv2-base-patch16-ensemble",
        "license": "Apache-2.0",
        "runtime": "PyTorch BF16 eager",
        "factory": owlv2.Owlv2Adapter,
    },
    "owlv2_large_pytorch": {
        "model": "google/owlv2-large-patch14-ensemble",
        "revision": "95e26936e865f87db1742128404b3c035d47d89d",
        "license": "Apache-2.0",
        "runtime": "PyTorch BF16 eager",
        "factory": lambda: owlv2.Owlv2Adapter(model_id="google/owlv2-large-patch14-ensemble"),
    },
    "mm_grounding_dino_tiny": {
        "model": "openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det",
        "revision": "ef2053aa1e0cc9d9cee1df31ca919ee9aae4fc8e",
        "license": "Apache-2.0",
        "runtime": "PyTorch FP32 weights, BF16 autocast, eager",
        "factory": _hf(
            "openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det",
            "ef2053aa1e0cc9d9cee1df31ca919ee9aae4fc8e",
        ),
    },
    "llmdet_tiny": {
        "model": "iSEE-Laboratory/llmdet_tiny",
        "revision": "d05199165a19320a9236396e20fca0a5e065189c",
        "license": "Apache-2.0",
        "runtime": "PyTorch FP32 weights, BF16 autocast, eager",
        "factory": _hf("iSEE-Laboratory/llmdet_tiny", "d05199165a19320a9236396e20fca0a5e065189c"),
    },
    "omdet_turbo_tiny": {
        "model": "omlab/omdet-turbo-swin-tiny-hf",
        "revision": "0baefcd002897ce30b1f5e840591fe0e7b99d3fb",
        "license": "Apache-2.0",
        "runtime": "PyTorch FP32 weights, BF16 autocast, eager",
        "factory": _hf(
            "omlab/omdet-turbo-swin-tiny-hf", "0baefcd002897ce30b1f5e840591fe0e7b99d3fb"
        ),
    },
}


def run(args: argparse.Namespace) -> None:
    spec = DETECTORS[args.detector]
    vocabulary = tuple(common.load_queries()["index_vocabulary"])
    names = sorted(common.load_split(SPLIT)[args.split])
    probe = owlv2.CudaProbe()
    probe.synchronize()
    device_before = probe.used_device_memory_mb()
    grounder = spec["factory"]()
    warmup = common.load_sequence(names[0]).read_frame(0)
    for prompts in (ABSENT_PROMPTS, vocabulary):
        for _ in range(5):
            grounder.ground(warmup, prompts, score_threshold=FLOOR)
    probe.reset_peak_memory()

    latency_ms: list[float] = []
    per_video: dict[str, dict[str, Any]] = {}
    device_peak = 0.0
    t_start = time.perf_counter()
    for name in names:
        sequence = common.load_sequence(name)
        tp = np.zeros(curves.SCORE_BINS + 1, dtype=np.int64)
        fp = np.zeros_like(tp)
        gt_count = 0
        for idx in range(len(sequence.frame_paths)):
            frame = sequence.read_frame(idx)
            t0 = time.perf_counter()
            found = grounder.ground(frame, vocabulary, score_threshold=FLOOR)
            latency_ms.append((time.perf_counter() - t0) * 1e3)
            gt = list(sequence.gt[idx].values())
            gt_count += len(gt)
            for score, hit in curves.match_frame(gt, [(d.conf, d.xyxy) for d in found]):
                (tp if hit else fp)[curves.score_bin(score)] += 1
        device_peak = max(device_peak, probe.used_device_memory_mb() - device_before)
        per_video[name] = {
            "frames": len(sequence.frame_paths),
            "gt": gt_count,
            "tp": curves.to_sparse(tp),
            "fp": curves.to_sparse(fp),
            "absent": {},
        }
        print(f"{args.detector} {name} ({time.perf_counter() - t_start:.0f} s)", flush=True)
    torch_peak = probe.peak_memory_mb()
    for name in names:
        sequence = common.load_sequence(name)
        absent = np.zeros(curves.SCORE_BINS + 1, dtype=np.int64)
        for idx in range(len(sequence.frame_paths)):
            for det in grounder.ground(
                sequence.read_frame(idx), ABSENT_PROMPTS, score_threshold=FLOOR
            ):
                absent[curves.score_bin(det.conf)] += 1
        per_video[name]["absent"] = curves.to_sparse(absent)

    arr = np.asarray(latency_ms)
    report = {
        "benchmark": "davis2017-trainval open-vocabulary detector bake-off, one detector",
        "detector": args.detector,
        "split": args.split,
        "provenance": common.provenance(SPLIT),
        "model": {k: spec[k] for k in ("model", "revision", "license") if k in spec},
        "runtime": spec["runtime"],
        "environment": {"gpu": probe.device_name, "torch": probe.torch_version},
        "protocol": {
            "vocabulary": list(vocabulary),
            "absent_prompts": list(ABSENT_PROMPTS),
            "score_floor": FLOOR,
            "matching": "class-agnostic, greedy in descending score order, IoU >= 0.5",
            "postprocessing": "filter_and_nms_detections with its defaults, for every detector",
        },
        "latency_ground_ms": {
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "mean": round(float(arr.mean()), 2),
            "calls": len(latency_ms),
            "note": "one pass, detectors run one after another, not interleaved",
        },
        "memory_mb": {
            "torch_peak_allocated": round(torch_peak, 1),
            "device_in_use_increase": round(device_peak, 1),
        },
        "per_video": per_video,
    }
    common.write_artifact(args.out, report)


def compare(args: argparse.Namespace) -> None:
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    ref_videos = curves.videos_from_json(reference["per_video"])
    ref_bin = curves.score_bin(REFERENCE_THRESHOLD)
    ref_point = curves.operating_point(ref_videos, ref_bin)
    p0 = ref_point["precision"]
    rows: dict[str, Any] = {}
    for path in (args.reference, *args.candidates):
        artifact = json.loads(path.read_text(encoding="utf-8"))
        for key in ("split",):
            if artifact[key] != reference[key]:
                raise ValueError(f"{path} differs from the reference in {key}")
        videos = curves.videos_from_json(artifact["per_video"])
        total = curves.pooled(videos)
        recall, threshold_bin = curves.recall_at_precision(total.tp, total.fp, total.gt, p0)
        row: dict[str, Any] = {
            "runtime": artifact["runtime"],
            "model": artifact["model"],
            "latency_ground_ms": artifact["latency_ground_ms"],
            "memory_mb": artifact["memory_mb"],
            "recall_at_p0": round(recall, 4),
            "threshold_at_p0": None if threshold_bin is None else threshold_bin / curves.SCORE_BINS,
            "recall_at_precision": {
                f"{p:.1f}": round(curves.recall_at_precision(total.tp, total.fp, total.gt, p)[0], 4)
                for p in (0.3, 0.4, 0.5, 0.6, 0.7)
            },
            "max_recall_at_score_floor": round(float(total.tp.sum() / total.gt), 4),
            "curve": [
                {"threshold": b / curves.SCORE_BINS, **curves.operating_point(videos, b)}
                for b in range(20, 801, 20)
            ],
        }
        if threshold_bin is not None:
            row["at_threshold_at_p0"] = curves.operating_point(videos, threshold_bin)
        if path != args.reference:
            delta = curves.paired_recall_at_precision_delta(ref_videos, videos, p0)
            row["recall_at_p0_delta_vs_reference"] = delta
            absent_ok = threshold_bin is not None and (
                row["at_threshold_at_p0"]["false_boxes_per_frame_absent_prompts"]
                <= ref_point["false_boxes_per_frame_absent_prompts"] + 0.02
            )
            row["rule"] = {
                "point_delta_at_least_0.030": delta["delta"] >= 0.030,
                "interval_above_zero": delta["ci95"][0] > 0.0,
                "absent_prompts_ok": absent_ok,
                "memory_ok": artifact["memory_mb"]["device_in_use_increase"] <= 6656,
            }
            row["winner"] = all(row["rule"].values())
        rows[artifact["detector"]] = row
    report = {
        "benchmark": "davis2017-trainval open-vocabulary detector bake-off, comparison",
        "split": reference["split"],
        "provenance": common.provenance(SPLIT),
        "selection_rule": "eval/davis_quality/selection_rule_infer.json, section C",
        "reference": {
            "detector": reference["detector"],
            "threshold": REFERENCE_THRESHOLD,
            **ref_point,
        },
        "p0": p0,
        "detectors": rows,
    }
    common.write_artifact(args.out, report)
    print(f"P0 = {p0:.4f}  reference {ref_point}")
    for name, row in rows.items():
        line = {
            "recall@P0": row["recall_at_p0"],
            "thr": row["threshold_at_p0"],
            "delta": row.get("recall_at_p0_delta_vs_reference"),
            "absent": row.get("at_threshold_at_p0", {}).get("false_boxes_per_frame_absent_prompts"),
            "winner": row.get("winner"),
        }
        print(name, json.dumps(line))


def compare_test(args: argparse.Namespace) -> None:
    """Section D for a winner under C: both detectors at thresholds frozen on dev."""
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    winner = selection["C_detector_bake_off"]
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    if (reference["detector"], reference["split"]) != ("owlv2_base_trt", "test"):
        raise ValueError("--reference must be the owlv2_base_trt run on the test split")
    if (candidate["detector"], candidate["split"]) != (winner["winner"], "test"):
        raise ValueError("--candidate must be the selected detector's run on the test split")
    threshold = float(winner["threshold"])
    deltas = curves.paired_fixed_threshold_deltas(
        curves.videos_from_json(reference["per_video"]),
        curves.score_bin(REFERENCE_THRESHOLD),
        curves.videos_from_json(candidate["per_video"]),
        curves.score_bin(threshold),
    )
    absent = deltas["false_boxes_per_frame_absent_prompts"]
    pipeline_absent = curves.paired_rate_delta(
        *(
            {
                name: (int(row["boxes"]), int(row["frames"]))
                for name, row in json.loads(path.read_text(encoding="utf-8"))["results"]["default"][
                    "per_sequence"
                ].items()
            }
            for path in (args.reference_pipeline_absent, args.candidate_pipeline_absent)
        )
    )
    holds = {
        "recall_interval_above_zero": deltas["recall"]["ci95"][0] > 0.0,
        "precision_not_lower_beyond_noise": deltas["precision"]["ci95"][1] >= 0.0,
        "absent_prompts_within_0.02": absent["delta"] <= 0.02,
    }
    report = {
        "benchmark": "davis2017-trainval open-vocabulary detector bake-off, held-out test",
        "provenance": common.provenance(SPLIT),
        "selection": str(args.selection.name),
        "thresholds": {"owlv2_base_trt": REFERENCE_THRESHOLD, winner["winner"]: threshold},
        "bootstrap": "paired over videos, 10000 resamples, seed 0, 95% percentile interval",
        "deltas": deltas,
        "pipeline_false_boxes_per_frame_absent_prompts": pipeline_absent,
        "criteria": holds,
        "holds": all(holds.values()),
        "latency_ground_ms": {
            d["detector"]: d["latency_ground_ms"] for d in (reference, candidate)
        },
        "memory_mb": {d["detector"]: d["memory_mb"] for d in (reference, candidate)},
    }
    common.write_artifact(args.out, report)
    summary = {
        "deltas": deltas,
        "pipeline_absent": pipeline_absent,
        "criteria": holds,
        "holds": report["holds"],
    }
    print(json.dumps(summary, indent=2))


def main() -> None:
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--detector", choices=sorted(DETECTORS), required=True)
    p_run.add_argument("--split", choices=("dev", "test"), required=True)
    p_run.add_argument("--out", type=Path, required=True)
    p_run.set_defaults(fn=run)
    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--reference", type=Path, required=True)
    p_cmp.add_argument("--candidates", type=Path, nargs="+", required=True)
    p_cmp.add_argument("--out", type=Path, required=True)
    p_cmp.set_defaults(fn=compare)
    p_test = sub.add_parser("compare-test")
    p_test.add_argument("--selection", type=Path, required=True)
    p_test.add_argument("--reference", type=Path, required=True)
    p_test.add_argument("--candidate", type=Path, required=True)
    p_test.add_argument("--reference-pipeline-absent", type=Path, required=True)
    p_test.add_argument("--candidate-pipeline-absent", type=Path, required=True)
    p_test.add_argument("--out", type=Path, required=True)
    p_test.set_defaults(fn=compare_test)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")
    args.fn(args)


if __name__ == "__main__":
    main()
