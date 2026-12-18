"""Checks that the OWLv2 paths agree on vocabulary competition, with a JSON artifact.

`trt`: the TensorRT FP16 single-copy path against the PyTorch BF16 path, on every 7th frame of four
DAVIS sequences: boxes are matched by IoU and label, and the margins compared (accuracy numbers of
STATUS 2.15 are PyTorch BF16, latency numbers TensorRT FP16).
`cache`: boxes, scores, objectness and margins of 20 frames in a process that encodes the distractor
pool and in one that reads it from the per-revision cache must be bitwise equal; the output of
the two processes is hashed and compared.

    PYTHONPATH=src:. python -m eval.check_vocab_competition_paths trt --out <new.json>
    PYTHONPATH=src:. python -m eval.check_vocab_competition_paths cache --out <new.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from eval import davis_quality_common as common

SEQUENCES = ("bike-packing", "cows", "dogs-scale", "horsejump-high")


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def trt(out: Path) -> None:
    prompts = tuple(common.load_queries()["index_vocabulary"])
    torch_ad = common.owlv2_grounder(device="cuda:0", compute_objectness=True)
    trt_ad = common.owlv2_grounder(
        device="cuda:0", engine="owlv2_vision_fp16.engine", compute_objectness=True
    )
    for adapter in (torch_ad, trt_ad):
        adapter.enable_vocab_competition()
    diffs: list[float] = []
    agree = n_torch = n_trt = 0
    for name in SEQUENCES:
        seq = common.load_sequence(name)
        for i in range(0, len(seq.frame_paths), 7):
            frame = seq.read_frame(i)
            ref = torch_ad.ground(frame, prompts, score_threshold=0.10)
            got = trt_ad.ground(frame, prompts, score_threshold=0.10)
            n_torch += len(ref)
            n_trt += len(got)
            for a in got:
                match = next(
                    (b for b in ref if b.label == a.label and _iou(a.xyxy, b.xyxy) > 0.9), None
                )
                if match is None or a.margin is None or match.margin is None:
                    continue
                diffs.append(a.margin - match.margin)
                agree += (a.margin >= 0) == (match.margin >= 0)
    d = np.asarray(diffs)
    report: dict[str, Any] = {
        "check": "TensorRT FP16 single-copy path vs PyTorch BF16 path, vocabulary competition",
        "provenance": common.provenance(),
        "fast_path_used": trt_ad._fast_executor is not None and not trt_ad._fast_path_failed,
        "sequences": list(SEQUENCES),
        "frames": "every 7th frame",
        "boxes_pytorch": n_torch,
        "boxes_trt": n_trt,
        "matched": len(diffs),
        "margin_sign_agreement": round(agree / len(diffs), 4),
        "margin_diff_mean": round(float(d.mean()), 4),
        "margin_abs_diff_median": round(float(np.median(np.abs(d))), 4),
        "margin_abs_diff_p95": round(float(np.percentile(np.abs(d), 95)), 4),
    }
    common.write_artifact(out, report)
    print(json.dumps(report, indent=2))


def _digest_run() -> None:
    from ov_analytics.adapters.owlv2 import Owlv2Adapter

    prompts = tuple(common.load_queries()["index_vocabulary"])
    adapter = Owlv2Adapter(device="cuda:0", compute_objectness=True)
    adapter.enable_vocab_competition()
    adapter.load()
    seq = common.load_sequence("bike-packing")
    digest = hashlib.sha256()
    for i in range(0, 60, 3):
        for d in adapter.ground(seq.read_frame(i), prompts, score_threshold=0.10):
            digest.update(json.dumps([d.xyxy, d.conf, d.label, d.margin, d.objectness]).encode())
    print(json.dumps({"digest": digest.hexdigest(), "revision": adapter._text_encoder_revision()}))


def cache(out: Path) -> None:
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "OV_ANALYTICS_CACHE_DIR": tmp}
        for label in ("encodes the pool", "reads the cache", "reads the cache again"):
            files_before = len(list(Path(tmp).rglob("*.npy")))
            proc = subprocess.run(
                [sys.executable, "-m", "eval.check_vocab_competition_paths", "_digest"],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
            result = json.loads(proc.stdout.strip().splitlines()[-1])
            runs.append({"process": label, "cache_files_before": files_before, **result})
    report = {
        "check": "encoded distractor pool: cache miss vs cache hit give bitwise equal output",
        "provenance": common.provenance(),
        "frames": 20,
        "runs": runs,
        "bitwise_equal": len({r["digest"] for r in runs}) == 1,
    }
    common.write_artifact(out, report)
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("trt", "cache", "_digest"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "_digest":
        _digest_run()
        return
    if args.out is None:
        parser.error("--out is required")
    {"trt": trt, "cache": cache}[args.mode](args.out)


if __name__ == "__main__":
    main()
