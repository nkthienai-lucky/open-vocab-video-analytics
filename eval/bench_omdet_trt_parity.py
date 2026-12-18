"""Production TensorRT OmDet-Turbo grounder against the PyTorch OmDet-Turbo path, on dev frames.

The reference is `OmDetTurboGrounder` (HuggingFace model, BF16 autocast, the path every earlier
accuracy number of STATUS 2.12 to 2.14 came from). Both run through their public `ground()` at the
pipeline threshold, so box clipping, the score map and the shared NMS are part of what is compared.
A detection of one side is matched when the other side has one with the same prompt index and
IoU >= 0.5 (greedy, one to one).

    PYTHONPATH=src:. data/venv-bakeoff/bin/python -m eval.bench_omdet_trt_parity --out <new.json>
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eval import davis_quality_common as common
from ov_analytics.adapters.grounding_dino import OmDetTurboGrounder
from ov_analytics.adapters.omdet_trt import OmdetTurboTrtGrounder, raw_threshold
from ov_analytics.schemas import OpenVocabDetection

THRESHOLD = 0.18
# More class names than the 15 of the index vocabulary, for the label-count sweep.
EXTRA_NAMES = (
    "boat bus chair cat bottle table tv sheep train truck bench bird umbrella suitcase knife "
    "laptop book clock vase scissors giraffe zebra elephant bear skateboard surfboard kite "
    "fork spoon bowl banana apple orange pizza donut cake couch bed toilet sink oven toaster "
    "refrigerator keyboard mouse remote cell_phone microwave potted_plant hair_drier tie "
    "frisbee skis snowboard baseball_bat tennis_racket wine_glass cup sandwich broccoli carrot "
    "hot_dog traffic_light fire_hydrant stop_sign parking_meter motorcycle airplane"
).replace("_", " ")


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(
    left: Sequence[OpenVocabDetection], right: Sequence[OpenVocabDetection]
) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matches `(i, j, iou)` of same-prompt detections with IoU >= 0.5."""
    pairs = sorted(
        (
            (_iou(a.xyxy, b.xyxy), i, j)
            for i, a in enumerate(left)
            for j, b in enumerate(right)
            if a.prompt_index == b.prompt_index
        ),
        reverse=True,
    )
    used_l: set[int] = set()
    used_r: set[int] = set()
    out: list[tuple[int, int, float]] = []
    for value, i, j in pairs:
        if value < 0.5:
            break
        if i in used_l or j in used_r:
            continue
        used_l.add(i)
        used_r.add(j)
        out.append((i, j, value))
    return out


def _compare(
    pt: Sequence[Sequence[OpenVocabDetection]], trt: Sequence[Sequence[OpenVocabDetection]]
) -> dict[str, Any]:
    n_pt = sum(len(d) for d in pt)
    n_trt = sum(len(d) for d in trt)
    ious: list[float] = []
    score_diffs: list[float] = []
    matched = 0
    for a, b in zip(pt, trt, strict=True):
        for i, j, value in match(a, b):
            matched += 1
            ious.append(value)
            raw_a = raw_threshold(a[i].conf)  # the PyTorch path reports no raw score
            score_diffs.append(abs(raw_a - float(b[j].raw_conf or 0.0)))
    return {
        "frames": len(pt),
        "pytorch_detections": n_pt,
        "trt_detections": n_trt,
        "matched": matched,
        "pytorch_matched_fraction": round(matched / max(1, n_pt), 4),
        "trt_matched_fraction": round(matched / max(1, n_trt), 4),
        "mean_iou_matched": round(float(np.mean(ious)), 4) if ious else None,
        "mean_abs_raw_score_diff_matched": round(float(np.mean(score_diffs)), 4)
        if score_diffs
        else None,
        "max_abs_raw_score_diff_matched": round(float(np.max(score_diffs)), 4)
        if score_diffs
        else None,
    }


def dev_frames(per_video: int = 2) -> list[tuple[str, int, np.ndarray]]:
    names = sorted(common.load_split(common.SPLIT_PATH.with_name("split_recall.json"))["dev"])
    out: list[tuple[str, int, np.ndarray]] = []
    for name in names:
        seq = common.load_sequence(name)
        n = len(seq.frame_paths)
        for k in range(per_video):
            idx = (n * (2 * k + 1)) // (2 * per_video)
            out.append((name, idx, seq.read_frame(idx)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", default=None, help="file name under data/models/")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")

    t0 = time.perf_counter()
    frames = dev_frames()
    vocabulary = list(common.load_queries()["index_vocabulary"])
    trt = OmdetTurboTrtGrounder(
        engine_path=None if args.engine is None else common.MODELS_DIR / args.engine
    )
    pt = OmDetTurboGrounder()
    trt.load()
    pt.load()
    try:
        pt_out = [pt.ground(f, vocabulary, score_threshold=THRESHOLD) for _n, _i, f in frames]
        trt_out = [trt.ground(f, vocabulary, score_threshold=THRESHOLD) for _n, _i, f in frames]
        main_result = _compare(pt_out, trt_out)
        print("100 dev frames, 15 labels:", json.dumps(main_result), flush=True)

        sweep: dict[str, Any] = {}
        pool = vocabulary + [n for n in EXTRA_NAMES.split() if n]
        pool = list(dict.fromkeys(pool))
        few = [f for _n, _i, f in frames[::10]]
        for count in (1, 6, 24, 40, 64):
            prompts = pool[:count]
            a = [pt.ground(f, prompts, score_threshold=THRESHOLD) for f in few]
            b = [trt.ground(f, prompts, score_threshold=THRESHOLD) for f in few]
            sweep[str(count)] = _compare(a, b)
            print(f"{count} labels:", json.dumps(sweep[str(count)]), flush=True)
        # above the cap the grounder makes several engine calls; PyTorch sees one prompt set
        many = pool[:100]
        a = [pt.ground(f, many, score_threshold=THRESHOLD) for f in few]
        b = [trt.ground(f, many, score_threshold=THRESHOLD) for f in few]
        sweep["100_in_two_chunks"] = _compare(a, b)
        print("100 labels (2 chunks):", json.dumps(sweep["100_in_two_chunks"]), flush=True)
    finally:
        pt.unload()
        trt.unload()

    report = {
        "benchmark": "OmdetTurboTrtGrounder against the PyTorch OmDetTurboGrounder",
        "provenance": common.provenance(common.SPLIT_PATH.with_name("split_recall.json")),
        "engine": str(trt.engine_path.name),
        "engine_sha256": common._file_digest(trt.engine_path),
        "protocol": {
            "frames": "2 per dev video of split_recall.json (at 1/4 and 3/4 of the video), 100",
            "vocabulary": vocabulary,
            "threshold": THRESHOLD,
            "reference": "OmDetTurboGrounder, HuggingFace OmDet-Turbo, BF16 autocast",
            "matching": "same prompt index, IoU >= 0.5, greedy one to one",
            "label_count_sweep": "every 10th of the 100 frames (10 frames), first N of the 15 "
            "index prompts plus COCO class names; PyTorch gets all N in one call",
        },
        "result": main_result,
        "label_count_sweep": sweep,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    common.write_artifact(args.out, report)


if __name__ == "__main__":
    main()
