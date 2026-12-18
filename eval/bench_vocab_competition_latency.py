"""Latency and memory cost of vocabulary competition in `HotPathPipeline` on TensorRT FP16.

Two OWLv2 adapters on the same engine, one that never reports margins and one that does, each run
the same DAVIS frames through a pipeline with competition off and on respectively (an adapter
cannot switch it off again, so the two arms cannot share one). Everything else is the protocol of
`eval.bench_davis_hot_path_latency`: real OWLv2 and SigLIP 2 vision TensorRT FP16 engines,
synchronous grounding and embedding, repeats interleaved, no detection cache. Device memory in use
is read with `torch.cuda.mem_get_info` after each arm's run, and nvidia-smi is queried before and
after to record that nothing else was using the GPU.

    PYTHONPATH=src:. python -m eval.bench_vocab_competition_latency --out <new.json> \
        --config base='{"objectness_recovery": {"enabled": true}}' \
        --config-on '{"vocab_competition": {"enabled": true}}'
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from pathlib import Path
from typing import Any

import cv2

from eval import davis_quality_common as common
from eval.bench_davis_hot_path_latency import MODELS, _CountingGrounder, _parse_config, _run_once
from ov_analytics.adapters.siglip2 import Siglip2Encoder
from ov_analytics.runtime import Siglip2EdgeVisionEncoder


def _gpu_state() -> dict[str, Any]:
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split(",")
    return {"utilization_pct": int(out[0]), "memory_used_mib": int(out[1])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=_parse_config, action="append", required=True)
    parser.add_argument(
        "--config-on",
        type=json.loads,
        required=True,
        help="pipeline overrides added to every config for the competition arm",
    )
    parser.add_argument("--grounder-json", type=json.loads, default={})
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-idle-memory-mib", type=int, default=1200)
    parser.add_argument(
        "--only",
        choices=("off", "on"),
        default=None,
        help="memory mode: load one arm only and record device memory in use, no pairing",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")

    before = _gpu_state()
    if before["utilization_pct"] > 5 or before["memory_used_mib"] > args.max_idle_memory_mib:
        parser.error(f"GPU is not idle: {before}")

    cv2.setNumThreads(1)
    names = sorted(common.load_split()["dev"])
    vocabulary = tuple(common.load_queries()["index_vocabulary"])
    spec = {"engine": "owlv2_vision_fp16.engine", **args.grounder_json}
    plain = common.owlv2_grounder(device="cuda:0", **spec)
    competing = common.owlv2_grounder(device="cuda:0", **spec)
    grounders = {}
    if args.only in (None, "off"):
        plain.load()
        grounders["off"] = _CountingGrounder(plain)
    if args.only in (None, "on"):
        competing.load()
        grounders["on"] = _CountingGrounder(competing)
    text_encoder = Siglip2Encoder(device="cpu", batch_size=8, estimated_vram_mb=0)
    text_encoder.load()
    encoder = Siglip2EdgeVisionEncoder(
        MODELS / "siglip2_vision_fp16.engine",
        backend="trt_fp16",
        require_cuda=True,
        batch_size=8,
        verify_sha256=True,
        strict_meta=True,
        estimated_vram_mb=0,
        text_encoder=text_encoder,
    )
    encoder.load()
    warmup = common.load_sequence(names[0]).read_frame(0)
    if args.only in (None, "on"):
        competing.enable_vocab_competition()
    for _ in range(5):
        for counting in grounders.values():
            counting.ground(warmup, vocabulary, score_threshold=0.18)
        encoder.encode_crops([warmup[:224, :224]])

    arms: list[tuple[str, str, dict[str, Any]]] = []
    for name, overrides in args.config:
        if "off" in grounders:
            arms.append((f"{name}/off", "off", overrides))
        if "on" in grounders:
            arms.append((f"{name}/on", "on", {**overrides, **args.config_on}))
    runs: dict[str, list[dict[str, Any]]] = {n: [] for n, _, _ in arms}
    memory: dict[str, list[int]] = {n: [] for n, _, _ in arms}
    torch_cuda = _cuda_free_mib
    for repeat in range(args.repeats):
        shift = repeat % len(arms)
        for name, which, overrides in arms[shift:] + arms[:shift]:
            result = _run_once(names, overrides, grounders[which], encoder, vocabulary)
            result["torch_peak_mib"] = grounders[which]._inner.last_peak_vram_mb
            runs[name].append(result)
            memory[name].append(torch_cuda())
            print(f"repeat {repeat} {name}: {json.dumps(result)}", flush=True)
    after = _gpu_state()

    keys = ("p50_ms", "p95_ms", "mean_ms", "fps", "ground_call_p50_ms", "ground_call_p95_ms")
    summary = {
        n: {k: round(statistics.median(r[k] for r in results), 4) for k in keys}
        for n, results in runs.items()
    }
    paired: dict[str, Any] = {}
    for name, _ in args.config if args.only is None else []:
        deltas = [
            on["mean_ms"] - off["mean_ms"]
            for off, on in zip(runs[f"{name}/off"], runs[f"{name}/on"], strict=True)
        ]
        call_deltas = [
            on["ground_call_p50_ms"] - off["ground_call_p50_ms"]
            for off, on in zip(runs[f"{name}/off"], runs[f"{name}/on"], strict=True)
        ]
        paired[name] = {
            "mean_ms_added_per_repeat": [round(d, 3) for d in deltas],
            "mean_ms_added_median": round(statistics.median(deltas), 3),
            "ground_call_p50_ms_added_median": round(statistics.median(call_deltas), 3),
            "device_memory_free_mib_off": memory[f"{name}/off"],
            "device_memory_free_mib_on": memory[f"{name}/on"],
        }
    report = {
        "benchmark": "vocabulary competition cost, HotPathPipeline, OWLv2 + SigLIP 2 TRT FP16",
        "provenance": common.provenance(),
        "gpu_before": before,
        "gpu_after": after,
        "protocol": {
            "mode": "paired" if args.only is None else f"memory, arm {args.only} only",
            "sequences": names,
            "grounding": "synchronous",
            "embedding": "synchronous",
            "repeats": args.repeats,
            "configs": {n: o for n, o in args.config},
            "competition_overrides": args.config_on,
            "grounder": spec,
            "summary": "median over repeats",
        },
        "summary": summary,
        "paired": paired,
        "device_memory_in_use_mib_after_each_run": memory,
        "runs": runs,
    }
    common.write_artifact(args.out, report)
    print(json.dumps({"summary": summary, "paired": paired}, indent=2))


def _cuda_free_mib() -> int:
    """Device memory in use, MiB, from nvidia-smi (includes every process)."""
    return int(_gpu_state()["memory_used_mib"])


if __name__ == "__main__":
    main()
