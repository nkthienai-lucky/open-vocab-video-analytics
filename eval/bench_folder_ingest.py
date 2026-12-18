"""Throughput and device memory of the real folder ingest (`ops.folder_demo.ingest_folder`).

One arm per process, so the memory peak belongs to that arm alone. SigLIP 2 (PyTorch, batch 8)
encodes the crops while the detector runs, exactly as `ops/folder_demo.py` does; model loading is
done before the clock starts, one warm-up pass is discarded, and the median of `--repeats` passes
is reported. Nothing else should run on the machine.

    PYTHONPATH=src:. python -m eval.bench_folder_ingest --arm ref --out <new.json>
"""

from __future__ import annotations

import argparse
import functools
import json
import platform
import shutil
import statistics
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2

from eval import davis_quality_common as common
from ops import folder_demo
from ov_analytics.adapters import OmDetTurboGrounder, Owlv2Adapter, Siglip2Encoder
from ov_analytics.adapters.owlv2 import CudaProbe
from ov_analytics.schemas import (
    ObjectnessRecoveryConfig,
    PipelineConfig,
    VocabCompetitionConfig,
)

# Sequences written to mp4 next to the four demo videos; content only sets the track count.
DAVIS_SEQUENCES = ("blackswan", "camel", "car-shadow", "libby", "parkour", "soapbox")
VIDEO_DIR = common.CACHE_DIR / "ingest_bench_videos"
VRAM_LIMIT_MIB = 6656

_NO_COMPETITION = VocabCompetitionConfig(enabled=False)
# `ref`, `union` and the OmDet-Turbo arms are the arms of STATUS 2.14, made before the search
# profile took vocabulary competition (2.15): they keep it off so they keep their meaning.
# `ref_c` is the search profile as it is now.
ARMS: dict[str, tuple[Callable[[], Any], Callable[..., PipelineConfig]]] = {
    "ref": (
        Owlv2Adapter,
        functools.partial(PipelineConfig.for_open_vocab_search, vocab_competition=_NO_COMPETITION),
    ),
    "ref_c": (Owlv2Adapter, PipelineConfig.for_open_vocab_search),
    "omdet_default": (OmDetTurboGrounder, PipelineConfig.for_open_vocab_classic),
    "union": (
        functools.partial(common.UnionGrounder, device="cuda:0", compute_objectness=True),
        functools.partial(PipelineConfig.for_open_vocab_search, vocab_competition=_NO_COMPETITION),
    ),
    "omdet_search": (
        OmDetTurboGrounder,
        functools.partial(
            PipelineConfig.for_open_vocab_search,
            objectness_recovery=ObjectnessRecoveryConfig(enabled=False),
            vocab_competition=_NO_COMPETITION,
        ),
    ),
}


def build_videos() -> list[Path]:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for name in DAVIS_SEQUENCES:
        path = VIDEO_DIR / f"{name}.mp4"
        if not path.exists():
            seq = common.load_sequence(name)
            first = seq.read_frame(0)
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (first.shape[1], first.shape[0])
            )
            for i in range(len(seq.frame_paths)):
                writer.write(seq.read_frame(i))
            writer.release()
        out.append(path)
    demo = common.REPO_ROOT / "data" / "demo-videos"
    out.extend(sorted(demo.glob("*.mp4")))
    return out


class VramSampler:
    def __init__(self, interval: float = 0.05) -> None:
        self._probe = CudaProbe()
        self._interval = interval
        self.peak_mib = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def used_mib(self) -> float:
        return self._probe.used_device_memory_mb()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak_mib = max(self.peak_mib, self.used_mib())
            time.sleep(self._interval)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", choices=sorted(ARMS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N videos")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")

    videos = build_videos()[: args.limit]
    sampler = VramSampler()
    baseline = sampler.used_mib()
    sampler.start()
    make_grounder, make_config = ARMS[args.arm]
    encoder = Siglip2Encoder(batch_size=8)
    grounder = make_grounder()
    encoder.load()
    grounder.load()
    after_load = sampler.used_mib()
    work = common.CACHE_DIR / f"ingest_bench_{args.arm}"
    if work.exists():
        shutil.rmtree(work)
    folder = work / "videos"
    folder.mkdir(parents=True)
    for v in videos:
        (folder / v.name).symlink_to(v.resolve())

    passes: list[dict[str, Any]] = []
    try:
        for rep in range(args.repeats + 1):  # pass 0 is the warm-up
            index_dir = work / f"index{rep}"
            index = folder_demo.open_index(index_dir)
            try:
                started = time.perf_counter()
                report = folder_demo.ingest_folder(
                    folder,
                    index_dir,
                    index,
                    encoder=encoder,
                    make_grounder=lambda: grounder,
                    prompts=folder_demo.DEFAULT_PROMPTS,
                    make_config=make_config,
                    log=lambda _m: None,
                )
                seconds = time.perf_counter() - started
                observations = index.observation_count()
                tracks = index.track_count()
            finally:
                index.close()
            manifest = json.loads((index_dir / "manifest.json").read_text())
            frames = sum(v["frames"] for v in manifest["videos"].values())
            if report.failed:
                raise RuntimeError(f"videos failed: {report.failed}")
            row = {
                "frames": frames,
                "seconds": round(seconds, 3),
                "fps": round(frames / seconds, 2),
                "observations": observations,
                "tracks": tracks,
            }
            print(("warm-up " if rep == 0 else f"repeat {rep} ") + json.dumps(row), flush=True)
            passes.append(row)
            shutil.rmtree(index_dir)
    finally:
        sampler.stop()
        grounder.unload()
        encoder.unload()
        shutil.rmtree(work, ignore_errors=True)

    timed = passes[1:]
    fps = statistics.median(p["fps"] for p in timed)
    report_out = {
        "benchmark": "folder ingest throughput and device memory",
        "arm": args.arm,
        "provenance": common.provenance(),
        "protocol": {
            "videos": [v.name for v in videos],
            "frames_per_pass": timed[0]["frames"],
            "resolution": "854x480 at 24 fps",
            "path": "ops.folder_demo.ingest_folder, synchronous, SigLIP 2 PyTorch batch 8, "
            "store_thumbnails=True, DEFAULT_PROMPTS (15), SCORE_THRESHOLD 0.22",
            "clock": "ingest_folder only; models loaded and one warm-up pass discarded",
            "repeats": args.repeats,
        },
        "environment": {"python": platform.python_version(), "gpu": "NVIDIA GeForce RTX 5060"},
        "passes": passes,
        "fps_median": fps,
        "fps_min": min(p["fps"] for p in timed),
        "fps_max": max(p["fps"] for p in timed),
        "vram_mib": {
            "baseline_before_load": round(baseline, 1),
            "after_load": round(after_load, 1),
            "peak_device_in_use": round(sampler.peak_mib, 1),
            "peak_increase": round(sampler.peak_mib - baseline, 1),
            "limit": VRAM_LIMIT_MIB,
        },
    }
    common.write_artifact(args.out, report_out)
    print(json.dumps({k: v for k, v in report_out.items() if k != "passes"}, indent=2))


if __name__ == "__main__":
    main()
