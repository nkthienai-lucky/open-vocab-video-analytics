"""Device memory of the TensorRT OmDet-Turbo grounder: what its governor estimate rests on.

Reports what TensorRT and torch can attribute to this process (engine bytes, activation memory,
torch reserved) and the device-wide change in memory in use around load and around calls with
1, 15, 64 and 100 labels. The device-wide figure includes every other process on the GPU, so it is
only meaningful on an idle one (`other_compute_processes` is recorded).

    PYTHONPATH=src:. data/venv-bakeoff/bin/python -m eval.bench_omdet_trt_vram --out <new.json>
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from eval import davis_quality_common as common
from ov_analytics.adapters.omdet_trt import OmdetTurboTrtGrounder
from ov_analytics.adapters.owlv2 import CudaProbe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")
    probe = CudaProbe()
    vocabulary = list(common.load_queries()["index_vocabulary"])
    frame = common.load_sequence(
        sorted(common.load_split(common.SPLIT_PATH.with_name("split_recall.json"))["dev"])[0]
    ).read_frame(10)
    rounds: list[dict[str, float]] = []
    grounder = OmdetTurboTrtGrounder()
    for _ in range(3):
        # CUDA is initialised by the first probe call, so the context is not part of the figures
        before = probe.used_device_memory_mb()
        grounder.load()
        row = {"load": round(probe.used_device_memory_mb() - before, 1)}
        for count in (1, 15, 64, 100):
            prompts = (vocabulary + [f"class{i}" for i in range(200)])[:count]
            grounder.ground(frame, prompts, score_threshold=0.18)
            row[f"after_{count}_labels"] = round(probe.used_device_memory_mb() - before, 1)
        rounds.append(row)
        engine = grounder._engine
        activation = round(engine.device_memory_size_v2 / 2**20, 1)
        grounder.unload()
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    report = {
        "benchmark": "device memory of OmdetTurboTrtGrounder",
        "provenance": common.provenance(),
        "engine_sha256": common._file_digest(grounder.engine_path),
        "engine_file_mib": round(grounder.engine_path.stat().st_size / 2**20, 1),
        "engine_activation_mib": activation,
        "device_wide_mib_added_per_round": rounds,
        "device_wide_mib_added_median": {
            key: sorted(r[key] for r in rounds)[len(rounds) // 2] for key in rounds[0]
        },
        "other_compute_processes_at_end": max(0, len(apps) - 1),
        "valid_as_device_figure": len(apps) <= 1,
        "note": "device-wide memory in use, excluding the CUDA context of this process; every "
        "other process's allocations in the same window are in it too",
    }
    common.write_artifact(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
