"""Does OWLv2's default grounding path disturb a CUDA-graph capture open in another thread?

A second thread opens a `thread_local` capture and holds it while this one does something that
touches the fast path's per-shape state. Each scenario runs in its own process, because a broken
capture can leave torch unusable. No scenario asks for `cuda_graph` itself.

    PYTHONPATH=src:. python -m eval.bench_owlv2_fast_path_capture --out <new.json>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from eval import davis_quality_common as common
from ov_analytics.adapters import owlv2

SQUARE = "owlv2_vision_fp16.engine"
RECT = "owlv2_vision_rect_fp16.engine"
THRESHOLD = 0.18


def _scenario(name: str) -> Callable[[Any, Any], Callable[[], None]]:
    """Returns `prepare(adapter, vocabulary) -> action`; only `action` runs during the capture."""
    frame = common.load_sequence("cows").read_frame(0)

    def ground(adapter: Any, image: np.ndarray, prompts: tuple[str, ...]) -> None:
        adapter.ground(image, prompts, score_threshold=THRESHOLD)

    def seventh_prompt_count(adapter: Any, vocabulary: Any) -> Callable[[], None]:
        for count in range(15, 9, -1):
            ground(adapter, frame, vocabulary[:count])
        # Text features come from PyTorch; have them cached so only the vision side is exercised.
        adapter._get_cached_text_features(list(vocabulary[:9]))
        return lambda: ground(adapter, frame, vocabulary[:9])

    def seventh_input_shape(adapter: Any, vocabulary: Any) -> Callable[[], None]:
        def of_rows(rows: int) -> np.ndarray:
            return np.full((rows * 16, 960, 3), 90, dtype=np.uint8)

        for rows in range(30, 36):
            ground(adapter, of_rows(rows), vocabulary)
        return lambda: ground(adapter, of_rows(36), vocabulary)

    def executor_close(adapter: Any, vocabulary: Any) -> Callable[[], None]:
        ground(adapter, frame, vocabulary)
        return lambda: adapter._fast_executor.close()

    return {
        "seventh_prompt_count": seventh_prompt_count,
        "seventh_input_shape": seventh_input_shape,
        "executor_close": executor_close,
    }[name]


SCENARIOS = {
    "seventh_prompt_count": SQUARE,
    "seventh_input_shape": RECT,
    "executor_close": SQUARE,
}


def _child(name: str) -> None:
    vocabulary = tuple(common.load_queries()["index_vocabulary"])
    adapter = common.owlv2_grounder(device="cuda:0", engine=SCENARIOS[name])
    adapter.load()
    action = _scenario(name)(adapter, vocabulary)
    probe = owlv2.CudaProbe()
    probe.synchronize()
    report = probe.with_open_capture(action)
    report["fast_path_disabled_afterwards"] = bool(adapter._fast_path_failed)
    print("RESULT " + json.dumps(report), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--child", choices=sorted(SCENARIOS))
    args = parser.parse_args()
    if args.child:
        _child(args.child)
        return
    if args.out is None or args.out.exists():
        parser.error("--out must name a file that does not exist yet")

    results: dict[str, Any] = {}
    for name, engine in SCENARIOS.items():
        done = subprocess.run(
            [sys.executable, "-m", "eval.bench_owlv2_fast_path_capture", "--child", name],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        lines = [ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")]
        if not lines:
            raise RuntimeError(f"{name} produced no result:\n{done.stderr[-2000:]}")
        results[name] = {"engine": engine, **json.loads(lines[-1].removeprefix("RESULT "))}
        print(name, json.dumps(results[name]), flush=True)

    common.write_artifact(
        args.out,
        {
            "benchmark": "OWLv2 default grounding path next to an open thread_local capture",
            "provenance": common.provenance(),
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
