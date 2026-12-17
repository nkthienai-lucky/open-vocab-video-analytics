"""Whether OWLv2's single-copy grounding path is safe next to another thread using CUDA.

One thread grounds frames and keeps throwing away the per-shape state, so that setup (and, with
`cuda_graph`, graph capture) happens over and over. A second thread runs SigLIP 2, either on its
TensorRT engine or in PyTorch followed by a device synchronise. Reported per combination: errors
in either thread, grounding outputs that differ from the ordinary path, and whether the adapter
gave up on the fast path.

    PYTHONPATH=src:. python -m eval.bench_owlv2_fast_path_threads --out <new.json>
"""

from __future__ import annotations

import argparse
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from eval import davis_quality_common as common
from ov_analytics.adapters import owlv2
from ov_analytics.adapters.siglip2 import Siglip2Encoder
from ov_analytics.runtime import Siglip2EdgeVisionEncoder

ENGINE = "owlv2_vision_fp16.engine"
THRESHOLD = 0.18


class _Background:
    """Calls `work` in a loop on its own thread and keeps count of what it raised."""

    def __init__(self, work: Callable[[], None]) -> None:
        self._work = work
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop)
        self.calls = 0
        self.errors: list[str] = []

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._work()
                self.calls += 1
            except Exception as exc:
                self.errors.append(repr(exc)[:300])
                time.sleep(0.05)

    def __enter__(self) -> _Background:
        self._thread.start()
        time.sleep(1.0)
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=60.0)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists and will not be overwritten; pass a new --out")

    vocabulary = tuple(common.load_queries()["index_vocabulary"])
    sequence = common.load_sequence("cows")
    frames = [sequence.read_frame(i) for i in range(4)]
    crops = [frames[0][:224, :224]] * 3

    ordinary = common.owlv2_grounder(device="cuda:0", engine=ENGINE, fast_path=False)
    expected = [ordinary.ground(f, vocabulary, score_threshold=THRESHOLD) for f in frames]
    ordinary.unload()

    text = Siglip2Encoder(device="cpu", batch_size=8, estimated_vram_mb=0)
    text.load()
    trt_encoder = Siglip2EdgeVisionEncoder(
        common.MODELS_DIR / "siglip2_vision_fp16.engine",
        backend="trt_fp16",
        require_cuda=True,
        batch_size=8,
        estimated_vram_mb=0,
        text_encoder=text,
    )
    trt_encoder.load()
    torch_encoder = Siglip2Encoder(device="cuda:0", batch_size=8, estimated_vram_mb=0)
    torch_encoder.load()
    probe = owlv2.CudaProbe()

    def torch_work() -> None:
        torch_encoder.encode_crops(crops)
        probe.synchronize()

    neighbours: dict[str, Callable[[], None]] = {
        "siglip2_tensorrt": lambda: void(trt_encoder.encode_crops(crops)),
        "siglip2_pytorch_with_device_synchronize": torch_work,
    }
    for work in neighbours.values():
        work()

    results: dict[str, Any] = {}
    for cuda_graph in (False, True):
        for neighbour, work in neighbours.items():
            adapter = common.owlv2_grounder(device="cuda:0", engine=ENGINE, cuda_graph=cuda_graph)
            adapter.load()
            adapter.ground(frames[0], vocabulary, score_threshold=THRESHOLD)
            rebuilds = calls = differing = 0
            errors: list[str] = []
            with _Background(work) as other:
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < args.seconds and not adapter._fast_path_failed:
                    if adapter._fast_executor is not None:
                        adapter._fast_executor._captures.clear()
                    rebuilds += 1
                    for frame, want in zip(frames, expected, strict=True):
                        try:
                            got = adapter.ground(frame, vocabulary, score_threshold=THRESHOLD)
                        except Exception as exc:
                            errors.append(repr(exc)[:300])
                            continue
                        calls += 1
                        differing += got != want
                seconds = time.perf_counter() - t0
            label = f"{'cuda_graph' if cuda_graph else 'default'}/{neighbour}"
            results[label] = {
                "seconds": round(seconds, 1),
                "per_shape_setups": rebuilds,
                "ground_calls": calls,
                "outputs_differing_from_ordinary_path": differing,
                "fast_path_gave_up": bool(adapter._fast_path_failed),
                "errors_in_grounding_thread": len(errors),
                "other_thread_calls": other.calls,
                "errors_in_other_thread": len(other.errors),
                "first_error_in_other_thread": other.errors[0] if other.errors else None,
            }
            print(label, results[label], flush=True)
            adapter.unload()

    common.write_artifact(
        args.out,
        {
            "benchmark": "OWLv2 single-copy grounding next to a second CUDA thread",
            "provenance": common.provenance(),
            "environment": {"gpu": probe.device_name, "torch": probe.torch_version},
            "protocol": {"engine": ENGINE, "seconds_per_combination": args.seconds},
            "results": results,
        },
    )


def void(_value: object) -> None:
    return None


if __name__ == "__main__":
    main()
