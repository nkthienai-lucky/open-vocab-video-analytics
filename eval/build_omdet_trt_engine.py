"""Build `data/models/omdet_turbo_dyn_fp16.engine`: the TensorRT engine of `OmdetTurboTrtGrounder`.

Exports OmDet-Turbo (pinned weights) to ONNX with the label embeddings as inputs, then builds an
FP16 engine whose profile covers 1..64 labels. Needs `timm` for the export (the `omdet` extra) and
takes about four minutes on an RTX 5060. The sidecar written next to the engine is what
`OmdetTurboTrtGrounder` checks before loading it.

    PYTHONPATH=src:. data/venv-bakeoff/bin/python -m eval.build_omdet_trt_engine
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ov_analytics.adapters.omdet_trt import (
    DEFAULT_OMDET_TRT_ENGINE,
    MAX_LABELS,
    build_omdet_trt_engine,
    export_omdet_dynamic_onnx,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--onnx", type=Path, default=DEFAULT_OMDET_TRT_ENGINE.with_name("omdet_turbo_dyn.onnx")
    )
    parser.add_argument("--engine", type=Path, default=DEFAULT_OMDET_TRT_ENGINE)
    parser.add_argument("--max-labels", type=int, default=MAX_LABELS)
    args = parser.parse_args()
    if not args.onnx.is_file():
        print(f"exporting {args.onnx} ...", flush=True)
        export_omdet_dynamic_onnx(args.onnx)
    print(f"building {args.engine} ...", flush=True)
    build_omdet_trt_engine(args.onnx, args.engine, max_labels=args.max_labels)
    print("done")


if __name__ == "__main__":
    main()
