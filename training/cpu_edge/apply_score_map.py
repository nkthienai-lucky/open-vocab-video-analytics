"""Put the pipeline score map from the committed dev comparison into exported profiles.

Raw student scores do not meet the pipeline thresholds (0.18 to confirm, 0.30 to spawn): on one dev
frame a profile without a map gives 22 detections at 0.18 where the mapped one gives 2. The map is
the `score_map` of the arm in `docs/benchmarks/cpu_edge_dev_comparison.json`, fixed on the dev
videos. The profile's SHA-256 after the change is written to `profile.json.sha256`.

    python -I training/cpu_edge/apply_score_map.py \\
        --comparison docs/benchmarks/cpu_edge_dev_comparison.json \\
        <repo>/data/cpu-edge/export/dfine_n_text_512 ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def apply(comparison: Path, model_dir: Path) -> str:
    anchors = json.loads(comparison.read_text())["arms"][model_dir.name]["score_map"]
    if anchors is None:
        raise SystemExit(f"{model_dir.name} has no operating point in {comparison.name}")
    profile_path = model_dir / "profile.json"
    profile = json.loads(profile_path.read_text())
    profile["score_map"] = anchors
    profile["score_map_source"] = f"{comparison.name} ({model_dir.name}): t* -> 0.18, t30 -> 0.30"
    profile_path.write_text(json.dumps(profile, indent=2) + "\n")
    digest = hashlib.sha256(profile_path.read_bytes()).hexdigest()
    (model_dir / "profile.json.sha256").write_text(f"{digest}  profile.json\n")
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("model_dirs", type=Path, nargs="+")
    args = parser.parse_args()
    for model_dir in args.model_dirs:
        print(model_dir.name, apply(args.comparison, model_dir))


if __name__ == "__main__":
    main()
