"""Guard for the held-out split.

A CPU arm may see test videos only after the choice is committed, and only as frozen: the same
model files and, for a pipeline run, the same detection lags.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Sequence
from typing import Any

from eval import davis_quality_common as common

# A later phase freezes its own file: CPU_EDGE_FREEZE_FILE=selected_student_distill.json.
SELECTED = common.SPLIT_PATH.with_name(
    os.environ.get("CPU_EDGE_FREEZE_FILE", "selected_cpu_edge.json")
)
ROLES = ("B", "selected", "report_only")


def load_frozen() -> dict[str, Any]:
    """The frozen selection, or an error if it is not committed as it is on disk."""
    rel = SELECTED.relative_to(common.REPO_ROOT).as_posix()
    committed = subprocess.run(
        ["git", "-C", str(common.REPO_ROOT), "show", f"HEAD:{rel}"],
        capture_output=True,
        text=True,
    )
    if committed.returncode != 0 or committed.stdout != SELECTED.read_text(encoding="utf-8"):
        raise RuntimeError(f"{rel} must be committed before the test split is touched")
    frozen: dict[str, Any] = json.loads(committed.stdout)
    return frozen


def require_frozen(
    arm: str,
    *,
    fingerprint: str,
    lags: Sequence[int] | None = None,
    strict_fingerprint: str | None = None,
) -> dict[str, Any]:
    """The frozen entry of `arm`. Raises unless the model files and lags are the frozen ones.

    Call it before the first test frame is read. `lags` is given by pipeline runs.
    """
    frozen = load_frozen()
    entries = {frozen[r]["arm"]: frozen[r] for r in ROLES if frozen.get(r)}
    entry: dict[str, Any] | None = entries.get(arm)
    if entry is None:
        raise RuntimeError(f"{arm} is not an arm frozen for the test split: {sorted(entries)}")
    if fingerprint != entry["model_fingerprint"]:
        frozen_fp = entry["model_fingerprint"]
        raise RuntimeError(
            f"model files of {arm} have fingerprint {fingerprint}, frozen {frozen_fp}"
        )
    if "strict_fingerprint" in entry and strict_fingerprint != entry["strict_fingerprint"]:
        raise RuntimeError(
            f"profile, tokenizer or grounder source of {arm} differ from the frozen ones"
        )
    if lags is not None and list(lags) != [0, int(entry["L_arm"])]:
        raise RuntimeError(f"{arm} is frozen at lags {[0, int(entry['L_arm'])]}, got {list(lags)}")
    return entry
