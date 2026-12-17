"""Guard for the held-out split: CPU arms may see test videos only after the choice is committed."""

from __future__ import annotations

import json
import subprocess
from typing import Any

from eval import davis_quality_common as common

SELECTED = common.SPLIT_PATH.with_name("selected_cpu_edge.json")


def require_frozen(arm: str | None) -> dict[str, Any]:
    """The frozen selection, or an error if it is not committed as is or does not name `arm`."""
    rel = SELECTED.relative_to(common.REPO_ROOT).as_posix()
    committed = subprocess.run(
        ["git", "-C", str(common.REPO_ROOT), "show", f"HEAD:{rel}"],
        capture_output=True,
        text=True,
    )
    if committed.returncode != 0 or committed.stdout != SELECTED.read_text(encoding="utf-8"):
        raise RuntimeError(f"{rel} must be committed before the test split is touched")
    frozen: dict[str, Any] = json.loads(committed.stdout)
    allowed = {frozen[role]["arm"] for role in ("B", "selected") if frozen.get(role)}
    allowed.update(frozen.get("also_on_test", []))
    if arm is not None and arm not in allowed:
        raise RuntimeError(f"{arm} is not an arm frozen for the test split: {sorted(allowed)}")
    return frozen
