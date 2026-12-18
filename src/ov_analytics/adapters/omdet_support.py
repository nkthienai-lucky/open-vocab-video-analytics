"""What the opt-in OmDet-Turbo grounder needs besides this package, checked before it is loaded.

OmDet-Turbo's vision backbone is built by `timm`, which the project does not depend on: it is the
optional `omdet` extra. Without this check a missing `timm` surfaces as a generic load failure.
"""

from __future__ import annotations

import importlib.util

from ov_analytics.errors import ov_error

OMDET_EXTRA_HINT = "install it with `uv sync --extra gpu --extra omdet` (or `pip install timm`)"


def omdet_missing_dependency() -> str | None:
    """One-line reason OmDet-Turbo cannot be used here, or None if its dependencies are present."""
    if importlib.util.find_spec("timm") is None:
        return f"OmDet-Turbo needs the optional package 'timm', which is not installed; {OMDET_EXTRA_HINT}"
    return None


def require_omdet_dependencies() -> None:
    """Raise `CV_GROUND_001` with an actionable message if `timm` is missing."""
    reason = omdet_missing_dependency()
    if reason is not None:
        raise ov_error("CV_GROUND_001", reason)
