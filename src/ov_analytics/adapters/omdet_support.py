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
        return (
            "OmDet-Turbo needs the optional package 'timm', which is not installed; "
            f"{OMDET_EXTRA_HINT}"
        )
    return None


def omdet_unavailable_reason(
    *, check_weights: bool = True, allow_download: bool = True
) -> str | None:
    """One-line reason OmDet-Turbo cannot run here (package or weights), or None if it can.

    With `check_weights` the pinned checkpoint is looked up in the local Hugging Face cache and
    fetched if it is missing (unless `allow_download` is false, which only looks at the cache), so
    a first run on a machine without network fails here, with a message, and not halfway through
    indexing.
    """
    reason = omdet_missing_dependency()
    if reason is not None or not check_weights:
        return reason
    try:
        from huggingface_hub import snapshot_download

        from ov_analytics.adapters.grounding_dino import OMDET_TURBO_MODEL, OMDET_TURBO_REVISION

        snapshot_download(
            OMDET_TURBO_MODEL,
            revision=OMDET_TURBO_REVISION,
            local_files_only=not allow_download,
        )
    except Exception as exc:
        return (
            f"the OmDet-Turbo weights ({OMDET_TURBO_MODEL}) are not in the local cache"
            + ("" if not allow_download else " and could not be downloaded")
            + f": {type(exc).__name__}"
        )
    return None


def require_omdet_dependencies() -> None:
    """Raise `CV_GROUND_001` with an actionable message if `timm` is missing."""
    reason = omdet_missing_dependency()
    if reason is not None:
        raise ov_error("CV_GROUND_001", reason)
