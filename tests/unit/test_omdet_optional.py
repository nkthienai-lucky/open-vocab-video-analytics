"""OmDet-Turbo is optional: a missing `timm` or missing weights is a message, not a crash."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
from cv_edge_sdk.observability.errors import AppError

from ops import folder_demo
from ov_analytics.adapters import Owlv2Adapter, create_open_vocab_grounder, omdet_support
from ov_analytics.errors import ov_error
from ov_analytics.schemas import PipelineConfig


def _without_timm(monkeypatch: pytest.MonkeyPatch) -> None:
    real = importlib.util.find_spec
    monkeypatch.setattr(
        omdet_support.importlib.util,
        "find_spec",
        lambda name, *a, **k: None if name == "timm" else real(name, *a, **k),
    )


def test_missing_timm_gives_the_install_command(monkeypatch: pytest.MonkeyPatch) -> None:
    _without_timm(monkeypatch)
    reason = omdet_support.omdet_missing_dependency()
    assert reason is not None
    assert "timm" in reason
    assert "--extra omdet" in reason
    assert "\n" not in reason


def test_factory_raises_an_actionable_error_without_timm(monkeypatch: pytest.MonkeyPatch) -> None:
    _without_timm(monkeypatch)
    with pytest.raises(AppError, match="--extra omdet"):
        create_open_vocab_grounder("omdet-turbo")


def test_present_timm_is_not_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(omdet_support.importlib.util, "find_spec", lambda *_a, **_k: object())
    assert omdet_support.omdet_missing_dependency() is None
    assert omdet_support.omdet_unavailable_reason(check_weights=False) is None


def test_unreachable_weights_are_a_reason_not_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(omdet_support.importlib.util, "find_spec", lambda *_a, **_k: object())

    def _offline(*_a: object, **_k: object) -> str:
        raise OSError("no network")

    # CI's cpu extra has no huggingface_hub, so stand in for the module itself.
    fake = types.ModuleType("huggingface_hub")
    fake.snapshot_download = _offline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    reason = omdet_support.omdet_unavailable_reason()
    assert reason is not None
    assert "weights" in reason
    assert "OSError" in reason


def test_detector_falls_back_to_owlv2_with_one_warning_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _without_timm(monkeypatch)
    lines: list[str] = []
    assert folder_demo.resolve_detector("omdet-turbo", log=lines.append) == "owlv2"
    assert len(lines) == 1
    assert lines[0].startswith("warning: ")
    assert "indexing with OWLv2 instead" in lines[0]


def test_detector_kept_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(folder_demo, "omdet_unavailable_reason", lambda: None)
    assert folder_demo.resolve_detector("omdet-turbo", log=pytest.fail) == "omdet-turbo"
    assert folder_demo.resolve_detector("owlv2", log=pytest.fail) == "owlv2"


def test_unknown_detector_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown detector"):
        folder_demo.resolve_detector("nope")


def test_default_ingest_settings_are_unchanged_and_omdet_is_recorded(tmp_path: Path) -> None:
    """Indexes built before the option existed stay valid; an OmDet index is told apart."""
    from .test_folder_demo import _Encoder, _Grounder, _write_mp4

    videos = tmp_path / "v"
    _write_mp4(videos / "a.mp4")

    def settings(**kw: str) -> dict[str, object]:
        index_dir = tmp_path / f"idx-{kw.get('detector', 'default')}"
        index = folder_demo.open_index(index_dir, embedding_dim=8)
        try:
            folder_demo.ingest_folder(
                videos,
                index_dir,
                index,
                encoder=_Encoder(),
                make_grounder=_Grounder,
                prompts=("dog",),
                log=lambda _m: None,
                **kw,
            )
        finally:
            index.close()
        manifest: dict[str, object] = folder_demo._load_manifest(index_dir / "manifest.json")
        loaded = manifest["settings"]
        assert isinstance(loaded, dict)
        return loaded

    default = settings()
    omdet = settings(detector="omdet-turbo")
    assert "detector" not in default
    assert omdet["detector"] == "omdet-turbo"
    assert {k: v for k, v in omdet.items() if k != "detector"} == default


class _Omdet:
    """Stands in for `OmDetTurboGrounder`; `load` fails as told."""

    def __init__(self, fail: Exception | None) -> None:
        self.fail = fail
        self.unloaded = False

    def load(self) -> None:
        if self.fail is not None:
            raise self.fail

    def unload(self) -> None:
        self.unloaded = True


@pytest.mark.parametrize(
    "failure",
    [
        ov_error("CV_GROUND_001", "Failed to load 'omlab/omdet-turbo': boom"),
        RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"),
    ],
)
def test_a_load_failure_or_oom_falls_back_to_the_owlv2_search_profile(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    omdet = _Omdet(failure)
    monkeypatch.setattr(folder_demo, "omdet_unavailable_reason", lambda: None)
    monkeypatch.setattr(folder_demo, "OmDetTurboGrounder", lambda: omdet)
    lines: list[str] = []
    grounder, make_config, name = folder_demo.choose_grounder("omdet-turbo", log=lines.append)
    assert name == "owlv2"
    assert isinstance(grounder, Owlv2Adapter)
    assert make_config == PipelineConfig.for_open_vocab_search
    assert omdet.unloaded
    warnings = [line for line in lines if line.startswith("warning: ")]
    assert len(warnings) == 1
    assert "indexing with OWLv2 instead" in warnings[0]
    assert "rebuilt in full" in warnings[0]
    assert "\n" not in warnings[0]


def test_a_loadable_omdet_gets_the_profile_without_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    omdet = _Omdet(None)
    monkeypatch.setattr(folder_demo, "omdet_unavailable_reason", lambda: None)
    monkeypatch.setattr(folder_demo, "OmDetTurboGrounder", lambda: omdet)
    grounder, make_config, name = folder_demo.choose_grounder("omdet-turbo", log=lambda _m: None)
    assert (grounder, name) == (omdet, "omdet-turbo")
    config = make_config(cam_id="a", embedding_dim=8)
    assert config.objectness_recovery.enabled is False
    assert config.keyframe_interval == 3


def test_owlv2_is_the_default_and_loads_nothing() -> None:
    lines: list[str] = []
    grounder, make_config, name = folder_demo.choose_grounder("owlv2", log=lines.append)
    assert (type(grounder), name) == (Owlv2Adapter, "owlv2")
    assert make_config == PipelineConfig.for_open_vocab_search
    assert lines == []
    assert not grounder.is_loaded
