"""OmDet-Turbo is optional: a missing `timm` or missing weights is a message, not a crash."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from cv_edge_sdk.observability.errors import AppError

from ops import folder_demo
from ov_analytics.adapters import create_open_vocab_grounder, omdet_support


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

    monkeypatch.setattr("huggingface_hub.snapshot_download", _offline)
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
