"""Operating-point selection and the test-split guard of the CPU edge benchmark."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from eval import cpu_edge_arms, cpu_edge_freeze
from ov_analytics.eval_metrics import constrained_curves as constrained
from ov_analytics.eval_metrics.detector_curves import SCORE_BINS, VideoScores


def _video(
    tp: dict[int, int],
    fp: dict[int, int],
    absent: dict[int, int],
    *,
    gt: int = 100,
    frames: int = 100,
) -> VideoScores:
    def hist(bins: dict[int, int]) -> np.ndarray:
        out = np.zeros(SCORE_BINS + 1, dtype=np.int64)
        for b, n in bins.items():
            out[b] = n
        return out

    return VideoScores(frames=frames, gt=gt, tp=hist(tp), fp=hist(fp), absent=hist(absent))


def test_recall_star_takes_the_best_threshold_that_meets_both_constraints() -> None:
    videos = {"v": _video({800: 30, 500: 30, 200: 20}, {500: 10, 200: 200}, {200: 5})}
    recall, threshold = constrained.recall_star(videos, 0.5, 0.10)
    assert recall == pytest.approx(0.60)
    assert threshold == 500


def test_recall_star_absent_ceiling_raises_the_threshold() -> None:
    videos = {"v": _video({800: 30, 500: 30}, {500: 10}, {500: 50})}
    recall, threshold = constrained.recall_star(videos, 0.5, 0.10)
    assert recall == pytest.approx(0.30)
    assert threshold == 800


def test_recall_star_is_zero_when_no_threshold_qualifies() -> None:
    videos = {"v": _video({800: 1}, {900: 99}, {})}
    assert constrained.recall_star(videos, 0.5, 0.10) == (0.0, None)


def test_recall_star_never_selects_below_the_collection_floor() -> None:
    videos = {"v": _video({10: 50}, {}, {})}
    assert constrained.recall_star(videos, 0.5, 0.10) == (0.0, None)


def test_paired_delta_of_an_arm_with_itself_is_zero() -> None:
    videos = {
        "a": _video({700: 40}, {700: 10}, {}),
        "b": _video({600: 20}, {600: 30}, {600: 3}),
        "c": _video({500: 70}, {500: 5}, {}),
    }
    result = constrained.paired_recall_star_delta(videos, videos, 0.4, 0.1, resamples=200)
    assert result["delta"] == 0.0
    assert result["ci95"] == [0.0, 0.0]


def test_paired_delta_requires_the_same_videos() -> None:
    a = {"a": _video({700: 40}, {}, {})}
    b = {"b": _video({700: 40}, {}, {})}
    with pytest.raises(ValueError, match="different videos"):
        constrained.paired_recall_star_delta(a, b, 0.4, 0.1, resamples=10)


def test_score_map_puts_the_precision_point_at_the_tracker_activation_threshold() -> None:
    videos = {"v": _video({800: 60, 300: 40}, {300: 100}, {})}
    anchors = constrained.score_map_anchors(videos, 200, precision_at_030=0.9)
    assert anchors is not None
    assert anchors[1] == [0.2, 0.18]
    assert anchors[2] == [0.301, 0.30]


def test_score_map_falls_back_when_the_precision_is_never_above_t_star() -> None:
    videos = {"v": _video({800: 10}, {900: 90}, {})}
    anchors = constrained.score_map_anchors(videos, 400, precision_at_030=0.9)
    assert anchors is not None
    assert anchors[2][0] == pytest.approx(0.6)
    assert constrained.score_map_anchors(videos, None) is None


def _git(root: Path, *argv: str) -> None:
    subprocess.run(["git", "-C", str(root), *argv], check=True, capture_output=True)


def test_test_split_is_locked_to_the_committed_arms_files_and_lags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selected = tmp_path / "eval" / "davis_quality" / "selected_cpu_edge.json"
    selected.parent.mkdir(parents=True)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.invalid")
    _git(tmp_path, "config", "user.name", "test")
    _git(tmp_path, "config", "commit.gpgsign", "false")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "root")
    monkeypatch.setattr(cpu_edge_freeze.common, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(cpu_edge_freeze, "SELECTED", selected)

    frozen = {
        "B": {"arm": "base", "model_fingerprint": "aaa", "L_arm": 16},
        "selected": None,
        "report_only": {"arm": "student", "model_fingerprint": "bbb", "L_arm": 2},
    }
    selected.write_text(json.dumps(frozen))
    with pytest.raises(RuntimeError, match="must be committed"):
        cpu_edge_freeze.require_frozen("student", fingerprint="bbb")

    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "freeze")
    assert cpu_edge_freeze.require_frozen("student", fingerprint="bbb", lags=[0, 2])["L_arm"] == 2
    assert cpu_edge_freeze.require_frozen("base", fingerprint="aaa")["arm"] == "base"
    with pytest.raises(RuntimeError, match="not an arm frozen"):
        cpu_edge_freeze.require_frozen("another", fingerprint="bbb")
    with pytest.raises(RuntimeError, match="fingerprint"):
        cpu_edge_freeze.require_frozen("student", fingerprint="re-exported")
    with pytest.raises(RuntimeError, match="frozen at lags"):
        cpu_edge_freeze.require_frozen("student", fingerprint="bbb", lags=[0, 3])

    strict = {**frozen, "report_only": {**frozen["report_only"], "strict_fingerprint": "s1"}}
    selected.write_text(json.dumps(strict))
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "strict freeze")
    assert (
        cpu_edge_freeze.require_frozen("student", fingerprint="bbb", strict_fingerprint="s1")[
            "strict_fingerprint"
        ]
        == "s1"
    )
    with pytest.raises(RuntimeError, match="differ from the frozen"):
        cpu_edge_freeze.require_frozen("student", fingerprint="bbb", strict_fingerprint="s2")
    with pytest.raises(RuntimeError, match="differ from the frozen"):
        cpu_edge_freeze.require_frozen("student", fingerprint="bbb")

    selected.write_text(json.dumps({**frozen, "selected": frozen["report_only"]}))
    with pytest.raises(RuntimeError, match="must be committed"):
        cpu_edge_freeze.require_frozen("student", fingerprint="bbb")


def test_cache_keys_follow_the_grounder_source(tmp_path: Path) -> None:
    source = tmp_path / "edge_grounder.py"
    source.write_text("def ground(): return 1\n")
    before = cpu_edge_arms.code_key(source)
    assert cpu_edge_arms.code_key(source) == before
    source.write_text("def ground(): return 2\n")
    assert cpu_edge_arms.code_key(source) != before
    assert cpu_edge_arms.EDGE_GROUNDER_SOURCE.is_file()


def test_strict_fingerprint_sees_profile_settings_tokenizer_and_source_but_not_the_score_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer" / "vocab.json").write_text("{}")
    profile = {"input_size": 512, "text_template": "a photo of a {}", "score_map": None}
    (tmp_path / "profile.json").write_text(json.dumps(profile))
    source = tmp_path / "edge_grounder.py"
    source.write_text("x = 1\n")
    monkeypatch.setattr(cpu_edge_arms, "EDGE_GROUNDER_SOURCE", source)
    monkeypatch.setattr(cpu_edge_arms.common, "MODELS_DIR", tmp_path)
    model = tmp_path / "m.xml"
    model.write_text("<net/>")
    arm = cpu_edge_arms.Arm(
        "a", (model,), lambda _t: None, lambda: cpu_edge_arms.student_identity(tmp_path)
    )
    base = arm.strict_fingerprint()
    (tmp_path / "profile.json").write_text(json.dumps({**profile, "score_map": [[0, 0], [1, 1]]}))
    assert arm.strict_fingerprint() == base
    (tmp_path / "profile.json").write_text(json.dumps({**profile, "text_template": "{}"}))
    assert arm.strict_fingerprint() != base
    (tmp_path / "profile.json").write_text(json.dumps(profile))
    assert arm.strict_fingerprint() == base
    (tmp_path / "tokenizer" / "vocab.json").write_text('{"a": 1}')
    assert arm.strict_fingerprint() != base
    (tmp_path / "tokenizer" / "vocab.json").write_text("{}")
    source.write_text("x = 2\n")
    assert arm.strict_fingerprint() != base
