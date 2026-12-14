"""Unit tests for Grafana/Prometheus observability assets and extended VOS harness."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml
from cv_edge_sdk.ingest import MotionGateConfig
from cv_edge_sdk.ingest.protocol import VideoFrame
from fastapi.testclient import TestClient

from eval.bench_m3_extended_vos import (
    evaluate_vos_sequence,
    load_lvos_sequences,
    load_ref_youtube_vos_sequences,
    load_sav_sequences,
)
from eval.bench_m3_extended_vos import main as extended_vos_main
from ov_analytics.adapters import SyntheticEmbeddingEncoder, SyntheticGrounder
from ov_analytics.api import RtspStreamManager, ServiceState, create_app
from ov_analytics.index import SemanticVideoIndex
from ov_analytics.masks.rle import encode_mask_rle
from ov_analytics.pipeline import AsyncVlmWorker, HotPathPipeline
from ov_analytics.runtime import VramBudgetGovernor
from ov_analytics.schemas import (
    BoxPromptSpec,
    OpenVocabDetection,
    PipelineConfig,
    PromptSpec,
    TrackMaskRecord,
    VlmVerificationOutput,
    VramBudgetConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _DummyProbe:
    def used_vram_mb(self) -> int:
        return 1200

    def total_vram_mb(self) -> int:
        return 8151


class _IdleLoopSource:
    cam_id = "cam-obs"
    width = 16
    height = 16
    fps = 25.0
    active_kind = "synthetic"

    def open(self) -> None:
        return None

    def read(self) -> VideoFrame | None:
        return VideoFrame(
            frame_idx=0,
            ts_ms=0,
            frame_bgr=np.zeros((16, 16, 3), dtype=np.uint8),
            cam_id="cam-obs",
        )

    def __iter__(self) -> Any:
        return iter(())

    def close(self) -> None:
        return None

    def __enter__(self) -> _IdleLoopSource:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


class _NoopVlm:
    def verify_event(
        self, event_id: str, frames_bgr: Sequence[np.ndarray], question: str
    ) -> VlmVerificationOutput:
        return VlmVerificationOutput(
            event_id=event_id, verified=True, confidence=0.95, reasoning="ok"
        )


def _emitted_metric_names(tmp_path: Path) -> set[str]:
    cfg = PipelineConfig(
        cam_id="cam-obs",
        embedding_dim=768,
        motion_gate=MotionGateConfig(enabled=False),
    )
    index = SemanticVideoIndex(tmp_path / "obs.db", embedding_dim=768, gallery_backend="python")
    probe = _DummyProbe()
    gov = VramBudgetGovernor(VramBudgetConfig(), probe=probe)
    pipe = HotPathPipeline(
        cfg,
        grounder=SyntheticGrounder(),
        encoder=SyntheticEmbeddingEncoder(dim=768),
        index=index,
        governor=gov,
        tracker_backend="python",
        publish_jpeg=False,
    )
    mgr = RtspStreamManager(_IdleLoopSource(), pipe, prompts=["box"])
    vlm = AsyncVlmWorker(_NoopVlm(), index=index, overflow_policy="drop_oldest")
    state = ServiceState(
        cam_id="cam-obs",
        index=index,
        text_encoder=SyntheticEmbeddingEncoder(dim=768),
        live_hub=pipe.live_hub,
        stream_manager=mgr,
        vlm_worker=vlm,
        governor=gov,
        probe=probe,
        manage_lifecycle=True,
    )
    with TestClient(create_app(state)) as client:
        text = client.get("/metrics").text
    return set(re.findall(r"^(ov_[a-z0-9_]+)\{", text, flags=re.MULTILINE))


def test_observability_configs_match_emitted_prometheus_metrics(tmp_path: Path) -> None:
    emitted = _emitted_metric_names(tmp_path)
    assert "ov_vlm_dropped_total" in emitted
    assert "ov_vram_used_mb" in emitted

    prom_cfg = yaml.safe_load((REPO_ROOT / "ops" / "prometheus.yml").read_text(encoding="utf-8"))
    assert prom_cfg["rule_files"] == ["/etc/prometheus/alert_rules.yml"]

    compose = yaml.safe_load((REPO_ROOT / "ops" / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert "prometheus" in services and "grafana" in services
    assert "127.0.0.1:3000:3000" in services["grafana"]["ports"]
    assert (
        "./alert_rules.yml:/etc/prometheus/alert_rules.yml:ro" in services["prometheus"]["volumes"]
    )

    alerts = yaml.safe_load((REPO_ROOT / "ops" / "alert_rules.yml").read_text(encoding="utf-8"))
    rules = alerts["groups"][0]["rules"]
    assert len(rules) == 5
    for rule in rules:
        refs = set(re.findall(r"\bov_[a-z0-9_]+\b", rule["expr"]))
        assert refs, f"No ov_* metric referenced in alert {rule['alert']}"
        assert refs.issubset(emitted), f"Unknown metrics in alert {rule['alert']}: {refs - emitted}"

    ds = yaml.safe_load(
        (
            REPO_ROOT / "ops" / "grafana" / "provisioning" / "datasources" / "prometheus.yml"
        ).read_text(encoding="utf-8")
    )
    assert ds["datasources"][0]["uid"] == "prometheus"

    dash = json.loads(
        (REPO_ROOT / "ops" / "grafana" / "dashboards" / "ov_analytics_overview.json").read_text(
            encoding="utf-8"
        )
    )
    dash_metrics: set[str] = set()
    for panel in dash["panels"]:
        for tgt in panel["targets"]:
            dash_metrics.update(re.findall(r"\bov_[a-z0-9_]+\b", tgt["expr"]))
    assert dash_metrics
    assert dash_metrics.issubset(emitted), f"Unknown dashboard metrics: {dash_metrics - emitted}"


def _write_indexed_vos_frames(
    img_dir: Path,
    ann_dir: Path,
    *,
    num_frames: int = 3,
    box: tuple[int, int, int, int] = (8, 10, 24, 26),
) -> None:
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    x1, y1, x2, y2 = box
    for idx in range(num_frames):
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        img[y1:y2, x1:x2] = (50, 200, 50)
        cv2.imwrite(str(img_dir / f"{idx:05d}.jpg"), img)

        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[y1:y2, x1:x2] = 1
        cv2.imwrite(str(ann_dir / f"{idx:05d}.png"), mask)


def _write_sav_per_object_frames(sav_dir: Path, seq_id: str) -> None:
    """Create SA-V per-object Annotations_6fps/<seq>/<obj_id>/*.png with 0/255 masks."""
    img_dir = sav_dir / "JPEGImages_24fps" / seq_id
    obj0_dir = sav_dir / "Annotations_6fps" / seq_id / "000"
    obj1_dir = sav_dir / "Annotations_6fps" / seq_id / "001"
    img_dir.mkdir(parents=True, exist_ok=True)
    obj0_dir.mkdir(parents=True, exist_ok=True)
    obj1_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(3):
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        img[4:18, 4:18] = (20, 220, 20)
        img[14:28, 14:28] = (220, 20, 20)
        cv2.imwrite(str(img_dir / f"{idx:05d}.jpg"), img)

        m0 = np.zeros((32, 32), dtype=np.uint8)
        m0[4:18, 4:18] = 255
        cv2.imwrite(str(obj0_dir / f"{idx:05d}.png"), m0)

        m1 = np.zeros((32, 32), dtype=np.uint8)
        m1[14:28, 14:28] = 255
        cv2.imwrite(str(obj1_dir / f"{idx:05d}.png"), m1)


class _ExactBoxTracker:
    def __init__(self, *, drop_oids: set[int] | None = None) -> None:
        self._boxes: dict[str, dict[int, tuple[int, int, int, int]]] = {}
        self._drop_oids = drop_oids or set()
        self.ended: list[str] = []

    def start_session(
        self,
        session_id: str,
        first_frame_bgr: np.ndarray,
        prompts: Mapping[int, PromptSpec],
        *,
        frame_idx: int = 0,
        ts_ms: int = 0,
    ) -> dict[int, TrackMaskRecord]:
        per_obj: dict[int, tuple[int, int, int, int]] = {}
        out: dict[int, TrackMaskRecord] = {}
        for oid, spec in prompts.items():
            assert isinstance(spec, BoxPromptSpec)
            x1, y1, x2, y2 = (int(round(v)) for v in spec.xyxy)
            per_obj[oid] = (x1, y1, x2, y2)
            mask = np.zeros(first_frame_bgr.shape[:2], dtype=np.uint8)
            mask[y1:y2, x1:x2] = 1
            out[oid] = TrackMaskRecord(
                track_id=oid,
                frame_idx=frame_idx,
                ts_ms=ts_ms,
                class_label=str(spec.label or "obj"),
                mask_rle=encode_mask_rle(mask),
            )
        self._boxes[session_id] = per_obj
        return out

    def propagate_frame(
        self,
        session_id: str,
        frame_bgr: np.ndarray,
        *,
        frame_idx: int,
        ts_ms: int = 0,
    ) -> dict[int, TrackMaskRecord]:
        out: dict[int, TrackMaskRecord] = {}
        for oid, (x1, y1, x2, y2) in self._boxes[session_id].items():
            if oid in self._drop_oids:
                continue
            mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
            mask[y1:y2, x1:x2] = 1
            out[oid] = TrackMaskRecord(
                track_id=oid,
                frame_idx=frame_idx,
                ts_ms=ts_ms,
                class_label="obj",
                mask_rle=encode_mask_rle(mask),
            )
        return out

    def end_session(self, session_id: str) -> None:
        self.ended.append(session_id)


class _FixedGrounder:
    def __init__(self, *, empty: bool = False) -> None:
        self._empty = empty

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        if self._empty:
            return []
        return [
            OpenVocabDetection(
                xyxy=(8.0, 10.0, 24.0, 26.0),
                conf=0.9,
                label=prompts[0],
                prompt_index=0,
            )
        ]


def test_extended_vos_loaders_evaluation_and_edge_cases(tmp_path: Path) -> None:
    # 1. Official Meta SA-V per-object 000/ + 001/ layout with overlapping 0/255 masks
    sav_dir = tmp_path / "sav"
    _write_sav_per_object_frames(sav_dir, "sav_seq_01")
    sav_seqs = load_sav_sequences(sav_dir)
    assert len(sav_seqs) == 1 and sorted(sav_seqs[0].per_obj_ann_paths) == [1, 2]
    trk = _ExactBoxTracker()
    sav_res = evaluate_vos_sequence(sav_seqs[0], trk)
    assert sav_res["j_and_f_mean"] == 1.0
    assert sav_res["evaluated_frames"] == 2
    assert trk.ended == ["sav:sav_seq_01"]

    # Missing track output scores 0.0 for that object instead of dropping frames
    drop_trk = _ExactBoxTracker(drop_oids={2})
    partial_res = evaluate_vos_sequence(sav_seqs[0], drop_trk)
    assert partial_res["j_and_f_mean"] == pytest.approx(0.5)

    # 2. LVOS v2 official val/ subdirectory layout
    lvos_dir = tmp_path / "lvos"
    _write_indexed_vos_frames(
        lvos_dir / "val" / "JPEGImages" / "lvos_seq_01",
        lvos_dir / "val" / "Annotations" / "lvos_seq_01",
        num_frames=3,
    )
    lvos_seqs = load_lvos_sequences(lvos_dir)
    assert len(lvos_seqs) == 1
    lvos_res = evaluate_vos_sequence(lvos_seqs[0], trk)
    assert lvos_res["j_and_f_mean"] == 1.0

    # 3. Ref-YouTube-VOS layout + referring grounder miss & missing-grounder checks
    ref_dir = tmp_path / "ref_yt"
    _write_indexed_vos_frames(
        ref_dir / "valid" / "JPEGImages" / "yt_001",
        ref_dir / "valid" / "Annotations" / "yt_001",
        num_frames=3,
    )
    meta_dir = ref_dir / "meta_expressions" / "valid"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "yt_001": {
                        "frames": ["00000", "00001", "00002"],
                        "expressions": {
                            "0": {"exp": "a green square", "obj_id": "1"},
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    ref_seqs = load_ref_youtube_vos_sequences(ref_dir)
    assert len(ref_seqs) == 1 and ref_seqs[0].referring_prompt == "a green square"
    ref_res = evaluate_vos_sequence(ref_seqs[0], trk, grounder=_FixedGrounder())
    assert ref_res["j_and_f_mean"] == 1.0

    with pytest.raises(ValueError, match="grounder must not be None"):
        evaluate_vos_sequence(ref_seqs[0], trk, grounder=None)

    miss_res = evaluate_vos_sequence(ref_seqs[0], trk, grounder=_FixedGrounder(empty=True))
    assert miss_res["skipped"] is False
    assert miss_res["evaluated_frames"] == 2
    assert miss_res["j_and_f_mean"] == 0.0

    # 4. Ref-YouTube-VOS without GT Annotations fails fast
    ref_no_ann = tmp_path / "ref_no_ann"
    (ref_no_ann / "JPEGImages" / "yt_002").mkdir(parents=True)
    (ref_no_ann / "meta_expressions.json").write_text('{"videos":{}}', encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Annotations"):
        load_ref_youtube_vos_sequences(ref_no_ann)

    # 5. CLI exits cleanly with code 2 when --data-dir is missing or flags invalid
    assert extended_vos_main(["--dataset", "sav", "--data-dir", str(tmp_path / "missing")]) == 2
    assert (
        extended_vos_main(["--dataset", "sav", "--data-dir", str(sav_dir), "--max-seqs", "0"]) == 2
    )
