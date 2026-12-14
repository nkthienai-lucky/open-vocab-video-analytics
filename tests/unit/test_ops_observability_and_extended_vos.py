"""Unit tests for Grafana/Prometheus observability assets and extended VOS harness."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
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


def _write_synthetic_vos_frames(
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


class _ExactBoxTracker:
    def __init__(self) -> None:
        self._boxes: dict[str, tuple[int, tuple[int, int, int, int]]] = {}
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
        oid, spec = next(iter(prompts.items()))
        assert isinstance(spec, BoxPromptSpec)
        x1, y1, x2, y2 = (int(round(v)) for v in spec.xyxy)
        self._boxes[session_id] = (oid, (x1, y1, x2, y2))
        mask = np.zeros(first_frame_bgr.shape[:2], dtype=np.uint8)
        mask[y1:y2, x1:x2] = 1
        return {
            oid: TrackMaskRecord(
                track_id=oid,
                frame_idx=frame_idx,
                ts_ms=ts_ms,
                class_label=str(spec.label or "obj"),
                mask_rle=encode_mask_rle(mask),
            )
        }

    def propagate_frame(
        self,
        session_id: str,
        frame_bgr: np.ndarray,
        *,
        frame_idx: int,
        ts_ms: int = 0,
    ) -> dict[int, TrackMaskRecord]:
        oid, (x1, y1, x2, y2) = self._boxes[session_id]
        mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
        mask[y1:y2, x1:x2] = 1
        return {
            oid: TrackMaskRecord(
                track_id=oid,
                frame_idx=frame_idx,
                ts_ms=ts_ms,
                class_label="obj",
                mask_rle=encode_mask_rle(mask),
            )
        }

    def end_session(self, session_id: str) -> None:
        self.ended.append(session_id)


class _FixedGrounder:
    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        return [
            OpenVocabDetection(
                xyxy=(8.0, 10.0, 24.0, 26.0),
                conf=0.9,
                label=prompts[0],
                prompt_index=0,
            )
        ]


def test_extended_vos_loaders_and_evaluation(tmp_path: Path) -> None:
    # 1. SA-V 24fps/6fps layout
    sav_dir = tmp_path / "sav"
    _write_synthetic_vos_frames(
        sav_dir / "JPEGImages_24fps" / "sav_seq_01",
        sav_dir / "Annotations_6fps" / "sav_seq_01",
        num_frames=3,
    )
    sav_seqs = load_sav_sequences(sav_dir)
    assert len(sav_seqs) == 1 and sav_seqs[0].seq_id == "sav_seq_01"
    trk = _ExactBoxTracker()
    sav_res = evaluate_vos_sequence(sav_seqs[0], trk)
    assert sav_res["j_and_f_mean"] == 1.0
    assert sav_res["evaluated_frames"] == 2
    assert trk.ended == ["sav:sav_seq_01"]

    # 2. LVOS v2 layout
    lvos_dir = tmp_path / "lvos"
    _write_synthetic_vos_frames(
        lvos_dir / "JPEGImages" / "lvos_seq_01",
        lvos_dir / "Annotations" / "lvos_seq_01",
        num_frames=3,
    )
    lvos_seqs = load_lvos_sequences(lvos_dir)
    assert len(lvos_seqs) == 1
    lvos_res = evaluate_vos_sequence(lvos_seqs[0], trk)
    assert lvos_res["j_and_f_mean"] == 1.0

    # 3. Ref-YouTube-VOS layout
    ref_dir = tmp_path / "ref_yt"
    _write_synthetic_vos_frames(
        ref_dir / "JPEGImages" / "yt_001",
        ref_dir / "Annotations" / "yt_001",
        num_frames=3,
    )
    (ref_dir / "meta_expressions.json").write_text(
        json.dumps(
            {
                "videos": {
                    "yt_001": {
                        "expressions": {
                            "0": {"exp": "a green square", "obj_id": "1"},
                        }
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
