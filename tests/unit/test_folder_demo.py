"""The folder demo: ingest a directory of videos once, keep the index, search it."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from fastapi.testclient import TestClient

from ops import folder_demo
from ov_analytics.api import ServiceState
from ov_analytics.index.semantic_store import ObservationBatchItem, SemanticVideoIndex
from ov_analytics.schemas import OpenVocabDetection


def _write_mp4(path: Path, *, frames: int = 30) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 240))
    assert writer.isOpened()
    tile = np.kron(np.indices((12, 12)).sum(axis=0) % 2, np.ones((10, 10)))
    patch = np.repeat((140 + 110 * tile).astype(np.uint8)[:, :, None], 3, axis=2)
    for i in range(frames):
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        x = 40 + 2 * i
        img[60:180, x : x + 120] = patch
        writer.write(img)
    writer.release()
    return path


class _Grounder:
    estimated_vram_mb = 0

    def __init__(self, *, fail_after: int | None = None) -> None:
        self.calls = 0
        self._fail_after = fail_after

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        _ = score_threshold
        self.calls += 1
        if self._fail_after is not None and self.calls > self._fail_after:
            raise KeyboardInterrupt
        ys, xs = np.nonzero(frame_bgr[:, :, 0] > 100)
        if xs.size == 0:
            return []
        box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
        return [OpenVocabDetection(xyxy=box, conf=0.9, label=prompts[0], prompt_index=0)]


class _Encoder:
    dim = 8
    estimated_vram_mb = 0
    model_id = "fake/encoder"
    revision = "r1"
    logit_scale = 10.0
    logit_bias = -2.0

    def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(crops), 8), dtype=np.float32)
        out[:, 0] = 1.0
        return out

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), 8), dtype=np.float32)
        out[:, 0] = 1.0
        return out


@pytest.fixture
def videos(tmp_path: Path) -> Path:
    root = tmp_path / "videos"
    _write_mp4(root / "a.mp4")
    _write_mp4(root / "trip" / "b.MP4")
    (root / "notes.txt").write_text("not a video")
    return root


def _ingest(
    videos: Path,
    index_dir: Path,
    *,
    grounder: _Grounder | None = None,
    prompts: tuple[str, ...] = ("dog",),
) -> tuple[folder_demo.IngestReport, list[_Grounder]]:
    """One 'process': open the index, sync it with the folder, close it."""
    made: list[_Grounder] = []

    def _make() -> _Grounder:
        made.append(grounder or _Grounder())
        return made[-1]

    index = folder_demo.open_index(index_dir, embedding_dim=8)
    try:
        report = folder_demo.ingest_folder(
            videos,
            index_dir,
            index,
            encoder=_Encoder(),
            make_grounder=_make,
            prompts=prompts,
            log=lambda _msg: None,
        )
    finally:
        index.close()
    return report, made


def _snapshot(index_dir: Path) -> tuple[list[str], int]:
    index = folder_demo.open_index(index_dir, embedding_dim=8)
    try:
        return index.camera_ids(), index.observation_count()
    finally:
        index.close()


def test_delete_camera_removes_its_rows_and_search_entries_only(tmp_path: Path) -> None:
    index = SemanticVideoIndex(tmp_path / "i.sqlite3", embedding_dim=8, gallery_backend="python")
    emb = np.eye(8, dtype=np.float32)[0]

    def _item(cam: str, frame: int) -> ObservationBatchItem:
        return ObservationBatchItem(1, cam, "dog", frame, frame * 40, (0, 0, 9, 9), 0.9, emb)

    index.upsert_observations_batch([_item("a.mp4", 0), _item("a.mp4", 5), _item("b.mp4", 0)])
    try:
        assert index.camera_ids() == ["a.mp4", "b.mp4"]
        assert index.delete_camera("a.mp4") == 2
        assert index.camera_ids() == ["b.mp4"]
        assert (len(index), index.observation_count(), index.track_count()) == (1, 1, 1)
        assert index.delete_camera("a.mp4") == 0
    finally:
        index.close()


def test_first_run_indexes_every_video_under_its_relative_path(
    videos: Path, tmp_path: Path
) -> None:
    report, made = _ingest(videos, tmp_path / "idx")
    assert report.ingested == ["a.mp4", "trip/b.MP4"]
    assert report.reused == [] and report.failed == {}
    assert len(made) == 1, "one detector instance for the whole folder"
    cams, observations = _snapshot(tmp_path / "idx")
    assert cams == ["a.mp4", "trip/b.MP4"]
    assert observations >= 2


def test_second_run_does_not_ingest_or_load_the_detector(videos: Path, tmp_path: Path) -> None:
    _ingest(videos, tmp_path / "idx")
    before = _snapshot(tmp_path / "idx")
    report, made = _ingest(videos, tmp_path / "idx")
    assert report.ingested == []
    assert report.reused == ["a.mp4", "trip/b.MP4"]
    assert made == []
    assert _snapshot(tmp_path / "idx") == before


def test_only_a_changed_video_is_ingested_again(videos: Path, tmp_path: Path) -> None:
    _ingest(videos, tmp_path / "idx")
    before = _snapshot(tmp_path / "idx")
    stat = (videos / "a.mp4").stat()
    os.utime(videos / "a.mp4", ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    report, _ = _ingest(videos, tmp_path / "idx")
    assert report.ingested == ["a.mp4"]
    assert report.reused == ["trip/b.MP4"]
    assert _snapshot(tmp_path / "idx") == before, "old rows of a.mp4 must be replaced, not added"


def test_a_removed_video_leaves_the_index(videos: Path, tmp_path: Path) -> None:
    _ingest(videos, tmp_path / "idx")
    (videos / "a.mp4").unlink()
    report, made = _ingest(videos, tmp_path / "idx")
    assert report.removed == ["a.mp4"]
    assert made == []
    assert _snapshot(tmp_path / "idx")[0] == ["trip/b.MP4"]


def test_changing_the_prompts_rebuilds_the_index(videos: Path, tmp_path: Path) -> None:
    _ingest(videos, tmp_path / "idx")
    report, _ = _ingest(videos, tmp_path / "idx", prompts=("cat",))
    assert report.ingested == ["a.mp4", "trip/b.MP4"]


def test_an_interrupted_video_is_redone_without_duplicates(videos: Path, tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean"
    _ingest(videos, clean_dir)
    expected = _snapshot(clean_dir)

    probe = _Grounder()
    only_a = tmp_path / "only-a"
    _write_mp4(only_a / "a.mp4")
    _ingest(only_a, tmp_path / "probe-idx", grounder=probe)

    with pytest.raises(KeyboardInterrupt):
        _ingest(videos, tmp_path / "idx", grounder=_Grounder(fail_after=probe.calls + 3))
    cams, observations = _snapshot(tmp_path / "idx")
    assert "trip/b.MP4" in cams and observations < expected[1], "b.MP4 must be half written"

    report, _ = _ingest(videos, tmp_path / "idx")
    assert report.reused == ["a.mp4"]
    assert report.ingested == ["trip/b.MP4"]
    assert _snapshot(tmp_path / "idx") == expected


def test_an_unreadable_file_is_reported_and_retried_next_time(videos: Path, tmp_path: Path) -> None:
    (videos / "broken.mp4").write_bytes(b"not a video")
    report, _ = _ingest(videos, tmp_path / "idx")
    assert report.ingested == ["a.mp4", "trip/b.MP4"]
    assert list(report.failed) == ["broken.mp4"]
    again, _ = _ingest(videos, tmp_path / "idx")
    assert list(again.failed) == ["broken.mp4"]


def test_index_directory_is_stable_per_folder_and_outside_it(tmp_path: Path) -> None:
    a = folder_demo.index_dir_for(tmp_path / "clips")
    assert a == folder_demo.index_dir_for(tmp_path / "x" / ".." / "clips")
    assert a != folder_demo.index_dir_for(tmp_path / "other" / "clips")
    assert tmp_path not in a.parents


def test_search_page_returns_moments_after_a_restart(videos: Path, tmp_path: Path) -> None:
    _ingest(videos, tmp_path / "idx")
    index = folder_demo.open_index(tmp_path / "idx", embedding_dim=8)
    state = ServiceState(
        cam_id="folder",
        index=index,
        text_encoder=_Encoder(),
        live_hub=LiveFrameHub(),
        manage_lifecycle=True,
    )
    with TestClient(folder_demo.create_folder_app(state, prompts=("dog",))) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "/api/v1/query" in page.text
        assert "/api/v1/observations/thumbnail?uid=" in page.text
        library = client.get("/api/demo/library").json()
        assert library["videos"] == ["a.mp4", "trip/b.MP4"]
        assert library["prompts"] == ["dog"]

        res = client.post("/api/v1/query", json={"query_text": "a dog", "deduplicate_tracks": True})
        matches = res.json()["matches"]
        assert {m["cam_id"] for m in matches} == {"a.mp4", "trip/b.MP4"}
        for m in matches:
            assert m["track_t_start_ms"] <= m["t_start_ms"] <= m["track_t_end_ms"] <= 1200
            thumb = client.get("/api/v1/observations/thumbnail", params={"uid": m["uid"]})
            assert thumb.status_code == 200
            assert cv2.imdecode(np.frombuffer(thumb.content, np.uint8), 1) is not None
