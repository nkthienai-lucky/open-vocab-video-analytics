"""The folder demo: ingest a directory of videos once, keep the index, search it."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from fastapi.testclient import TestClient

from ops import folder_demo
from ov_analytics.api import ServiceState
from ov_analytics.errors import ov_error
from ov_analytics.index.semantic_store import ObservationBatchItem, SemanticVideoIndex
from ov_analytics.schemas import NaturalLanguageQuery, OpenVocabDetection, PipelineConfig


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
    encoder: _Encoder | None = None,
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
            encoder=encoder or _Encoder(),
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
    app = folder_demo.create_folder_app(state, prompts=("dog",), host="127.0.0.1")
    with TestClient(app, base_url="http://127.0.0.1:8088") as client:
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


def test_file_names_that_are_not_utf8_are_skipped_and_logged(tmp_path: Path) -> None:
    root = tmp_path / "videos"
    good = _write_mp4(root / "good.mp4")
    bad = Path(os.fsdecode(os.fsencode(root) + b"/bad\xff.mp4"))
    bad.write_bytes(good.read_bytes())
    messages: list[str] = []
    assert list(folder_demo.scan_videos(root, log=messages.append)) == ["good.mp4"]
    assert len(messages) == 1 and "UTF-8" in messages[0]
    messages[0].encode("utf-8")  # printable on a UTF-8 terminal


def test_a_detector_that_fails_to_load_leaves_the_index_untouched(
    videos: Path, tmp_path: Path
) -> None:
    index_dir = tmp_path / "idx"
    _ingest(videos, index_dir)
    before = _snapshot(index_dir)
    manifest = (index_dir / "manifest.json").read_bytes()

    def _broken() -> _Grounder:
        raise RuntimeError("CUDA driver too old")

    index = folder_demo.open_index(index_dir, embedding_dim=8)
    try:
        with pytest.raises(RuntimeError, match="driver too old"):
            folder_demo.ingest_folder(
                videos,
                index_dir,
                index,
                encoder=_Encoder(),
                make_grounder=_broken,
                prompts=("cat",),  # would rebuild every video
                log=lambda _msg: None,
            )
    finally:
        index.close()
    assert _snapshot(index_dir) == before
    assert (index_dir / "manifest.json").read_bytes() == manifest


def test_a_new_encoder_revision_rebuilds_the_index(videos: Path, tmp_path: Path) -> None:
    _ingest(videos, tmp_path / "idx")
    newer = _Encoder()
    newer.revision = "r2"
    report, _ = _ingest(videos, tmp_path / "idx", encoder=newer)
    assert report.ingested == ["a.mp4", "trip/b.MP4"]
    assert report.reused == []


def test_an_index_dir_that_belongs_to_another_folder_is_refused(
    videos: Path, tmp_path: Path
) -> None:
    index_dir = tmp_path / "idx"
    _ingest(videos, index_dir)
    before = _snapshot(index_dir)
    other = tmp_path / "other"
    _write_mp4(other / "c.mp4")
    with pytest.raises(folder_demo.IndexFolderMismatchError, match="videos"):
        _ingest(other, index_dir)
    assert _snapshot(index_dir) == before
    report, _ = _ingest(videos / "trip" / "..", index_dir)  # same folder, other spelling
    assert report.reused == ["a.mp4", "trip/b.MP4"]


class _UnlinkingGrounder(_Grounder):
    def __init__(self, victim: Path) -> None:
        super().__init__()
        self._victim = victim

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        self._victim.unlink(missing_ok=True)
        return super().ground(frame_bgr, prompts, score_threshold=score_threshold)


def test_a_file_removed_before_its_turn_is_skipped(videos: Path, tmp_path: Path) -> None:
    grounder = _UnlinkingGrounder(videos / "trip" / "b.MP4")
    report, _ = _ingest(videos, tmp_path / "idx", grounder=grounder)
    assert report.ingested == ["a.mp4"]
    assert list(report.failed) == ["trip/b.MP4"]
    assert _snapshot(tmp_path / "idx")[0] == ["a.mp4"]


def test_a_file_removed_while_it_is_being_indexed_is_not_kept(videos: Path, tmp_path: Path) -> None:
    grounder = _UnlinkingGrounder(videos / "a.mp4")
    report, _ = _ingest(videos, tmp_path / "idx", grounder=grounder)
    assert report.ingested == ["trip/b.MP4"]
    assert list(report.failed) == ["a.mp4"]
    assert _snapshot(tmp_path / "idx")[0] == ["trip/b.MP4"]


class _LoadableEncoder(_Encoder):
    def load(self) -> None: ...

    def unload(self) -> None: ...


class _LoadableGrounder(_Grounder):
    device = "cuda:0"

    def load(self) -> None: ...

    def unload(self) -> None: ...


def test_a_second_run_on_the_same_index_is_refused(
    videos: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _must_not_load(**_kwargs: object) -> None:
        raise AssertionError("models must not be created while the index is locked")

    monkeypatch.setattr(folder_demo, "Siglip2Encoder", _must_not_load)
    monkeypatch.setattr(folder_demo, "Owlv2Adapter", _must_not_load)
    index_dir = tmp_path / "idx"
    with folder_demo.lock_index_dir(index_dir):
        code = folder_demo.run(videos, host="127.0.0.1", port=0, index_dir=index_dir)
    assert code == 2
    assert "already using" in capsys.readouterr().out
    assert not (index_dir / "index.sqlite3").exists()


def test_the_index_stays_locked_for_the_whole_run(
    videos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_dir = tmp_path / "idx"
    served: list[bool] = []

    def _serve(*_args: object, **_kwargs: object) -> None:
        with pytest.raises(folder_demo.IndexBusyError), folder_demo.lock_index_dir(index_dir):
            pass
        served.append(True)

    class _SmallIndexEncoder(_LoadableEncoder):
        def __init__(self, **_kwargs: object) -> None: ...

    real_open = folder_demo.open_index
    monkeypatch.setattr(folder_demo, "open_index", lambda path: real_open(path, embedding_dim=8))
    monkeypatch.setattr(folder_demo, "Siglip2Encoder", _SmallIndexEncoder)
    monkeypatch.setattr(folder_demo, "Owlv2Adapter", _LoadableGrounder)
    monkeypatch.setattr(folder_demo, "run_server", _serve)
    assert folder_demo.run(videos, host="127.0.0.1", port=0, index_dir=index_dir) == 0
    assert served == [True]
    with folder_demo.lock_index_dir(index_dir):
        pass  # released on exit


@pytest.mark.parametrize(
    ("bind", "host_header", "status"),
    [
        ("127.0.0.1", "127.0.0.1:8088", 200),
        ("127.0.0.1", "localhost:8088", 200),
        ("127.0.0.1", "[::1]:8088", 200),
        ("127.0.0.1", "attacker.example:8088", 400),
        ("localhost", "attacker.example", 400),
        ("::1", "attacker.example", 400),
        ("0.0.0.0", "gpu-box.lan:8088", 200),
    ],
)
def test_loopback_server_only_answers_to_loopback_host_names(
    tmp_path: Path, bind: str, host_header: str, status: int
) -> None:
    index = folder_demo.open_index(tmp_path / "idx", embedding_dim=8)
    state = ServiceState(
        cam_id="folder",
        index=index,
        text_encoder=_Encoder(),
        live_hub=LiveFrameHub(),
        manage_lifecycle=True,
    )
    app = folder_demo.create_folder_app(state, prompts=("dog",), host=bind)
    with TestClient(app) as client:
        response = client.get("/api/demo/library", headers={"host": host_header})
    assert response.status_code == status


@pytest.mark.parametrize(
    "manifest", [None, "{}", '{"videos": {}}'], ids=["no-manifest", "empty", "no-owner"]
)
def test_an_index_this_demo_did_not_create_is_refused(
    videos: Path, tmp_path: Path, manifest: str | None
) -> None:
    index_dir = tmp_path / "someone-elses"
    index = folder_demo.open_index(index_dir, embedding_dim=8)
    emb = np.eye(8, dtype=np.float32)[0]
    index.upsert_observations_batch(
        [
            ObservationBatchItem(1, f"cam-{n % 4}", "car", n, n * 40, (0, 0, 9, 9), 0.9, emb)
            for n in range(100)
        ]
    )
    index.close()
    if manifest is not None:
        (index_dir / "manifest.json").write_text(manifest)

    with pytest.raises(folder_demo.IndexFolderMismatchError, match="did not create"):
        _ingest(videos, index_dir)
    assert _snapshot(index_dir) == (["cam-0", "cam-1", "cam-2", "cam-3"], 100)


def test_a_run_interrupted_during_its_very_first_video_can_be_resumed(
    videos: Path, tmp_path: Path
) -> None:
    _ingest(videos, tmp_path / "clean")
    expected = _snapshot(tmp_path / "clean")

    index_dir = tmp_path / "idx"
    with pytest.raises(KeyboardInterrupt):
        _ingest(videos, index_dir, grounder=_Grounder(fail_after=3))
    cams, _ = _snapshot(index_dir)
    assert cams == ["a.mp4"], "rows must exist, or this does not exercise the ownership check"

    report, _ = _ingest(videos, index_dir)
    assert report.ingested == ["a.mp4", "trip/b.MP4"]
    assert _snapshot(index_dir) == expected


class _FailingOnceGrounder(_Grounder):
    """Raises on the fourth call, which is inside the first video and after rows were written."""

    def __init__(self, error: Callable[[], BaseException]) -> None:
        super().__init__()
        self._error = error

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        detections = super().ground(frame_bgr, prompts, score_threshold=score_threshold)
        if self.calls == 4:
            raise self._error()
        return detections


@pytest.mark.parametrize(
    "error",
    [
        lambda: ValueError("frame has an impossible shape"),
        lambda: ZeroDivisionError("zero-width frame"),
        lambda: cv2.error("resize failed"),
        lambda: ov_error("CV_GROUND_003", "frame[0] must be 3-channel BGR"),
    ],
    ids=["ValueError", "ZeroDivisionError", "cv2.error", "invalid-frame"],
)
def test_one_bad_video_does_not_stop_the_others(
    videos: Path, tmp_path: Path, error: Callable[[], BaseException]
) -> None:
    report, _ = _ingest(videos, tmp_path / "idx", grounder=_FailingOnceGrounder(error))
    assert list(report.failed) == ["a.mp4"]
    assert str(error()) in report.failed["a.mp4"]
    assert report.ingested == ["trip/b.MP4"]
    assert _snapshot(tmp_path / "idx")[0] == ["trip/b.MP4"], "no partial rows of the bad video"

    again, _ = _ingest(videos, tmp_path / "idx")
    assert again.ingested == ["a.mp4"], "a failed video is retried on the next run"


@pytest.mark.parametrize(
    "error",
    [
        lambda: ov_error("CV_VRAM_002", "CUDA out of memory"),
        lambda: ov_error("CV_VRAM_001", "VRAM ceiling exceeded"),
        lambda: ov_error("CV_GROUND_001", "failed to load OWLv2"),
        lambda: ov_error("CV_GROUND_002", "inference failed"),
        lambda: RuntimeError("CUDA error: device-side assert triggered"),
        lambda: MemoryError(),
    ],
    ids=["CV_VRAM_002", "CV_VRAM_001", "CV_GROUND_001", "CV_GROUND_002", "cuda", "MemoryError"],
)
def test_model_and_vram_errors_still_abort_the_run(
    videos: Path, tmp_path: Path, error: Callable[[], BaseException]
) -> None:
    grounder = _FailingOnceGrounder(error)
    with pytest.raises(type(error())):
        _ingest(videos, tmp_path / "idx", grounder=grounder)
    assert grounder.calls == 4, "nothing may be indexed after the failure"


def _rows(index_dir: Path) -> list[tuple[str, int]]:
    """Every persisted observation as `(uid, frame_idx)`, straight from the database."""
    with sqlite3.connect(index_dir / "index.sqlite3") as db:
        rows = db.execute("SELECT uid, frame_idx FROM observations ORDER BY uid").fetchall()
    return [(str(uid), int(frame)) for uid, frame in rows]


def _rows_of(index_dir: Path, cam: str) -> list[tuple[str, int]]:
    return [row for row in _rows(index_dir) if row[0].startswith(f"{cam}:")]


def test_an_interrupted_rebuild_keeps_every_video_searchable(
    videos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_dir = tmp_path / "idx"
    monkeypatch.setattr(folder_demo, "_MANIFEST_VERSION", 1)
    _ingest(videos, index_dir)
    before = _rows(index_dir)
    assert before

    monkeypatch.setattr(folder_demo, "_MANIFEST_VERSION", 999)
    with pytest.raises(KeyboardInterrupt):
        _ingest(videos, index_dir, grounder=_Grounder(fail_after=3))
    after = _rows(index_dir)
    assert set(before) <= set(after), "Ctrl+C during the first re-ingest must not drop old rows"

    report, _ = _ingest(videos, index_dir)
    assert report.ingested == ["a.mp4", "trip/b.MP4"]
    _ingest(videos, tmp_path / "clean")
    assert _snapshot(index_dir) == _snapshot(tmp_path / "clean"), "no old or partial rows remain"


def test_a_rebuild_interrupted_in_its_second_video_keeps_the_first_videos_new_rows(
    videos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_dir = tmp_path / "idx"
    monkeypatch.setattr(folder_demo, "_MANIFEST_VERSION", 1)
    _ingest(videos, index_dir)
    old_a, old_b = _rows_of(index_dir, "a.mp4"), _rows_of(index_dir, "trip/b.MP4")

    probe = _Grounder()
    only_a = tmp_path / "only-a"
    _write_mp4(only_a / "a.mp4")
    _ingest(only_a, tmp_path / "probe-idx", grounder=probe)

    monkeypatch.setattr(folder_demo, "_MANIFEST_VERSION", 999)
    with pytest.raises(KeyboardInterrupt):
        _ingest(videos, index_dir, grounder=_Grounder(fail_after=probe.calls + 3))
    new_a = _rows_of(index_dir, "a.mp4")
    assert new_a and not set(new_a) & set(old_a), "a.mp4 finished, so its rows are replaced"
    assert _rows_of(index_dir, "trip/b.MP4") == old_b, "b.MP4 did not finish, so its rows stay"

    report, _ = _ingest(videos, index_dir)
    assert report.reused == ["a.mp4"]
    assert report.ingested == ["trip/b.MP4"]
    _ingest(videos, tmp_path / "clean")
    assert _snapshot(index_dir) == _snapshot(tmp_path / "clean")


def test_a_rebuild_that_fails_on_an_unchanged_video_keeps_its_old_rows(
    videos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_dir = tmp_path / "idx"
    monkeypatch.setattr(folder_demo, "_MANIFEST_VERSION", 1)
    _ingest(videos, index_dir)
    old_a = _rows_of(index_dir, "a.mp4")

    monkeypatch.setattr(folder_demo, "_MANIFEST_VERSION", 999)
    failing = _FailingOnceGrounder(lambda: ValueError("decoder hiccup"))
    report, _ = _ingest(videos, index_dir, grounder=failing)
    assert list(report.failed) == ["a.mp4"]
    assert _rows_of(index_dir, "a.mp4") == old_a
    assert folder_demo.open_index(index_dir, embedding_dim=8).camera_ids() == [
        "a.mp4",
        "trip/b.MP4",
    ]

    again, _ = _ingest(videos, index_dir)
    assert again.ingested == ["a.mp4"], "it is still retried on the next run"


def test_folder_ingest_uses_the_search_profile(
    videos: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs: list[PipelineConfig] = []
    real = folder_demo.HotPathPipeline

    def _spy(config: PipelineConfig, **kwargs: Any) -> Any:
        configs.append(config)
        return real(config, **kwargs)

    monkeypatch.setattr(folder_demo, "HotPathPipeline", _spy)
    _ingest(videos, tmp_path / "idx")
    assert configs
    for config in configs:
        assert config == PipelineConfig.for_open_vocab_search(
            cam_id=config.cam_id, embedding_dim=8, store_thumbnails=True
        )


def test_replace_camera_is_visible_to_search_without_reopening(tmp_path: Path) -> None:
    index = SemanticVideoIndex(tmp_path / "i.sqlite3", embedding_dim=8, gallery_backend="python")
    emb = np.eye(8, dtype=np.float32)[0]

    def _item(cam: str, frame: int) -> ObservationBatchItem:
        return ObservationBatchItem(1, cam, "dog", frame, frame * 40, (0, 0, 9, 9), 0.9, emb)

    index.upsert_observations_batch([_item("a.mp4", 0), _item("a.mp4", 5), _item("b.mp4", 0)])
    index.upsert_observations_batch([_item(".reindexing/a.mp4", 7)])
    try:
        index.replace_camera(".reindexing/a.mp4", "a.mp4")
        matches = index.query(
            NaturalLanguageQuery(query_text="a dog", top_k=10), emb.astype(np.float32)
        )
        assert sorted((m.cam_id, m.frame_idx) for m in matches) == [("a.mp4", 7), ("b.mp4", 0)]
        assert (len(index), index.observation_count(), index.track_count()) == (2, 2, 2)
    finally:
        index.close()
