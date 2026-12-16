"""Regression: async grounding must crop embeddings from the frame that was grounded."""

from __future__ import annotations

import gc
import sqlite3
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from cv_edge_sdk.ingest.protocol import VideoFrame

from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.pipeline import AsyncKeyframeGrounder, HotPathPipeline
from ov_analytics.schemas import MotionGateConfig, OpenVocabDetection, PipelineConfig

_H, _W = 240, 640
_SIDE = 60
_STEP_PX = 20
_BACKGROUND = 30
# (BGR channel that is saturated, top edge of the square) per object label.
_OBJECTS = {"red": (2, 30), "blue": (0, 150)}


def _object_box(label: str, frame_idx: int) -> tuple[float, float, float, float]:
    x1 = 20 + _STEP_PX * frame_idx
    y1 = _OBJECTS[label][1]
    return (float(x1), float(y1), float(x1 + _SIDE), float(y1 + _SIDE))


def _render(frame_idx: int, labels: Sequence[str]) -> VideoFrame:
    img = np.full((_H, _W, 3), _BACKGROUND, dtype=np.uint8)
    for label in labels:
        x1, y1, x2, y2 = (int(v) for v in _object_box(label, frame_idx))
        img[y1:y2, x1:x2] = 0
        img[y1:y2, x1:x2, _OBJECTS[label][0]] = 255
    return VideoFrame(frame_idx, frame_idx * 33, img, "cam-move")


def _color_fraction(crop: np.ndarray, label: str) -> float:
    ch = _OBJECTS[label][0]
    others = [c for c in range(3) if c != ch]
    hit = (crop[..., ch] > 200) & (crop[..., others[0]] < 60) & (crop[..., others[1]] < 60)
    return float(hit.mean())


class _SteppedGrounder:
    """Color-threshold detector. Calls after the first block until `release_one()`."""

    estimated_vram_mb = 0

    def __init__(self, labels: Sequence[str]) -> None:
        self._labels = tuple(labels)
        self._permits = threading.Semaphore(0)
        self._calls = 0
        self._open = False

    def release_one(self) -> None:
        self._permits.release()

    def open_forever(self) -> None:
        self._open = True
        self._permits.release(1000)

    def ground(
        self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
    ) -> list[OpenVocabDetection]:
        _ = (prompts, score_threshold)
        self._calls += 1
        if self._calls > 1:
            assert self._permits.acquire(timeout=10.0)
            if self._open:
                return []
        dets: list[OpenVocabDetection] = []
        for label in self._labels:
            ch = _OBJECTS[label][0]
            others = [c for c in range(3) if c != ch]
            mask = (
                (frame_bgr[..., ch] > 200)
                & (frame_bgr[..., others[0]] < 60)
                & (frame_bgr[..., others[1]] < 60)
            )
            ys, xs = np.nonzero(mask)
            if xs.size == 0:
                continue
            dets.append(
                OpenVocabDetection(
                    xyxy=(
                        float(xs.min()),
                        float(ys.min()),
                        float(xs.max() + 1),
                        float(ys.max() + 1),
                    ),
                    conf=0.9,
                    label=label,
                    prompt_index=0,
                )
            )
        return dets


class _RecordingEncoder:
    dim = 8
    estimated_vram_mb = 0

    def __init__(self) -> None:
        self.crops: list[np.ndarray] = []

    def encode_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        self.crops.extend(np.array(c, copy=True) for c in crops)
        out = np.zeros((len(crops), 8), dtype=np.float32)
        out[:, 0] = 1.0
        return out

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        return np.ones((len(texts), 8), dtype=np.float32)


def _wait_completed(hp: HotPathPipeline, n: int) -> None:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        ag = hp._async_grounder
        if ag is not None and ag.stats()["completed"] >= n:
            return
        time.sleep(0.005)
    raise AssertionError(f"async grounder did not complete {n} job(s)")


@pytest.mark.parametrize("async_embedding", [False, True], ids=["sync-embed", "async-embed"])
@pytest.mark.parametrize("backend", ["python", "auto"])
@pytest.mark.parametrize("labels", [("red",), ("red", "blue")], ids=["one-object", "two-objects"])
def test_async_crops_come_from_the_grounded_frame(
    tmp_path: Path,
    async_embedding: bool,
    backend: Literal["python", "auto"],
    labels: tuple[str, ...],
) -> None:
    db_path = tmp_path / "crop.sqlite3"
    index = SemanticVideoIndex(db_path, embedding_dim=8, gallery_backend="python")
    grounder = _SteppedGrounder(labels)
    encoder = _RecordingEncoder()
    hp = HotPathPipeline(
        PipelineConfig(
            cam_id="cam-move",
            embedding_dim=8,
            keyframe_interval=1,
            enable_cmc=False,
            enable_reid_recovery=backend == "auto",  # exercise both with and without Re-ID
            adaptive_keyframe_stride=False,
            motion_gate=MotionGateConfig(enabled=False),
            async_grounding=True,
            async_embedding=async_embedding,
        ),
        grounder=grounder,
        encoder=encoder,
        index=index,
        tracker_backend=backend,
        publish_jpeg=False,
    )
    source_idx, arrival_idx = 1, 7
    try:
        first = hp.process_frame(_render(0, labels), list(labels))
        assert first.ran_grounder
        assert first.detection_frame_idx == 0
        assert hp.drain_async()
        assert len(encoder.crops) == len(labels)
        encoder.crops.clear()

        # Frame 1 is grounded in the background and only finishes after frame 6.
        for i in range(source_idx, arrival_idx):
            res = hp.process_frame(_render(i, labels), list(labels))
            assert not res.ran_grounder
            assert res.detection_frame_idx is None
            if i == source_idx:
                ag = hp._async_grounder
                assert ag is not None
                deadline = time.monotonic() + 5.0
                while grounder._calls < 2 and time.monotonic() < deadline:
                    time.sleep(0.005)
                assert grounder._calls == 2, "worker must have picked up frame 1"
        grounder.release_one()
        _wait_completed(hp, 1)

        arrived = hp.process_frame(_render(arrival_idx, labels), list(labels))
        assert arrived.ran_grounder
        assert arrived.detection_frame_idx == source_idx
        assert hp.drain_async()

        assert len(encoder.crops) == len(labels)
        for label in labels:
            best = max(_color_fraction(c, label) for c in encoder.crops)
            assert best > 0.95, f"indexed crop for {label!r} holds {best:.2f} object pixels"
    finally:
        grounder.open_forever()
        hp.close()
        index.close()

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT t.class_label, o.frame_idx, o.ts_ms, o.x1, o.y1, o.x2, o.y2
            FROM observations o JOIN tracks t ON t.track_uid = o.track_uid
            WHERE o.frame_idx != 0
            """
        ).fetchall()
    assert len(rows) == len(labels)
    for label, frame_idx, ts_ms, *box in rows:
        assert (frame_idx, ts_ms) == (source_idx, source_idx * 33)
        assert tuple(box) == pytest.approx(_object_box(label, source_idx), abs=1.0)


def test_async_grounder_retains_at_most_one_completed_frame() -> None:
    """4K guard: an idle worker holds no frame once the result has been consumed."""

    class _Instant:
        def ground(
            self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[OpenVocabDetection]:
            _ = (frame_bgr, prompts, score_threshold)
            return []

    ag = AsyncKeyframeGrounder(_Instant())
    ag.start()
    refs: list[weakref.ref[np.ndarray]] = []
    try:
        for i in range(3):
            # Backed by bytes, so it is stored by reference and the weakref tracks it.
            frame = np.frombuffer(bytes([i]) * (64 * 64 * 3), dtype=np.uint8).reshape(64, 64, 3)
            refs.append(weakref.ref(frame))
            ag.submit(i, frame, ["car"], ts_ms=i * 33)
            del frame
            deadline = time.monotonic() + 5.0
            while ag.stats()["completed"] < i + 1 and time.monotonic() < deadline:
                time.sleep(0.005)
            gc.collect()
            assert sum(r() is not None for r in refs) == 1, "only the unconsumed result frame"

        res = ag.poll_result()
        assert res is not None and res.frame_bgr is not None
        assert (res.frame_idx, res.ts_ms) == (2, 66)
        assert int(res.frame_bgr[0, 0, 0]) == 2
        del res
        # The worker drops its own `job` reference just after publishing the result.
        deadline = time.monotonic() + 5.0
        while any(r() is not None for r in refs) and time.monotonic() < deadline:
            time.sleep(0.005)
            gc.collect()
        assert all(r() is None for r in refs)
    finally:
        ag.stop()


def _readonly_view_of_writable_array(value: int) -> tuple[np.ndarray, np.ndarray]:
    base = np.full((32, 32, 3), value, dtype=np.uint8)
    view = base[:]
    view.flags.writeable = False
    return view, base


def _readonly_view_of_bytearray(value: int) -> tuple[np.ndarray, np.ndarray]:
    buf = bytearray([value]) * (32 * 32 * 3)
    view = np.frombuffer(memoryview(buf).toreadonly(), dtype=np.uint8).reshape(32, 32, 3)
    return view, np.frombuffer(buf, dtype=np.uint8).reshape(32, 32, 3)


def _locked_owner_with_locked_view_of_it(value: int) -> tuple[np.ndarray, np.ndarray]:
    base = np.full((48, 32, 3), value, dtype=np.uint8)
    writer = base[:32]  # taken while the owner was still writable, so it stays writable
    base.flags.writeable = False
    view = base[:32]
    return view, writer


@pytest.mark.parametrize(
    "make",
    [
        _readonly_view_of_writable_array,
        _readonly_view_of_bytearray,
        _locked_owner_with_locked_view_of_it,
    ],
    ids=["view-of-writable-array", "view-of-bytearray", "view-of-locked-array"],
)
def test_async_grounder_copies_readonly_views_over_mutable_memory(
    make: Callable[[int], tuple[np.ndarray, np.ndarray]],
) -> None:
    """A producer may reuse the buffer behind a read-only view as soon as submit() returns."""
    release = threading.Event()

    class _Blocked:
        def ground(
            self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[OpenVocabDetection]:
            _ = (frame_bgr, prompts, score_threshold)
            assert release.wait(timeout=10.0)
            return []

    view, writer = make(7)
    assert not view.flags.writeable
    ag = AsyncKeyframeGrounder(_Blocked())
    ag.start()
    try:
        ag.submit(0, view, ["car"])
        writer[...] = 200  # the producer writes the next frame into the same memory
        release.set()
        deadline = time.monotonic() + 5.0
        res = None
        while res is None and time.monotonic() < deadline:
            res = ag.poll_result()
            time.sleep(0.005)
        assert res is not None and res.frame_bgr is not None
        assert int(res.frame_bgr.min()) == int(res.frame_bgr.max()) == 7
    finally:
        release.set()
        ag.stop()


def test_async_grounder_does_not_copy_frames_backed_by_bytes() -> None:
    frame = np.frombuffer(bytes(32 * 32 * 3), dtype=np.uint8).reshape(32, 32, 3)

    class _Instant:
        def ground(
            self, frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25
        ) -> list[OpenVocabDetection]:
            _ = (frame_bgr, prompts, score_threshold)
            return []

    ag = AsyncKeyframeGrounder(_Instant())
    ag.start()
    try:
        ag.submit(0, frame, ["car"])
        deadline = time.monotonic() + 5.0
        res = None
        while res is None and time.monotonic() < deadline:
            res = ag.poll_result()
            time.sleep(0.005)
        assert res is not None and res.frame_bgr is frame
    finally:
        ag.stop()
