"""CPU-verifiable unit tests for Sam2VideoTrackerAdapter, eviction, PNG decoder, and store."""

from __future__ import annotations

import json
import logging
import struct
import sys
import types
import zlib
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from cv_edge_sdk.observability.errors import AppError

from eval.bench_m3_sam2_tracking import _read_png_index_mask
from ov_analytics.adapters import BaseVideoMaskTracker, Sam2VideoTrackerAdapter, SyntheticGrounder
from ov_analytics.adapters.sam2_tracker import _evict_session_frames
from ov_analytics.index.semantic_store import SemanticVideoIndex
from ov_analytics.masks.rle import decode_mask_rle, encode_mask_rle
from ov_analytics.runtime.vram_governor import VramBudgetGovernor
from ov_analytics.schemas import (
    BoxPromptSpec,
    PointPromptSpec,
    TextPromptSpec,
    TrackMaskRecord,
    VramBudgetConfig,
)


class _FakeTensor:
    """Minimal tensor stand-in supporting .detach().float().cpu().numpy()."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float32)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._arr.shape)

    def detach(self) -> _FakeTensor:
        return self

    def float(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeSam2Session:
    """Reproduces HF Sam2VideoInferenceSession registration order & memory dicts."""

    def __init__(self) -> None:
        self.obj_ids: list[int] = []
        self.obj_with_new_inputs: list[int] = []
        self.processed_frames: dict[int, Any] = {}
        self.output_dict_per_obj: dict[int, dict[str, dict[int, Any]]] = {}
        self.frames_tracked_per_obj: dict[int, dict[int, bool]] = {}
        self.point_inputs_per_obj: dict[int, dict[int, Any]] = {}
        self.mask_inputs_per_obj: dict[int, dict[int, Any]] = {}


class _FakeSam2Processor:
    """Fake processor mirroring add_inputs_to_inference_session overwrite behavior."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.last_session: _FakeSam2Session | None = None

    def init_video_session(self, **kwargs: Any) -> _FakeSam2Session:
        sess = _FakeSam2Session()
        self.last_session = sess
        return sess

    def add_inputs_to_inference_session(
        self,
        *,
        inference_session: _FakeSam2Session,
        frame_idx: int,
        obj_ids: list[int],
        input_boxes: Any = None,
        input_points: Any = None,
        input_labels: Any = None,
        original_size: tuple[int, int] = (0, 0),
    ) -> None:
        self.calls.append(
            {
                "frame_idx": frame_idx,
                "obj_ids": list(obj_ids),
                "input_boxes": input_boxes,
                "input_points": input_points,
                "input_labels": input_labels,
                "original_size": original_size,
            }
        )
        for oid in obj_ids:
            if oid not in inference_session.obj_ids:
                inference_session.obj_ids.append(oid)
                inference_session.output_dict_per_obj[oid] = {
                    "cond_frame_outputs": {},
                    "non_cond_frame_outputs": {},
                }
                inference_session.frames_tracked_per_obj[oid] = {}
                inference_session.point_inputs_per_obj[oid] = {}
                inference_session.mask_inputs_per_obj[oid] = {}
            if input_points is not None:
                inference_session.point_inputs_per_obj[oid][frame_idx] = input_points
        # Mirrors HF Sam2VideoProcessor line 734: overwrites obj_with_new_inputs per call.
        inference_session.obj_with_new_inputs = list(obj_ids)

    def __call__(self, *, images: Any, return_tensors: str = "pt") -> dict[str, Any]:
        return {"pixel_values": images}

    def post_process_masks(
        self,
        pred_masks: list[_FakeTensor],
        *,
        original_sizes: list[list[int]],
        binarize: bool = False,
    ) -> list[_FakeTensor]:
        return pred_masks


class _FakeSam2Model:
    """Fake SAM 2.1 model returning logits keyed by session.obj_ids registration order."""

    def __init__(
        self,
        *,
        logits_by_obj: dict[int, np.ndarray] | None = None,
        override_logits: np.ndarray | None = None,
        raise_exc: Exception | None = None,
    ) -> None:
        self._logits_by_obj = logits_by_obj or {}
        self._override_logits = override_logits
        self._raise_exc = raise_exc
        self.seen_obj_with_new_inputs: list[int] = []

    def __call__(
        self,
        *,
        inference_session: _FakeSam2Session,
        frame: Any,
        frame_idx: int,
    ) -> Any:
        if self._raise_exc is not None:
            raise self._raise_exc
        self.seen_obj_with_new_inputs = list(inference_session.obj_with_new_inputs)
        inference_session.processed_frames[frame_idx] = frame
        bucket = "cond_frame_outputs" if frame_idx == 0 else "non_cond_frame_outputs"
        for oid in inference_session.obj_ids:
            inference_session.output_dict_per_obj[oid][bucket][frame_idx] = f"out_{frame_idx}"
            inference_session.frames_tracked_per_obj[oid][frame_idx] = True

        if self._override_logits is not None:
            stacked = self._override_logits
        else:
            layers = [self._logits_by_obj[oid] for oid in inference_session.obj_ids]
            stacked = np.stack(layers, axis=0)[:, None, :, :]
        return types.SimpleNamespace(pred_masks=_FakeTensor(stacked))


def _install_fake_ml_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide lightweight sys.modules stubs for torch & PIL without importing them."""
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: False,
        reset_peak_memory_stats=lambda _dev: None,
        max_memory_allocated=lambda _dev: 0,
        empty_cache=lambda: None,
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: nullcontext()  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]

    fake_image_mod = types.ModuleType("PIL.Image")
    fake_image_mod.fromarray = lambda arr: arr  # type: ignore[attr-defined]
    fake_pil_pkg = types.ModuleType("PIL")
    fake_pil_pkg.Image = fake_image_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil_pkg)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_image_mod)


def _attach_fakes(
    adapter: Sam2VideoTrackerAdapter,
    processor: _FakeSam2Processor,
    model: _FakeSam2Model,
) -> None:
    adapter._processor = processor
    adapter._model = model
    adapter._torch_dtype = "float32"


def _build_png(
    arr: np.ndarray,
    *,
    filter_type: int = 0,
    color_type: int = 3,
    interlace: int = 0,
    corrupt_scanline: bool = False,
) -> bytes:
    """Encode an 8-bit PNG in pure stdlib supporting filter types 0..4 for unit tests."""
    h, w = arr.shape

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + ctype
            + data
            + struct.pack(">I", zlib.crc32(ctype + data))
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, interlace)
    raw_rows = bytearray()
    prev = np.zeros(w, dtype=np.uint8)
    for y in range(h):
        row = arr[y]
        raw_rows.append(filter_type)
        if filter_type == 0:
            raw_rows.extend(row.tobytes())
        elif filter_type == 1:
            for x in range(w):
                left = int(row[x - 1]) if x > 0 else 0
                raw_rows.append((int(row[x]) - left) & 0xFF)
        elif filter_type == 2:
            for x in range(w):
                raw_rows.append((int(row[x]) - int(prev[x])) & 0xFF)
        elif filter_type == 3:
            for x in range(w):
                left = int(row[x - 1]) if x > 0 else 0
                raw_rows.append((int(row[x]) - ((left + int(prev[x])) >> 1)) & 0xFF)
        elif filter_type == 4:
            for x in range(w):
                left = int(row[x - 1]) if x > 0 else 0
                up = int(prev[x])
                up_left = int(prev[x - 1]) if x > 0 else 0
                p = left + up - up_left
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - up_left)
                pred = left if (pa <= pb and pa <= pc) else (up if pb <= pc else up_left)
                raw_rows.append((int(row[x]) - pred) & 0xFF)
        else:
            raise ValueError(f"Unsupported test filter {filter_type}")
        prev = row

    if corrupt_scanline and raw_rows:
        raw_rows.pop()

    idat = zlib.compress(bytes(raw_rows))
    return (
        b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    )


def test_sam2_protocol_and_vram_guard_without_loading_weights() -> None:
    tight_gov = VramBudgetGovernor(VramBudgetConfig(hard_ceiling_mb=500, mask_tier_mb=1600))
    adapter = Sam2VideoTrackerAdapter(governor=tight_gov, estimated_vram_mb=1600)

    assert isinstance(adapter, BaseVideoMaskTracker)
    assert not adapter.is_loaded

    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(AppError) as exc_vram:
        adapter.track_mask(
            frame,
            BoxPromptSpec(xyxy=(1.0, 1.0, 20.0, 20.0), label="box"),
            frame_idx=0,
            ts_ms=0,
            track_id=1,
        )
    assert exc_vram.value.code_str == "CV_VRAM_001"
    assert not adapter.is_loaded

    with pytest.raises(AppError) as exc_txt:
        adapter.track_mask(
            frame,
            TextPromptSpec(text="red suitcase"),
            frame_idx=0,
            ts_ms=0,
            track_id=2,
        )
    assert exc_txt.value.code_str == "CV_MASK_001"

    with pytest.raises(ValueError):
        Sam2VideoTrackerAdapter(
            max_pinned_seed_frames=4,
            max_recent_frames=4,
            max_total_entries=4,
        )


def test_evict_session_frames_purges_processed_and_memory_dicts() -> None:
    class _FakeSession:
        def __init__(self) -> None:
            self.processed_frames = {0: "f0", 1: "f1", 2: "f2"}
            self.output_dict_per_obj = {
                0: {
                    "cond_frame_outputs": {0: "c0", 1: "c1"},
                    "non_cond_frame_outputs": {1: "nc1", 2: "nc2"},
                }
            }
            self.frames_tracked_per_obj = {0: {0: True, 1: True, 2: True}}
            self.point_inputs_per_obj = {0: {0: "p0", 1: "p1"}}
            self.mask_inputs_per_obj = {0: {1: "m1"}}

    sess = _FakeSession()
    _evict_session_frames(sess, (1,), pinned_seeds=frozenset({0}))

    assert 0 in sess.processed_frames
    assert 1 not in sess.processed_frames
    assert 0 in sess.output_dict_per_obj[0]["cond_frame_outputs"]
    assert 1 not in sess.output_dict_per_obj[0]["cond_frame_outputs"]
    assert 1 not in sess.output_dict_per_obj[0]["non_cond_frame_outputs"]
    assert 1 not in sess.frames_tracked_per_obj[0]
    assert 1 not in sess.point_inputs_per_obj[0]
    assert 1 not in sess.mask_inputs_per_obj[0]


def test_mixed_point_before_box_preserves_track_mask_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_ml_modules(monkeypatch)
    pt_logits = np.full((32, 32), -4.0, dtype=np.float32)
    pt_logits[2:8, 2:8] = 5.0
    box_logits = np.full((32, 32), -4.0, dtype=np.float32)
    box_logits[18:28, 18:28] = 5.0

    proc = _FakeSam2Processor()
    model = _FakeSam2Model(logits_by_obj={1: pt_logits, 2: box_logits})
    adapter = Sam2VideoTrackerAdapter(device="cpu")
    _attach_fakes(adapter, proc, model)

    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    prompts = {
        1: PointPromptSpec(xy=(5.0, 5.0), is_positive=False),
        2: BoxPromptSpec(xyxy=(18.0, 18.0, 28.0, 28.0), label="crate"),
    }
    rec0 = adapter.start_session("s-mix", frame, prompts, frame_idx=0, ts_ms=0)

    # Box registered object 2 first and point registered object 1 second; both stayed active.
    assert proc.calls[0]["obj_ids"] == [2]
    assert proc.calls[1]["obj_ids"] == [1]
    assert proc.calls[1]["input_labels"] == [[[0]]]
    assert model.seen_obj_with_new_inputs == [2, 1]

    assert rec0[1].bbox_xyxy == (2.0, 2.0, 8.0, 8.0)
    assert rec0[1].class_label == "object"
    assert rec0[2].bbox_xyxy == (18.0, 18.0, 28.0, 28.0)
    assert rec0[2].class_label == "crate"

    rec1 = adapter.propagate_frame("s-mix", frame, frame_idx=1, ts_ms=40)
    assert rec1[1].bbox_xyxy == (2.0, 2.0, 8.0, 8.0)
    assert rec1[2].bbox_xyxy == (18.0, 18.0, 28.0, 28.0)


def test_streaming_lifecycle_eviction_and_argmax_empty_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_ml_modules(monkeypatch)
    # Overlap at (4:8, 4:8): obj 1 wins (5.0 > 3.0); obj 2 owns (8:12, 8:12); obj 3 is empty.
    l1 = np.full((24, 24), -2.0, dtype=np.float32)
    l1[4:8, 4:8] = 5.0
    l2 = np.full((24, 24), -2.0, dtype=np.float32)
    l2[4:12, 4:12] = 3.0
    l3 = np.full((24, 24), -5.0, dtype=np.float32)

    proc = _FakeSam2Processor()
    model = _FakeSam2Model(logits_by_obj={1: l1, 2: l2, 3: l3})
    adapter = Sam2VideoTrackerAdapter(
        device="cpu",
        max_pinned_seed_frames=1,
        max_recent_frames=3,
        max_total_entries=4,
    )
    _attach_fakes(adapter, proc, model)

    frame = np.zeros((24, 24, 3), dtype=np.uint8)
    prompts = {
        1: BoxPromptSpec(xyxy=(4.0, 4.0, 8.0, 8.0), label="a"),
        2: BoxPromptSpec(xyxy=(4.0, 4.0, 12.0, 12.0), label="b"),
        3: BoxPromptSpec(xyxy=(14.0, 14.0, 20.0, 20.0), label="occluded"),
    }
    r0 = adapter.start_session("s-life", frame, prompts, frame_idx=0, ts_ms=0)
    m1 = decode_mask_rle(r0[1].mask_rle)
    m2 = decode_mask_rle(r0[2].mask_rle)
    assert int(np.sum(m1 & m2)) == 0
    assert r0[1].bbox_xyxy == (4.0, 4.0, 8.0, 8.0)
    assert r0[2].bbox_xyxy == (4.0, 4.0, 12.0, 12.0)
    assert r0[3].bbox_xyxy is None

    for fidx in range(1, 10):
        adapter.propagate_frame("s-life", frame, frame_idx=fidx, ts_ms=fidx * 33)

    assert adapter.session_memory_len("s-life") <= 4
    assert proc.last_session is not None
    assert 0 in proc.last_session.processed_frames
    assert 1 not in proc.last_session.processed_frames
    assert 9 in proc.last_session.processed_frames

    adapter.end_session("s-life")
    assert "s-life" not in adapter.active_session_ids
    assert adapter.session_memory_len("s-life") == 0


def test_text_prompt_resolution_before_mask_lease_and_validation_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_ml_modules(monkeypatch)
    logits = np.full((32, 32), -1.0, dtype=np.float32)
    logits[4:20, 4:20] = 4.0
    proc = _FakeSam2Processor()
    model = _FakeSam2Model(logits_by_obj={5: logits})

    lease_events: list[str] = []

    class _TrackingGrounder(SyntheticGrounder):
        def ground(
            self,
            frame_bgr: np.ndarray,
            prompts: Any,
            *,
            score_threshold: float = 0.25,
        ) -> list[Any]:
            lease_events.append(
                f"ground:mask_leases={gov.active_leases_for('mask')},res={gov.resident_mb_for('mask')}"
            )
            return super().ground(frame_bgr, prompts, score_threshold=score_threshold)

    gov = VramBudgetGovernor(VramBudgetConfig())
    adapter = Sam2VideoTrackerAdapter(
        device="cpu",
        grounder=_TrackingGrounder(),
        governor=gov,
    )
    _attach_fakes(adapter, proc, model)

    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    frame[4:20, 4:20] = (10, 10, 230)  # Red blob in BGR.

    rec = adapter.track_mask(
        frame, TextPromptSpec(text="red bag"), frame_idx=0, ts_ms=0, track_id=5
    )
    assert lease_events == ["ground:mask_leases=0,res=0"]
    assert rec.class_label == "red bag"
    assert proc.calls[0]["input_boxes"] == [[[4.0, 4.0, 20.0, 20.0]]]

    # Zero-detection TextPromptSpec -> CV_MASK_001.
    with pytest.raises(AppError) as exc_none:
        adapter.track_mask(frame, TextPromptSpec(text="blue bag"), frame_idx=0, ts_ms=0, track_id=6)
    assert exc_none.value.code_str == "CV_MASK_001"

    # Error matrix on start_session / propagate_frame.
    for bad_fn, code in (
        (
            lambda: adapter.start_session("  ", frame, {1: BoxPromptSpec(xyxy=(0, 0, 5, 5))}),
            "CV_MASK_001",
        ),
        (lambda: adapter.start_session("s2", frame, {}), "CV_MASK_001"),
        (
            lambda: adapter.start_session(
                "s2", np.zeros((32, 32, 4), dtype=np.uint8), {1: BoxPromptSpec(xyxy=(0, 0, 5, 5))}
            ),
            "CV_MASK_001",
        ),
        (
            lambda: adapter.start_session(
                "s2", np.zeros((32, 32, 3), dtype=np.float32), {1: BoxPromptSpec(xyxy=(0, 0, 5, 5))}
            ),
            "CV_MASK_001",
        ),
        (lambda: adapter.propagate_frame("missing", frame, frame_idx=1, ts_ms=1), "CV_MASK_001"),
        (lambda: adapter.propagate_frame("track:5", frame, frame_idx=0, ts_ms=1), "CV_MASK_001"),
        (
            lambda: adapter.propagate_frame(
                "track:5", np.zeros((16, 16, 3), dtype=np.uint8), frame_idx=1, ts_ms=1
            ),
            "CV_MASK_002",
        ),
    ):
        with pytest.raises(AppError) as err:
            bad_fn()
        assert err.value.code_str == code


def test_governor_shed_unload_reseeds_and_cuda_oom_triggers_shedding(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _install_fake_ml_modules(monkeypatch)
    logits = np.full((32, 32), -1.0, dtype=np.float32)
    logits[6:14, 6:14] = 3.0
    proc = _FakeSam2Processor()
    model = _FakeSam2Model(logits_by_obj={1: logits})

    gov = VramBudgetGovernor(
        VramBudgetConfig(hard_ceiling_mb=2000, mask_tier_mb=1200, vlm_tier_mb=1400)
    )
    adapter = Sam2VideoTrackerAdapter(device="cpu", governor=gov, estimated_vram_mb=1200)
    _attach_fakes(adapter, proc, model)

    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    prompt = BoxPromptSpec(xyxy=(6.0, 6.0, 14.0, 14.0), label="target")
    adapter.track_mask(frame, prompt, frame_idx=0, ts_ms=0, track_id=1)
    assert adapter.active_session_ids == ("track:1",)

    with caplog.at_level(logging.WARNING), gov.acquire_tier("vlm", 1400):
        assert "unload cleared 1 active session" in caplog.text
        assert not adapter.is_loaded
        assert adapter.active_session_ids == ()

    with pytest.raises(AppError) as exc_shed:
        adapter.propagate_frame("track:1", frame, frame_idx=1, ts_ms=33)
    assert exc_shed.value.code_str == "CV_MASK_001"

    # Calling track_mask after shed re-seeds track:1 cleanly once weights are loaded/attached.
    _attach_fakes(adapter, proc, model)
    reseeded = adapter.track_mask(frame, prompt, frame_idx=1, ts_ms=33, track_id=1)
    assert reseeded.frame_idx == 1
    assert adapter.active_session_ids == ("track:1",)

    # Simulated CUDA OOM sets governor SHEDDING and raises CV_VRAM_002.
    oom_model = _FakeSam2Model(raise_exc=RuntimeError("CUDA out of memory while tracking"))
    _attach_fakes(adapter, proc, oom_model)
    with pytest.raises(AppError) as exc_oom:
        adapter.start_session("s-oom", frame, {1: prompt}, frame_idx=0, ts_ms=0)
    assert exc_oom.value.code_str == "CV_VRAM_002"
    assert gov.state == "SHEDDING"


def test_track_mask_record_sqlite_idempotency_and_roundtrip(tmp_path: Path) -> None:
    mask_u8 = np.zeros((16, 16), dtype=np.uint8)
    mask_u8[2:7, 3:9] = 1
    empty_rec = TrackMaskRecord(
        track_id=7,
        frame_idx=12,
        ts_ms=400,
        class_label="suitcase",
        bbox_xyxy=None,
        mask_rle=encode_mask_rle(np.zeros((16, 16), dtype=np.uint8)),
        j_score=None,
        f_score=None,
    )
    assert empty_rec.bbox_xyxy is None

    fg_rec = TrackMaskRecord(
        track_id=7,
        frame_idx=12,
        ts_ms=400,
        class_label="suitcase",
        bbox_xyxy=(3.0, 2.0, 9.0, 7.0),
        mask_rle=encode_mask_rle(mask_u8),
        j_score=0.81,
        f_score=0.88,
    )

    idx = SemanticVideoIndex(tmp_path / "masks.db", embedding_dim=768, gallery_backend="python")
    try:
        assert (
            idx.record_mask_event(event_id="ev-mask-01", cam_id="cam0", record=empty_rec)
            == "ev-mask-01"
        )
        assert idx.mask_event_count() == 1
        # INSERT OR REPLACE updates row without duplicating event_id.
        idx.record_mask_event(event_id="ev-mask-01", cam_id="cam0", record=fg_rec)
        assert idx.mask_event_count() == 1

        row = idx._db.fetchone(
            "SELECT rle_json, j_score, f_score FROM mask_events WHERE event_id = ?",
            ("ev-mask-01",),
        )
        assert row is not None
        decoded = decode_mask_rle(
            TrackMaskRecord.model_validate(
                {**fg_rec.model_dump(), "mask_rle": json.loads(row[0])}
            ).mask_rle
        )
        assert np.array_equal(decoded, mask_u8)
        assert float(row[1]) == pytest.approx(0.81)
        assert float(row[2]) == pytest.approx(0.88)

        with pytest.raises(ValueError):
            idx.record_mask_event(event_id="   ", cam_id="cam0", record=empty_rec)
        with pytest.raises(TypeError):
            idx.record_mask_event(event_id=123, cam_id="cam0", record=empty_rec)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            idx.record_mask_event(event_id="ev2", cam_id=None, record=empty_rec)  # type: ignore[arg-type]
    finally:
        idx.close()


def test_read_png_index_mask_filters_and_validation(tmp_path: Path) -> None:
    grid = np.array(
        [
            [0, 1, 2, 0],
            [1, 1, 3, 2],
            [0, 2, 2, 1],
        ],
        dtype=np.uint8,
    )
    for ftype in (0, 1, 2, 3, 4):
        p = tmp_path / f"f{ftype}.png"
        p.write_bytes(_build_png(grid, filter_type=ftype))
        decoded = _read_png_index_mask(p)
        assert np.array_equal(decoded, grid)

    bad_interlace = tmp_path / "interlaced.png"
    bad_interlace.write_bytes(_build_png(grid, interlace=1))
    with pytest.raises(ValueError, match="interlace=1"):
        _read_png_index_mask(bad_interlace)

    bad_trunc = tmp_path / "trunc.png"
    bad_trunc.write_bytes(_build_png(grid, corrupt_scanline=True))
    with pytest.raises(ValueError, match="scanline length"):
        _read_png_index_mask(bad_trunc)

    bad_dim = tmp_path / "zero_w.png"
    bad_dim.write_bytes(_build_png(np.zeros((2, 0), dtype=np.uint8)))
    with pytest.raises(ValueError, match="IHDR"):
        _read_png_index_mask(bad_dim)
