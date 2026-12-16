"""Regression tests for failure modes of the long-running stream service."""

from __future__ import annotations

import os
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from typing import Any, Self, cast

import numpy as np
import pytest
from cv_edge_sdk.ingest.motion_gate import MotionGateConfig
from cv_edge_sdk.ingest.protocol import VideoFrame
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from fastapi.testclient import TestClient

import ov_analytics
from ov_analytics.adapters import SyntheticEmbeddingEncoder
from ov_analytics.api import RtspStreamManager, ServiceState, create_app
from ov_analytics.errors import ov_error
from ov_analytics.index.semantic_store import ObservationBatchItem, SemanticVideoIndex
from ov_analytics.pipeline import HotPathPipeline
from ov_analytics.runtime import TierName, VramBudgetGovernor
from ov_analytics.schemas import OpenVocabDetection, PipelineConfig, VramBudgetConfig


def _frame(idx: int, cam_id: str = "cam-rob") -> VideoFrame:
    return VideoFrame(
        frame_idx=idx,
        ts_ms=idx * 40,
        frame_bgr=np.full((64, 64, 3), 90, dtype=np.uint8),
        cam_id=cam_id,
    )


def _wait_until(pred: Callable[[], bool], *, timeout_sec: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_sec
    while not pred():
        if time.monotonic() >= deadline:
            raise AssertionError("Condition did not become true within timeout")
        time.sleep(0.01)


class _ParkedSource:
    """Yields `num_frames` frames, then blocks in read() so the worker stays running."""

    cam_id = "cam-rob"
    width = 64
    height = 64
    fps = 25.0
    active_kind = "synthetic"

    def __init__(self, num_frames: int) -> None:
        self._num_frames = num_frames
        self.reads = 0
        self.open_calls = 0
        self.parked = threading.Event()
        self.release = threading.Event()

    def open(self) -> None:
        self.open_calls += 1

    def read(self) -> VideoFrame | None:
        if self.reads < self._num_frames:
            self.reads += 1
            return _frame(self.reads - 1)
        self.parked.set()
        self.release.wait()
        return None

    def __iter__(self) -> Iterator[VideoFrame]:
        return iter(())

    def close(self) -> None:
        pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class _SwitchableGrounder:
    def __init__(self, error: Callable[[], Exception] | None) -> None:
        self.error = error
        self.calls = 0

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        self.calls += 1
        error = self.error
        if error is not None:
            raise error()
        return []


def _pipeline(
    index: SemanticVideoIndex,
    grounder: Any,
    *,
    keyframe_interval: int = 2,
    async_grounding: bool = False,
    hub: LiveFrameHub | None = None,
) -> HotPathPipeline:
    cfg = PipelineConfig(
        cam_id="cam-rob",
        keyframe_interval=keyframe_interval,
        async_grounding=async_grounding,
        enable_cmc=False,
        motion_gate=MotionGateConfig(enabled=False),
    )
    return HotPathPipeline(
        cfg,
        grounder=grounder,
        encoder=SyntheticEmbeddingEncoder(dim=768),
        index=index,
        live_hub=hub,
        tracker_backend="python",
        publish_jpeg=False,
    )


@contextmanager
def _index(tmp_path: Path) -> Iterator[SemanticVideoIndex]:
    index = SemanticVideoIndex(tmp_path / "rob.sqlite3", gallery_backend="python")
    try:
        yield index
    finally:
        index.close()


@contextmanager
def _running(source: _ParkedSource, manager: RtspStreamManager) -> Iterator[None]:
    manager.start()
    try:
        yield
    finally:
        source.release.set()
        manager.stop()


# --- A detector that fails on every keyframe must not look healthy ---


@pytest.mark.parametrize("pooled", [False, True], ids=["single", "pool"])
def test_readyz_reports_grounder_that_fails_on_every_keyframe(tmp_path: Path, pooled: bool) -> None:
    from ov_analytics.pipeline.multi_stream import MultiStreamEdgePool

    grounder = _SwitchableGrounder(lambda: ov_error("CV_GROUND_002", "detector is dead"))
    source = _ParkedSource(num_frames=60)
    with _index(tmp_path) as index:
        hub = LiveFrameHub()
        manager = RtspStreamManager(
            source, _pipeline(index, grounder, hub=hub), retry_backoff_sec=0.01
        )
        pool = None
        if pooled:
            pool = MultiStreamEdgePool(index=index)
            pool.add_stream("cam-rob", manager)
        state = ServiceState(
            cam_id="cam-rob",
            index=index,
            text_encoder=SyntheticEmbeddingEncoder(dim=768),
            live_hub=hub,
            stream_manager=None if pooled else manager,
            stream_pool=pool,
            manage_lifecycle=False,
        )
        with _running(source, manager), TestClient(create_app(state)) as client:
            assert source.parked.wait(timeout=20.0)
            st = manager.status()
            # Non-keyframes succeed in between, which is what used to hide the failure.
            assert st["running"] is True
            assert grounder.calls >= 25
            assert st["frames_processed"] >= 25
            assert st["consecutive_errors"] == 0

            resp = client.get("/readyz")
            assert resp.status_code == 503, resp.json()
            suffix = ":cam-rob" if pooled else ""
            assert f"grounder_failing{suffix}" in resp.json()["reasons"]
            assert st["grounder_consecutive_failures"] == grounder.calls


def test_sync_grounder_failures_reset_only_on_successful_grounding(tmp_path: Path) -> None:
    grounder = _SwitchableGrounder(lambda: RuntimeError("cuda launch failure"))
    with _index(tmp_path) as index:
        pipe = _pipeline(index, grounder, keyframe_interval=3)
        assert pipe.grounder_consecutive_failures == 0
        with pytest.raises(RuntimeError):
            pipe.process_frame(_frame(0), ["box"])
        assert pipe.grounder_consecutive_failures == 1
        for idx in (1, 2):
            assert not pipe.process_frame(_frame(idx), ["box"]).ran_grounder
        assert pipe.grounder_consecutive_failures == 1
        with pytest.raises(RuntimeError):
            pipe.process_frame(_frame(3), ["box"])
        assert pipe.grounder_consecutive_failures == 2
        pipe.reset_tracking()
        assert pipe.grounder_consecutive_failures == 2

        grounder.error = None
        assert pipe.process_frame(_frame(4), ["box"]).ran_grounder
        assert pipe.grounder_consecutive_failures == 0


def test_async_grounder_failures_reset_only_on_successful_grounding(tmp_path: Path) -> None:
    grounder = _SwitchableGrounder(lambda: RuntimeError("worker detector failure"))
    with _index(tmp_path) as index:
        pipe = _pipeline(index, grounder, keyframe_interval=1, async_grounding=True)
        idx = 0

        def _step() -> None:
            nonlocal idx
            with suppress(RuntimeError):
                pipe.process_frame(_frame(idx), ["box"])
            idx += 1

        def _failed_in_worker() -> bool:
            _step()
            return pipe.grounder_consecutive_failures >= 4

        def _recovered() -> bool:
            _step()
            return pipe.grounder_consecutive_failures == 0

        try:
            _step()  # the first grounding is synchronous
            assert pipe.grounder_consecutive_failures == 1
            _wait_until(_failed_in_worker)
            grounder.error = None
            _wait_until(_recovered)
        finally:
            pipe.close()


def test_readyz_tolerates_grounder_failures_below_threshold(tmp_path: Path) -> None:
    grounder = _SwitchableGrounder(None)
    source = _ParkedSource(num_frames=1)
    with _index(tmp_path) as index:
        hub = LiveFrameHub()
        pipe = _pipeline(index, grounder, hub=hub)
        manager = RtspStreamManager(source, pipe)
        state = ServiceState(
            cam_id="cam-rob",
            index=index,
            text_encoder=SyntheticEmbeddingEncoder(dim=768),
            live_hub=hub,
            stream_manager=manager,
            manage_lifecycle=False,
            grounder_failure_threshold=2,
        )
        with _running(source, manager), TestClient(create_app(state)) as client:
            assert source.parked.wait(timeout=10.0)
            pipe._record_grounding_outcome(False)
            assert client.get("/readyz").status_code == 200
            pipe._record_grounding_outcome(False)
            resp = client.get("/readyz")
            assert resp.status_code == 503
            assert resp.json()["reasons"] == ["grounder_failing"]
            pipe._record_grounding_outcome(True)
            assert client.get("/readyz").status_code == 200


# --- One bad frame must not take a camera down ---


def _fail_on_calls(pipe: HotPathPipeline, error: Callable[[], Exception], calls: set[int]) -> None:
    """Make the given 1-based `process_frame` calls raise; other calls run for real."""
    real = pipe.process_frame
    seen = 0

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        nonlocal seen
        seen += 1
        if seen in calls:
            raise error()
        return real(*args, **kwargs)

    pipe.process_frame = _wrapped  # type: ignore[method-assign]


@pytest.mark.parametrize(
    "error",
    [
        lambda: RuntimeError("cv2.error: corrupt macroblock"),
        lambda: ov_error("CV_MODEL_002", "runner returned a short batch"),
        lambda: ov_error("CV_REID_001", "crop encode failed"),
        lambda: ov_error(
            "CV_QUERY_002", "Embedding contains NaN or Inf values", details={"expected_dim": 768}
        ),
    ],
    ids=["runtime-error", "model-inference", "reid", "nan-embedding"],
)
def test_single_frame_error_drops_the_frame_and_keeps_the_camera(
    tmp_path: Path, error: Callable[[], Exception]
) -> None:
    source = _ParkedSource(num_frames=12)
    with _index(tmp_path) as index:
        pipe = _pipeline(index, _SwitchableGrounder(None))
        _fail_on_calls(pipe, error, {3})
        manager = RtspStreamManager(source, pipe, auto_reconnect=True, retry_backoff_sec=0.01)
        with _running(source, manager):
            _wait_until(lambda: source.parked.is_set() or not manager.is_running)
            st = manager.status()
            assert st["running"] is True, st["last_error"]
            assert st["frames_processed"] == 11
            assert st["consecutive_errors"] == 0
            assert st["last_error"] is not None
            assert source.open_calls == 1


@pytest.mark.parametrize(
    "error",
    [
        lambda: ov_error("CV_GROUND_001", "Failed to load OWLv2: no such checkpoint"),
        lambda: ov_error("CV_GROUND_003", "At least one non-empty prompt is required"),
        lambda: ov_error("CV_MODEL_001", "Missing engine file"),
        lambda: ov_error(
            "CV_QUERY_002",
            "Embedding shape (512,) does not match index dim=(768,)",
            details={"expected_dim": 768, "actual_shape": [512]},
        ),
        lambda: ov_error("CV_QUERY_002", "Index is bound to encoder 'a'; refusing to mix in 'b'"),
    ],
    ids=["model-load", "bad-prompts", "missing-model", "dim-mismatch", "encoder-mismatch"],
)
def test_config_errors_stay_fatal_even_with_auto_reconnect(
    tmp_path: Path, error: Callable[[], Exception]
) -> None:
    source = _ParkedSource(num_frames=12)
    with _index(tmp_path) as index:
        pipe = _pipeline(index, _SwitchableGrounder(None))
        _fail_on_calls(pipe, error, {3})
        manager = RtspStreamManager(source, pipe, auto_reconnect=True, retry_backoff_sec=0.01)
        with _running(source, manager):
            _wait_until(lambda: not manager.is_running)
            st = manager.status()
            assert st["frames_processed"] == 2
            assert st["reconnect_count"] == 0
            assert source.reads == 3


@pytest.mark.parametrize(
    "error",
    [lambda: RuntimeError("decoder wedged"), lambda: ov_error("CV_GROUND_002", "busy")],
    ids=["unclassified", "retryable"],
)
def test_frame_failure_budget_is_bounded_without_auto_reconnect(
    tmp_path: Path, error: Callable[[], Exception]
) -> None:
    source = _ParkedSource(num_frames=50)
    with _index(tmp_path) as index:
        pipe = _pipeline(index, _SwitchableGrounder(None))
        _fail_on_calls(pipe, error, set(range(1, 1000)))
        manager = RtspStreamManager(
            source, pipe, max_consecutive_retryable_errors=3, retry_backoff_sec=0.01
        )
        with _running(source, manager):
            _wait_until(lambda: not manager.is_running)
            assert source.reads == 4
            assert manager.status()["frames_processed"] == 0


@pytest.mark.parametrize("async_capture", [False, True], ids=["sync", "async-capture"])
def test_exhausted_frame_failure_budget_reconnects_and_recovers(
    tmp_path: Path, async_capture: bool
) -> None:
    class _LiveSource(_ParkedSource):
        def read(self) -> VideoFrame | None:
            time.sleep(0.005)
            self.reads += 1
            return _frame(self.reads - 1)

    source = _LiveSource(num_frames=0)
    with _index(tmp_path) as index:
        pipe = _pipeline(index, _SwitchableGrounder(None))
        # Budget is 3, so the 4th consecutive failure ends the first session.
        _fail_on_calls(pipe, lambda: RuntimeError("stale decoder state"), {1, 2, 3, 4})
        manager = RtspStreamManager(
            source,
            pipe,
            async_capture=async_capture,
            auto_reconnect=True,
            max_consecutive_retryable_errors=3,
            retry_backoff_sec=0.01,
            reconnect_initial_backoff_sec=0.01,
            reconnect_max_backoff_sec=0.05,
        )
        with _running(source, manager):
            _wait_until(lambda: int(manager.status()["frames_processed"]) >= 3)
            st = manager.status()
            assert st["running"] is True
            assert st["reconnect_count"] == 1
            assert source.open_calls == 2


# --- Shutdown must not wait for an MJPEG viewer to go away ---

_MJPEG_SERVER_SCRIPT = """
import sys
import uvicorn
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from ov_analytics.adapters import SyntheticEmbeddingEncoder
from ov_analytics.api import ServiceState, create_app
from ov_analytics.index.semantic_store import SemanticVideoIndex

index = SemanticVideoIndex(sys.argv[2], gallery_backend="python")
real_close = index.close

def close():
    real_close()
    print("index-closed", flush=True)

index.close = close
state = ServiceState(
    cam_id="cam-sig",
    index=index,
    text_encoder=SyntheticEmbeddingEncoder(dim=768),
    live_hub=LiveFrameHub(),
)
uvicorn.run(create_app(state), host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
"""


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT], ids=["sigterm", "sigint"])
def test_server_exits_on_signal_while_mjpeg_client_is_connected(
    tmp_path: Path, signum: signal.Signals
) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])

    src_dir = Path(ov_analytics.__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(src_dir), "CUDA_VISIBLE_DEVICES": ""}
    log_path = tmp_path / "server.log"
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-c", _MJPEG_SERVER_SCRIPT, str(port), str(tmp_path / "sig.db")],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    client: socket.socket | None = None
    try:
        deadline = time.monotonic() + 60.0  # imports only; generous for a loaded machine
        while client is None:
            assert proc.poll() is None, log_path.read_text()
            assert time.monotonic() < deadline, "server did not start listening"
            try:
                client = socket.create_connection(("127.0.0.1", port), timeout=5.0)
            except ConnectionRefusedError:
                time.sleep(0.05)
        client.sendall(b"GET /api/v1/live/mjpeg HTTP/1.1\r\nHost: localhost\r\n\r\n")
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = client.recv(4096)
            assert chunk, f"connection closed before response headers: {head!r}"
            head += chunk
        assert head.startswith(b"HTTP/1.1 200")

        proc.send_signal(signum)
        # The client stays connected: the server has to end the stream on its own.
        try:
            proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            pytest.fail(f"server still alive 15s after {signum.name} with an MJPEG client open")
        assert "index-closed" in log_path.read_text(), "lifespan shutdown did not run"
    finally:
        if client is not None:
            client.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10.0)


# --- A stream that is "running" but produces nothing must not be ready ---


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@contextmanager
def _readiness_client(
    tmp_path: Path, source: _ParkedSource, clock: _Clock, *, pooled: bool
) -> Iterator[TestClient]:
    from ov_analytics.pipeline.multi_stream import MultiStreamEdgePool

    with _index(tmp_path) as index:
        hub = LiveFrameHub()
        manager = RtspStreamManager(
            source, _pipeline(index, _SwitchableGrounder(None), hub=hub), clock=clock
        )
        pool = None
        if pooled:
            pool = MultiStreamEdgePool(index=index)
            pool.add_stream("cam-rob", manager)
        state = ServiceState(
            cam_id="service",
            index=index,
            text_encoder=SyntheticEmbeddingEncoder(dim=768),
            live_hub=hub,
            stream_manager=None if pooled else manager,
            stream_pool=pool,
            manage_lifecycle=False,
            stream_stall_after_sec=5.0,
            stream_startup_grace_sec=45.0,
        )
        with _running(source, manager), TestClient(create_app(state)) as client:
            assert source.parked.wait(timeout=10.0)
            yield client


@pytest.mark.parametrize("pooled", [False, True], ids=["single", "pool"])
def test_readyz_reports_stream_that_stopped_producing_frames(tmp_path: Path, pooled: bool) -> None:
    clock = _Clock()
    with _readiness_client(tmp_path, _ParkedSource(num_frames=3), clock, pooled=pooled) as client:
        clock.now += 4.9
        assert client.get("/readyz").status_code == 200
        clock.now += 0.2
        resp = client.get("/readyz")
        assert resp.status_code == 503, resp.json()
        assert resp.json()["reasons"] == ["stream_stalled:cam-rob"]


@pytest.mark.parametrize("pooled", [False, True], ids=["single", "pool"])
def test_readyz_gives_a_stream_startup_grace_before_its_first_frame(
    tmp_path: Path, pooled: bool
) -> None:
    clock = _Clock()
    with _readiness_client(tmp_path, _ParkedSource(num_frames=0), clock, pooled=pooled) as client:
        clock.now += 44.0
        assert client.get("/readyz").status_code == 200
        clock.now += 2.0
        resp = client.get("/readyz")
        assert resp.status_code == 503, resp.json()
        assert resp.json()["reasons"] == ["stream_stalled:cam-rob"]


@pytest.mark.parametrize(
    "field", ["stream_stall_after_sec", "stream_startup_grace_sec"], ids=["stall", "grace"]
)
@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf"), True])
def test_service_state_rejects_invalid_freshness_limits(
    tmp_path: Path, field: str, value: float
) -> None:
    with _index(tmp_path) as index, pytest.raises(ValueError, match=field):
        ServiceState(
            cam_id="cam-rob",
            index=index,
            text_encoder=SyntheticEmbeddingEncoder(dim=768),
            live_hub=LiveFrameHub(),
            **{field: value},  # type: ignore[arg-type]
        )


# --- Components that are resident together must be charged together ---


def _use(gov: VramBudgetGovernor, tier: TierName, mb: int | None) -> None:
    with gov.acquire_tier(tier, mb):
        pass


def test_governor_charges_every_resident_component_of_a_tier() -> None:
    gov = VramBudgetGovernor()
    _use(gov, "hot", 800)  # OWLv2
    _use(gov, "hot", 1200)  # SigLIP 2
    assert gov.resident_mb_for("hot") == 2000
    assert gov.total_managed_mb == 2000


def test_governor_charges_a_component_once_across_repeated_and_nested_leases() -> None:
    gov = VramBudgetGovernor()
    for _ in range(3):
        # HotPathPipeline takes a lease around the adapter, and the adapter takes its own.
        with gov.acquire_tier("hot", 800) as outer, gov.acquire_tier("hot", 800) as inner:
            assert outer.reserved_mb == inner.reserved_mb == 800
        _use(gov, "hot", 1200)
    assert gov.resident_mb_for("hot") == 2000


def test_governor_forgets_components_when_their_tier_is_evicted() -> None:
    gov = VramBudgetGovernor()
    _use(gov, "hot", 800)
    _use(gov, "hot", 1200)
    assert gov.evict_tier("hot")
    _use(gov, "hot", 1200)
    assert gov.resident_mb_for("hot") == 1200


def test_governor_lease_without_estimate_reserves_the_tier_budget() -> None:
    gov = VramBudgetGovernor(VramBudgetConfig(hot_tier_mb=2200))
    _use(gov, "hot", None)
    assert gov.resident_mb_for("hot") == 2200
    _use(gov, "hot", 800)
    _use(gov, "hot", 1200)
    assert gov.resident_mb_for("hot") == 2200
    _use(gov, "hot", 500)
    assert gov.resident_mb_for("hot") == 2500


def test_governor_rejects_a_second_component_that_does_not_fit() -> None:
    gov = VramBudgetGovernor(VramBudgetConfig(hard_ceiling_mb=1800))
    _use(gov, "hot", 800)
    with pytest.raises(AppError) as exc_info:
        _use(gov, "hot", 1200)
    assert exc_info.value.code_str == "CV_VRAM_001"
    assert gov.resident_mb_for("hot") == 800
    assert gov.active_leases_for("hot") == 0
    # The rejected component is not charged to later requests.
    _use(gov, "hot", 900)
    assert gov.resident_mb_for("hot") == 1700


def test_governor_counts_a_component_whose_admission_is_still_in_flight() -> None:
    in_handler = threading.Event()
    finish_handler = threading.Event()

    def _slow_shed() -> None:
        in_handler.set()
        assert finish_handler.wait(timeout=10.0)

    gov = VramBudgetGovernor(VramBudgetConfig(hard_ceiling_mb=3500))
    gov.register_shed_handler("vlm", _slow_shed)
    _use(gov, "vlm", 3000)

    # SigLIP's admission pauses inside the VLM shed handler. OWLv2 alone would fit next to the
    # still-resident VLM (3400), but OWLv2 plus the in-flight SigLIP would not (4600).
    siglip = threading.Thread(target=_use, args=(gov, "hot", 1200), daemon=True)
    siglip.start()
    try:
        assert in_handler.wait(timeout=10.0)
        with pytest.raises(AppError) as exc_info:
            _use(gov, "hot", 400)
        assert exc_info.value.code_str == "CV_VRAM_001"
    finally:
        finish_handler.set()
        siglip.join(timeout=10.0)
    assert not siglip.is_alive()
    _use(gov, "hot", 400)
    assert gov.resident_mb_for("hot") == 1600


def test_governor_sheds_the_idle_tier_when_mask_and_vlm_do_not_fit_together() -> None:
    gov = VramBudgetGovernor()
    shed: list[str] = []
    for tier in ("hot", "mask", "vlm"):
        gov.register_shed_handler(tier, lambda tier=tier: shed.append(tier))

    _use(gov, "hot", 800)
    _use(gov, "hot", 1200)
    _use(gov, "mask", 1800)
    assert shed == []
    _use(gov, "vlm", 3500)  # 7300 MiB with the mask tier cached
    assert shed == ["mask"]
    assert gov.total_managed_mb == 5500
    _use(gov, "mask", 1800)
    assert shed == ["mask", "vlm"]
    assert gov.resident_mb_for("hot") == 2000


@pytest.mark.parametrize("first", ["verify", "segment"])
def test_demo_estimates_admit_segment_and_verify_at_the_same_time(first: str) -> None:
    from ops import demo_server as demo

    gov = VramBudgetGovernor(PipelineConfig(cam_id="demo").vram_budget)
    assert gov.config.hard_ceiling_mb == 6656
    shed: list[str] = []
    for tier in ("hot", "mask", "vlm"):
        gov.register_shed_handler(tier, lambda tier=tier: shed.append(tier))
    _use(gov, "hot", demo.OWLV2_ESTIMATED_VRAM_MB)
    _use(gov, "hot", demo.SIGLIP2_ESTIMATED_VRAM_MB)

    verify = ("vlm", demo.SMOLVLM2_ESTIMATED_VRAM_MB)
    segment = ("mask", demo.SAM2_ESTIMATED_VRAM_MB)
    outer, inner = (verify, segment) if first == "verify" else (segment, verify)
    with gov.acquire_tier(*outer), gov.acquire_tier(*inner):
        assert gov.total_managed_mb <= gov.config.hard_ceiling_mb
    assert shed == []


# --- A failed COMMIT must not leave the index inside a dead transaction ---


class _FailingCommitConnection:
    """Proxy over sqlite3.Connection whose next COMMIT raises and leaves the transaction open."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self.fail_next_commit = False

    def execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        if sql == "COMMIT" and self.fail_next_commit:
            self.fail_next_commit = False
            raise sqlite3.OperationalError("database or disk is full")
        return self._conn.execute(sql, params)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


def _observation(frame_idx: int) -> ObservationBatchItem:
    emb = np.zeros(768, dtype=np.float32)
    emb[0] = 1.0
    return ObservationBatchItem(
        track_id=1,
        cam_id="cam-rob",
        class_label="box",
        frame_idx=frame_idx,
        ts_ms=frame_idx * 40,
        bbox_xyxy=(1.0, 2.0, 30.0, 40.0),
        conf=0.9,
        embedding=emb,
    )


def test_index_accepts_writes_again_after_a_failed_commit(tmp_path: Path) -> None:
    with _index(tmp_path) as index:
        index.upsert_observations_batch([_observation(0)])
        proxy = _FailingCommitConnection(index._db.connection)
        index._db._conn = proxy  # type: ignore[assignment]

        proxy.fail_next_commit = True
        with pytest.raises(AppError, match="commit failed"):
            index.upsert_observations_batch([_observation(1)])
        assert proxy.in_transaction is False
        assert index.observation_count() == 1
        assert len(index) == 1

        index.upsert_observations_batch([_observation(2)])
        assert index.observation_count() == 2
        assert len(index) == 2
        # Durable for other connections, and without the rows of the failed batch.
        with closing(sqlite3.connect(tmp_path / "rob.sqlite3")) as other:
            rows = other.execute("SELECT frame_idx FROM observations ORDER BY frame_idx").fetchall()
        assert rows == [(0,), (2,)]


def test_index_connection_recovers_from_a_real_commit_failure(tmp_path: Path) -> None:
    with _index(tmp_path) as index:
        db = index._db
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
        db.execute(
            "CREATE TABLE child (p INTEGER REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED)"
        )
        with pytest.raises(AppError, match="FOREIGN KEY constraint failed"), db.transaction():
            db.execute("INSERT INTO child VALUES (42)")
        assert not db.connection.in_transaction
        with db.transaction():
            db.execute("INSERT INTO parent VALUES (1)")
        assert db.fetchall("SELECT id FROM parent") == [(1,)]
        assert db.fetchall("SELECT p FROM child") == []


_STALLED_MJPEG_SERVER_SCRIPT = """
import sys
import threading
import time
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from ov_analytics.adapters import SyntheticEmbeddingEncoder
from ov_analytics.api import ServiceState, create_app
from ov_analytics.api.server import run_server
from ov_analytics.index.semantic_store import SemanticVideoIndex

index = SemanticVideoIndex(sys.argv[2], gallery_backend="python")
real_close = index.close

def close():
    real_close()
    print("index-closed", flush=True)

index.close = close
hub = LiveFrameHub()

def publish():
    while True:
        hub.publish({}, jpeg_bytes=b"x" * 400_000)
        time.sleep(0.02)

threading.Thread(target=publish, daemon=True).start()
state = ServiceState(
    cam_id="cam-sig",
    index=index,
    text_encoder=SyntheticEmbeddingEncoder(dim=768),
    live_hub=hub,
)
run_server(create_app(state), host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
"""


def test_server_exits_on_sigterm_while_mjpeg_client_has_stopped_reading(tmp_path: Path) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])

    src_dir = Path(ov_analytics.__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(src_dir), "CUDA_VISIBLE_DEVICES": ""}
    log_path = tmp_path / "server.log"
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _STALLED_MJPEG_SERVER_SCRIPT,
                str(port),
                str(tmp_path / "stalled.db"),
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    client: socket.socket | None = None
    try:
        deadline = time.monotonic() + 60.0  # imports only; generous for a loaded machine
        while client is None:
            assert proc.poll() is None, log_path.read_text()
            assert time.monotonic() < deadline, "server did not start listening"
            candidate = socket.socket()
            # A small receive window, so a few unread frames are enough to block the server's send.
            candidate.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            candidate.settimeout(10.0)
            try:
                candidate.connect(("127.0.0.1", port))
                client = candidate
            except ConnectionRefusedError:
                candidate.close()
                time.sleep(0.05)
        client.sendall(b"GET /api/v1/live/mjpeg HTTP/1.1\r\nHost: localhost\r\n\r\n")
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = client.recv(1)
            assert chunk, f"connection closed before response headers: {head!r}"
            head += chunk
        assert head.startswith(b"HTTP/1.1 200")

        time.sleep(3.0)  # stay connected without reading until the server's send blocks
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=20.0)
        except subprocess.TimeoutExpired:
            pytest.fail("server still alive 20s after SIGTERM with a non-reading MJPEG client")
        assert "index-closed" in log_path.read_text(), "lifespan shutdown did not run"
    finally:
        if client is not None:
            client.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10.0)


# --- A stage behind the grounder that keeps failing must stay visible ---


class _OneBoxGrounder:
    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        return [
            OpenVocabDetection(xyxy=(10.0, 10.0, 54.0, 54.0), conf=0.9, label="box", prompt_index=0)
        ]


class _SwitchableEncoder(SyntheticEmbeddingEncoder):
    def __init__(self) -> None:
        super().__init__(dim=768)
        self.failing = True
        self.crop_calls = 0

    def encode_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        self.crop_calls += 1
        if self.failing:
            raise ov_error("CV_REID_001", "crop encoder is dead")
        return super().encode_crops(crops_bgr)


def _detecting_pipeline(
    index: SemanticVideoIndex,
    encoder: _SwitchableEncoder,
    *,
    async_embedding: bool,
    hub: LiveFrameHub | None = None,
) -> HotPathPipeline:
    cfg = PipelineConfig(
        cam_id="cam-rob",
        keyframe_interval=2,
        async_embedding=async_embedding,
        enable_cmc=False,
        motion_gate=MotionGateConfig(enabled=False),
    )
    return HotPathPipeline(
        cfg,
        grounder=_OneBoxGrounder(),
        encoder=encoder,
        index=index,
        live_hub=hub,
        tracker_backend="python",
        publish_jpeg=False,
    )


class _EndlessSource(_ParkedSource):
    def __init__(self) -> None:
        super().__init__(num_frames=0)

    def read(self) -> VideoFrame | None:
        time.sleep(0.01)
        self.reads += 1
        return _frame(self.reads - 1)


def test_readyz_stays_unready_while_async_indexing_keeps_failing(tmp_path: Path) -> None:
    encoder = _SwitchableEncoder()
    source = _EndlessSource()
    with _index(tmp_path) as index:
        hub = LiveFrameHub()
        pipe = _detecting_pipeline(index, encoder, async_embedding=True, hub=hub)
        manager = RtspStreamManager(source, pipe, retry_backoff_sec=0.01)
        state = ServiceState(
            cam_id="cam-rob",
            index=index,
            text_encoder=encoder,
            live_hub=hub,
            stream_manager=manager,
            manage_lifecycle=False,
        )
        with _running(source, manager), TestClient(create_app(state)) as client:
            _wait_until(lambda: encoder.crop_calls >= 6)
            assert index.observation_count() == 0
            samples = []
            for _ in range(40):
                samples.append(client.get("/readyz").json()["reasons"])
                time.sleep(0.02)
            assert manager.status()["running"] is True
            missed = [s for s in samples if "indexing_failing" not in s]
            assert not missed, f"{len(missed)}/40 samples did not report it, e.g. {missed[0]}"

            encoder.failing = False
            _wait_until(lambda: client.get("/readyz").status_code == 200)
            assert index.observation_count() > 0


def test_indexing_failures_are_not_cleared_by_a_job_that_encoded_nothing(tmp_path: Path) -> None:
    from ov_analytics.pipeline.async_embedder import AsyncEmbedIndexWorker

    encoder = _SwitchableEncoder()
    outcomes: list[bool] = []
    worker = AsyncEmbedIndexWorker(
        encoder, lambda _job, embeddings: len(embeddings), on_outcome=outcomes.append
    )
    crop = np.full((16, 16, 3), 90, dtype=np.uint8)

    def _run(crops: list[np.ndarray]) -> None:
        worker.submit(
            frame_idx=0,
            ts_ms=0,
            frame_wh=(64, 64),
            selected_tracks=[cast(Any, object()) for _ in crops],
            selected_crops=crops,
            unencoded_active=[],
            live_offset_ids=[],
        )
        assert worker.drain(timeout_sec=5.0)

    worker.start()
    try:
        _run([crop])
        assert outcomes == [False]
        _run([])
        assert outcomes == [False]
        encoder.failing = False
        _run([crop])
        assert outcomes == [False, True]
    finally:
        worker.stop()


# --- Reconnect backoff must grow while sessions keep failing ---


@pytest.mark.parametrize("async_capture", [False, True], ids=["sync", "async-capture"])
@pytest.mark.parametrize(
    ("good_frames_per_session", "expected_attempts"),
    [([1, 1, 1, 1], [1, 2, 3, 4]), ([3, 3, 3, 3], [1, 2, 3, 4]), ([1, 1, 4, 1], [1, 2, 1, 2])],
    ids=["one-good-frame", "good-frames-equal-to-budget", "healthy-session-resets"],
)
def test_reconnect_backoff_resets_only_after_a_healthy_session(
    tmp_path: Path,
    async_capture: bool,
    good_frames_per_session: list[int],
    expected_attempts: list[int],
) -> None:
    source = _EndlessSource()
    with _index(tmp_path) as index:
        pipe = _pipeline(index, _SwitchableGrounder(None))
        real = pipe.process_frame
        calls_in_session = 0
        seen_session = 0

        def _good_then_dead(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls_in_session, seen_session
            if source.open_calls != seen_session:
                seen_session = source.open_calls
                calls_in_session = 0
            calls_in_session += 1
            session = min(seen_session, len(good_frames_per_session)) - 1
            if calls_in_session > good_frames_per_session[session]:
                raise RuntimeError("stream turns bad")
            return real(*args, **kwargs)

        pipe.process_frame = _good_then_dead  # type: ignore[method-assign]
        manager = RtspStreamManager(
            source,
            pipe,
            async_capture=async_capture,
            auto_reconnect=True,
            max_reconnect_attempts=20,
            max_consecutive_retryable_errors=3,
            retry_backoff_sec=0.01,
            reconnect_initial_backoff_sec=0.01,
        )
        attempts: list[int] = []

        def _record_attempt(attempt: int) -> float:
            attempts.append(attempt)
            return 0.01

        manager._compute_reconnect_delay_sec = _record_attempt  # type: ignore[method-assign]
        with _running(source, manager):
            _wait_until(lambda: len(attempts) >= 4, timeout_sec=30.0)
        assert attempts[:4] == expected_attempts


@contextmanager
def _parked_readyz(
    index: SemanticVideoIndex,
    pipe: HotPathPipeline,
    num_frames: int,
) -> Iterator[tuple[RtspStreamManager, TestClient]]:
    source = _ParkedSource(num_frames=num_frames)
    manager = RtspStreamManager(source, pipe, retry_backoff_sec=0.01)
    state = ServiceState(
        cam_id="cam-rob",
        index=index,
        text_encoder=SyntheticEmbeddingEncoder(dim=768),
        live_hub=pipe.live_hub,
        stream_manager=manager,
        manage_lifecycle=False,
    )
    with _running(source, manager), TestClient(create_app(state)) as client:
        assert source.parked.wait(timeout=20.0)
        yield manager, client


def test_readyz_reports_a_stage_that_fails_on_every_keyframe(tmp_path: Path) -> None:
    encoder = _SwitchableEncoder()
    with _index(tmp_path) as index:
        pipe = _detecting_pipeline(index, encoder, async_embedding=False)
        with _parked_readyz(index, pipe, num_frames=20) as (manager, client):
            st = manager.status()
            assert st["running"] is True
            assert st["consecutive_errors"] == 0  # non-keyframes succeed in between
            assert encoder.crop_calls >= 3
            resp = client.get("/readyz")
            assert resp.status_code == 503, resp.json()
            assert set(resp.json()["reasons"]) == {"indexing_failing", "stream_frames_failing"}


def test_readyz_ignores_isolated_frame_drops_between_keyframes(tmp_path: Path) -> None:
    with _index(tmp_path) as index:
        pipe = _pipeline(index, _SwitchableGrounder(None), keyframe_interval=100)
        _fail_on_calls(pipe, lambda: RuntimeError("isolated decode blip"), {3, 6, 9})
        with _parked_readyz(index, pipe, num_frames=12) as (manager, client):
            st = manager.status()
            assert st["frames_processed"] == 9
            assert st["error_counts"] == {"RuntimeError": 3}
            resp = client.get("/readyz")
            assert resp.status_code == 200, resp.json()


@pytest.mark.parametrize("pooled", [False, True], ids=["single", "pool"])
def test_readyz_allows_a_slow_frame_in_flight_up_to_its_own_limit(
    tmp_path: Path, pooled: bool
) -> None:
    from ov_analytics.pipeline.multi_stream import MultiStreamEdgePool

    clock = _Clock()
    source = _ParkedSource(num_frames=2)
    loading, loaded = threading.Event(), threading.Event()
    with _index(tmp_path) as index:
        hub = LiveFrameHub()
        pipe = _pipeline(index, _SwitchableGrounder(None), hub=hub)
        real = pipe.process_frame
        calls = 0

        def _second_frame_loads_a_model(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 2:
                loading.set()
                assert loaded.wait(timeout=20.0)
            return real(*args, **kwargs)

        pipe.process_frame = _second_frame_loads_a_model  # type: ignore[method-assign]
        manager = RtspStreamManager(source, pipe, clock=clock)
        pool = None
        if pooled:
            pool = MultiStreamEdgePool(index=index)
            pool.add_stream("cam-rob", manager)
        state = ServiceState(
            cam_id="service",
            index=index,
            text_encoder=SyntheticEmbeddingEncoder(dim=768),
            live_hub=hub,
            stream_manager=None if pooled else manager,
            stream_pool=pool,
            manage_lifecycle=False,
            stream_stall_after_sec=5.0,
            stream_slow_frame_sec=45.0,
        )
        with _running(source, manager), TestClient(create_app(state)) as client:
            try:
                assert loading.wait(timeout=10.0)
                clock.now += 30.0
                resp = client.get("/readyz")
                assert resp.status_code == 200, resp.json()
                clock.now += 16.0
                resp = client.get("/readyz")
                assert resp.status_code == 503, resp.json()
                assert resp.json()["reasons"] == ["stream_stalled:cam-rob"]
            finally:
                loaded.set()
            assert source.parked.wait(timeout=10.0)
            assert client.get("/readyz").status_code == 200


class _EveryOtherKeyframeGrounder(_OneBoxGrounder):
    """Sees the box on even calls and nothing on odd ones, so every other keyframe is crop-less."""

    def __init__(self) -> None:
        self.calls = 0

    def ground(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str],
        *,
        score_threshold: float = 0.25,
    ) -> list[OpenVocabDetection]:
        self.calls += 1
        if self.calls % 2 == 0:
            return []
        return super().ground(frame_bgr, prompts, score_threshold=score_threshold)


def test_readyz_stays_unready_while_sync_writes_fail_between_empty_keyframes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder = _SwitchableEncoder()
    encoder.failing = False
    grounder = _EveryOtherKeyframeGrounder()
    source = _EndlessSource()
    with _index(tmp_path) as index:
        real_upsert = index.upsert_observations_batch
        writes = {"failing": True, "attempted": 0}

        def _upsert(items: Sequence[ObservationBatchItem]) -> list[str]:
            if items:
                writes["attempted"] += 1
                if writes["failing"]:
                    raise sqlite3.OperationalError("database or disk is full")
            return real_upsert(items)

        monkeypatch.setattr(index, "upsert_observations_batch", _upsert)
        hub = LiveFrameHub()
        pipe = HotPathPipeline(
            PipelineConfig(
                cam_id="cam-rob",
                keyframe_interval=1,
                enable_cmc=False,
                enable_reid_recovery=False,
                adaptive_keyframe_stride=False,
                motion_gate=MotionGateConfig(enabled=False),
            ),
            grounder=grounder,
            encoder=encoder,
            index=index,
            live_hub=hub,
            tracker_backend="python",
            publish_jpeg=False,
        )
        manager = RtspStreamManager(source, pipe, retry_backoff_sec=0.01)
        state = ServiceState(
            cam_id="cam-rob",
            index=index,
            text_encoder=encoder,
            live_hub=hub,
            stream_manager=manager,
            manage_lifecycle=False,
        )
        with _running(source, manager), TestClient(create_app(state)) as client:
            _wait_until(lambda: writes["attempted"] >= 6)
            assert grounder.calls > writes["attempted"], "crop-less keyframes must be interleaved"
            assert index.observation_count() == 0
            samples = []
            for _ in range(40):
                resp = client.get("/readyz")
                samples.append((resp.status_code, resp.json()["reasons"]))
                time.sleep(0.02)
            assert manager.status()["running"] is True
            missed = [s for s in samples if s[0] != 503 or "indexing_failing" not in s[1]]
            assert not missed, f"{len(missed)}/40 samples did not report it, e.g. {missed[0]}"

            writes["failing"] = False
            _wait_until(lambda: client.get("/readyz").status_code == 200)
            assert index.observation_count() > 0
