# Milestone M6 Design Spec — FastAPI Query/Stream API, LiveFrameHub & MediaMTX RTSP E2E Soak

- **Date:** `2026-12-14` (Revised post Adversarial Spec Audit)
- **Target Hardware:** `NVIDIA GeForce RTX 5060` (`8151 MiB` VRAM, `sm_120`), `i7-10700`, `23 GiB` RAM
- **Base SDK:** `cv-edge-sdk v0.1.0` (`LiveFrameHub`, `OpenCvVideoSource`, `OV_ERROR_REGISTRY`, `scrub_secrets`)
- **Upstream Milestones Required:** `M1–M5` merged on `main` (`adea04c`)

---

## 1. Scope & Deliverables

1. **Dependencies (`pyproject.toml`):**
   - Runtime dependencies: `fastapi>=0.115.0`, `uvicorn>=0.32.0`.
   - Dev/test dependency: `httpx>=0.27.0` (for `fastapi.testclient.TestClient`).
2. **Hardening Existing Modules (from Spec Audit):**
   - `src/ov_analytics/adapters/siglip2.py`: add `threading.RLock()` around `load()`, `unload()`, vision batching, and `encode_text()` so concurrent `POST /api/v1/query` requests are thread-safe.
   - `src/ov_analytics/pipeline/hot_path.py` & `async_vlm_worker.py`: expose read-only `@property def index(self) -> SemanticVideoIndex | None` so `ServiceState` verifies shared-instance invariants without private attribute access.
   - `src/ov_analytics/schemas.py`: normalize/reject whitespace-only `NaturalLanguageQuery.cam_id` (`None` allowed, `""` / `"   "` rejected).
3. **MediaMTX VMS Configuration (`ops/mediamtx.yml`):**
   - MediaMTX `v1.12.2` YAML syntax: `rtsp: yes`, `rtspTransports: [tcp, udp]`, `rtspAddress: :8554`, `hls: no`, `webrtc: no`, `api: no`, `metrics: no`, `paths: all_others: source: publisher`. Zero hardcoded credentials.
4. **Stream Worker & Lifecycle Manager (`src/ov_analytics/api/stream_worker.py`):**
   - `RtspStreamManager`: manages background ingestion from a `VideoSourceProtocol` into `HotPathPipeline` on a daemon thread.
   - Thread safety & C++ OpenCV ownership:
     - The worker thread owns both `source.open()` and `source.close()` inside `_run_loop()`'s `try/finally` so C++ `cv2.VideoCapture.read()` and `.release()` never run concurrently across threads.
     - `start()` checks `self._thread is not None and self._thread.is_alive()` to prevent duplicate threads; `stop(timeout_sec: float = 6.5)` (`> 5.0s` FFmpeg read timeout) sets `_stop_event` and joins cleanly.
     - `_lock` (`threading.RLock`) protects mutable `(prompts, score_threshold)`, statistics counters, and the bounded clip ring buffer `collections.deque[np.ndarray](maxlen=max_buffered_frames)` (default `max_buffered_frames=32`). `HotPathPipeline.process_frame()` runs **lock-free** on snapshotted `(prompts, score_threshold)`.
   - Backpressure & OOM resilience:
     - Retryable `AppError` (`CV_VRAM_001`, `CV_VRAM_002`, `CV_GROUND_002`) logs scrubbed context via `StructuredLogger`, records `last_error`, backs off interruptibly (`_stop_event.wait(...)`), and skips up to `max_consecutive_retryable_errors` (default `8`) before failing; non-retryable errors (`CV_QUERY_002`, `CV_GROUND_001`, `CV_GROUND_003`) stop immediately.
   - `status()` returns scrubbed Pydantic-compatible telemetry (`running`, `source_uri` via `scrub_ov_secrets`, `frames_processed`, `keyframe_ground_calls`, `motion_skips`, `embeddings_indexed`, `last_frame_idx`, `last_ts_ms`, `buffered_frames`, `consecutive_errors`, `last_error` via `scrub_ov_secrets`, `prompts`, `score_threshold`).
5. **FastAPI Application (`src/ov_analytics/api/app.py` & `src/ov_analytics/api/__init__.py`):**
   - `ServiceState` validates at startup: `text_encoder.dim == index.dim` (`CV_QUERY_002`), and if `stream_manager` / `vlm_worker` are attached, `stream_manager.pipeline.live_hub is state.live_hub`, `stream_manager.pipeline.index is state.index`, and `vlm_worker.index is state.index` (`CV_QUERY_002`).
   - FastAPI `lifespan` (enabled when `manage_lifecycle: bool = True`): shuts down in strict order `stream_manager.stop()` -> `vlm_worker.stop()` -> `index.close()`, preventing `SQLiteWalConnection is closed` errors from background workers.
   - `AppError` handler looks up `meta = OV_ERROR_REGISTRY.get(exc.code_str)`, falls back to `status_code = meta.http_status if meta is not None and meta.http_status is not None else 500`, and scrubs `message` / `details` with `scrub_ov_secrets`.
   - `RequestValidationError` handler maps invalid `/api/v1/query` payloads to HTTP `400` (`CV_QUERY_001`) and invalid `/api/v1/stream/prompts` / `/api/v1/events/verify` payloads to HTTP `400` (`CV_GROUND_003` / `CV_QUERY_001`), keeping `400` contract alignment with `docs/03`.
   - Strict Pydantic request/response models & endpoints:
     - `GET /healthz -> HealthResponse` (`status`, `cam_id`, `observations`, `tracks`, `vlm_verifications`, `vram_used_mb`, `hard_ceiling_mb`, `stream_running`; null-safe when `probe`/`governor` is `None`).
     - `POST /api/v1/query -> QueryResponse` (`NaturalLanguageQuery` -> runs `text_encoder.encode_text([q.query_text])` + `index.query(...)` via `fastapi.concurrency.run_in_threadpool`).
     - `GET /api/v1/live/snapshot -> LiveSnapshotResponse` (`include_frame: bool = True` -> `live_hub.snapshot(include_frame=include_frame)`).
     - `GET /api/v1/live/mjpeg`: `max_frames: int | None = Query(default=None, ge=1, le=10000)`, `timeout_sec: float = Query(default=1.0, gt=0.0, le=10.0)`. Streams `multipart/x-mixed-replace; boundary=frame` via `run_in_threadpool(live_hub.wait_for_jpeg, last_seq, slice_timeout)` in `<= 0.5s` slices, **always** updating `last_seq = new_seq` whenever `new_seq > last_seq` (preventing busy spin on `jpeg_bytes=None`), checking `await request.is_disconnected()` & app shutdown event, and breaking cleanly on bounded `max_frames` idle timeouts.
     - `GET /api/v1/stream/status -> StreamStatusResponse`: scrubbed telemetry (`attached: bool` + manager status).
     - `POST /api/v1/stream/prompts -> StreamStatusResponse` (`PromptUpdateRequest`: non-empty `1..64` non-blank strings, optional `score_threshold` `[0.0, 1.0]`, finite, non-bool -> `503` if `stream_manager is None`).
     - `POST /api/v1/events/verify -> EventVerifyQueuedResponse` (`202` `{event_id, status: "queued"}`): `EventVerifyRequest(event_id: str, question: str, max_frames: int = Field(default=4, ge=1, le=32))`. Checks duplicate active/persisted `event_id` -> `409 Conflict`; `vlm_worker is None` -> `503 CV_VLM_002`; `stream_manager is None` or 0 buffered frames -> `400 CV_GROUND_003`. Stores future under `_lock` and evicts completed future entries on lookup once persisted in `index` (bounding retained failed records).
     - `GET /api/v1/events/{event_id} -> VlmVerificationStatusResponse`: strips/validates non-blank `event_id` (`400 CV_QUERY_001` if blank); returns `200` with persisted `VlmVerificationOutput` from `state.index`, `202` `{"status": "pending"}` while running, `500`/`AppError` if future failed, or `404` if unknown.
6. **Architectural & Guardrail Constraints:**
   - Zero heavy ML / `pynvml` / `ultralytics` / `anyio` direct imports in `src/ov_analytics/api/` or `eval/bench_m6_mediamtx_e2e_soak.py` (using `fastapi.concurrency.run_in_threadpool`).
   - Full `ruff format`, `ruff check + TID251`, `mypy --strict`, and CPU `./ops/verify.sh` pass.
7. **Real RTX 5060 `MediaMTX` Full 3-Tier Cascade RTSP E2E Soak (`eval/bench_m6_mediamtx_e2e_soak.py`):**
   - Imports `ov_analytics` first so `OPENCV_FFMPEG_CAPTURE_OPTIONS` configures RTSP timeouts.
   - Handles `SIGINT`/`SIGTERM` + `try/finally` + pre-cleanup (`docker rm -f ov-mediamtx-m6-soak`) cleanly; runs `bluenviron/mediamtx:1.12.2` bound to `127.0.0.1:18554`.
   - Builds a matched `300`-frame `854×480` H.264 clip from real `DAVIS-2017` sequences scaled/padded to `854×480` (`bears`, `cows`, `camel`, `car-shadow`), streams continuously over RTSP TCP (`ffmpeg -re -stream_loop -1 -f rtsp -rtsp_transport tcp`), waits for TCP/RTSP readiness before `OpenCvVideoSource.open()`.
   - Executes **Full 3-Tier Cascade**:
     - **Tier 1 (Hot):** `Owlv2Adapter(score_threshold=0.10)` keyframe-gated (`keyframe_interval=15`) + `UnifiedTracker(backend="rust")` + `Siglip2EdgeVisionEncoder` on `data/models/siglip2_vision_fp16.engine` (`TRT 10.16 FP16`) + `SemanticVideoIndex` (`dim=768`) + `LiveFrameHub`. Query text encoder runs on CPU (`Siglip2Encoder(device="cpu")`) and calibrates `index.set_calibration(...)` at startup so Tier `"hot"` stays `<= 2200 MiB`.
     - **Tier 2 (Mask Burst):** During/after live RTSP track indexing (`>= 300` RTSP frames), launches a `Sam2VideoTrackerAdapter` propagation burst on buffered live RTSP frames (producing a `TrackMaskRecord` via `MaskRLE`).
     - **Tier 3 (Slow Async VLM):** Calls FastAPI `POST /api/v1/events/verify` -> `AsyncVlmWorker` (`SmolVLM2Adapter` 4-bit NF4, `vqa_yesno`) under shared `VramBudgetGovernor(hard_ceiling_mb=6656)` + `NvmlGpuProbe`, verifying Tier 2 `"mask"` shedding when `"vlm"` acquires and asserting `GET /api/v1/events/{event_id}` persists in SQLite WAL.
   - Stops `RtspStreamManager` cleanly BEFORE stopping `ffmpeg` and removing Docker `mediamtx`.
   - Exercises live FastAPI `TestClient` routes (`GET /healthz`, `GET /api/v1/stream/status`, `GET /api/v1/live/snapshot`, `GET /api/v1/live/mjpeg?max_frames=3`, `POST /api/v1/query` with `len(matches) >= 1` and `embeddings_indexed > 0`, `POST/GET /api/v1/events/...`).
   - Reports both `stream_wall_fps` and `pipeline_compute_fps` honestly alongside `peak_nvml_vram_mb` (`<= 6656 MiB`) and `CV_VRAM_001/002 == 0` in `docs/benchmarks/m6_mediamtx_e2e_soak.json`.
