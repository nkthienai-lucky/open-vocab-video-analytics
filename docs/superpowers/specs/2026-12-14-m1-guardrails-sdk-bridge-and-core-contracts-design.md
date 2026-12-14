# M1 Design Spec — Guardrails (`L6+L2`), `cv-edge-sdk` Bridge & Core Contracts

- **Ngày lập:** `2026-12-14`
- **Trạng thái:** `Approved (Adversarial Spec Audited — 2 Critical, 6 Major, 5 Minor Resolved)`
- **Phạm vi Milestone:** `M1` — Dựng khung kiểm soát 7 tầng (`Layer 6 + Layer 2 + Layer 7` ngay Task 1), cầu nối `cv-edge-sdk v0.1.0` (`ba592bca457641d4506b2970bba999a5e4f8d105`), hợp đồng dữ liệu chặt (`OV_ERROR_REGISTRY`, Pydantic v2), `VramBudgetGovernor` cho RTX 5060 `8151 MiB`, `SemanticVideoIndex` (`VectorGallery dim=768` + `SQLiteWalConnection`), `HotPathPipeline` (chạy trên synthetic MP4 thật), `MaskRLE` + `J&F` + `BoundedMemoryBankPolicy`.

---

## 1. Mục tiêu, Trình tự Triển khai & Non-Goals của `M1`

### 1.1. Rollout Order (Tuân thủ 7-Layer Deterministic Guardrails)
Triển khai `M1` theo **6 Task tuần tự**, bắt buộc hoàn tất & vượt qua `./ops/verify.sh` ở Task 1 trước khi viết bất kỳ logic nào của Task 2–6:

1. **Task 1 — Layers 6 + 2 + 7 First:** `pyproject.toml`, `./ops/verify.sh`, `.github/workflows/ci.yml`, `AGENTS.md` (`<= 30` dòng), `src/ov_analytics/__init__.py`, và `tests/unit/test_import_boundaries.py`.
2. **Task 2 — Layers 1 + 5 (`errors.py` & `schemas.py`):** `OV_ERROR_REGISTRY` (kế thừa 15 mã SDK + 14 mã P3), strict Pydantic v2 discriminated unions & finite float/non-bool validators.
3. **Task 3 — Deterministic `VramBudgetGovernor` (`runtime/`):** `GpuMemoryProbe` Protocol (`NullGpuProbe` / `NvmlGpuProbe`), admission control trần cứng `6656 MiB`, lease context manager & `CV_VRAM_001/002` shedding.
4. **Task 4 — `cv-edge-sdk` Bridge (`index/`, `adapters/`, `pipeline/`):** `SemanticVideoIndex` (`VectorGallery(dim=768)` + `SQLiteWalConnection` + SigLIP2 sigmoid calibration), Adapter Protocols + deterministic CPU synthetic adapters, `HotPathPipeline` (`VideoSourceProtocol` -> `MotionGate` -> Grounder -> `UnifiedTracker` -> Encoder -> `VectorGallery`/`SQLite`/`LiveFrameHub`).
5. **Task 5 — Mask Codec, `J&F` Evaluator & `BoundedMemoryBankPolicy` (`masks/`):** Pure-NumPy COCO-compatible `MaskRLE`, `compute_jaccard_j`, `compute_contour_f`, `compute_j_and_f`, và `BoundedMemoryBankPolicy` chống OOM chuỗi dài.
6. **Task 6 — Layer 3 Verification & M1 Ledger (`tests/`, `eval/bench_m1_core.py`):** `hypothesis` property suites, synthetic MP4 E2E pipeline integration, `SQLiteWalConnection` multi-thread stress, Rust↔Python `VectorGallery` `dim=768` parity (`<= 1e-6`), ghi số đo thật vào `STATUS.md`.

### 1.2. Explicit `M1` Non-Goals
- **Không tải weights thật từ HuggingFace** trong `M1` (`Grounding-DINO-Tiny`, `OWLv2`, `SigLIP 2`, `SAM 2.1`, `SmolVLM2` thuộc `M2–M4`).
- **Không xuất ONNX / build TensorRT engine thật** (`M5`).
- **Không dựng FastAPI HTTP/WebSocket server hoặc cấu hình `MediaMTX`** (`M6`).
- **Không sửa bất kỳ file nào trong `cv-edge-sdk/`** — chỉ dùng `cv-edge-sdk v0.1.0` ở SHA đã ghim.

---

## 2. Task 1 — Packaging, Layer 2 Static Analysis, Layer 6 CI & Layer 7 (`AGENTS.md`)

### 2.1. `pyproject.toml`
```toml
[build-system]
requires = ["hatchling>=1.25.0"]
build-backend = "hatchling.build"

[project]
name = "open-vocab-video-analytics"
version = "0.1.0"
description = "Open-Vocabulary Video Analytics, Video Mask Tracking & Small VLM Distillation on RTX 5060 8GB"
readme = "README.md"
license = { text = "MIT" }
requires-python = ">=3.12,<3.13"
dependencies = [
    "cv-edge-sdk",
    "numpy>=2.0.0",
    "opencv-python-headless>=4.10.0",
    "pydantic>=2.9.0",
    "pyyaml>=6.0.2",
    "scipy>=1.14.0",
]

[project.optional-dependencies]
cpu = [
    "onnxruntime>=1.20.0,<1.27.0",
]
gpu = [
    "onnxruntime-gpu>=1.20.0,<1.27.0",
    "nvidia-ml-py>=12.560.0",
    "tensorrt-cu12>=10.8.0,<11",
    "torch>=2.7.0",
    "torchvision>=0.22.0",
]

[dependency-groups]
dev = [
    "hypothesis>=6.120.0",
    "mypy>=1.14.0",
    "pytest>=8.3.0",
    "ruff>=0.8.0",
    "types-PyYAML>=6.0.12",
]

[tool.hatch.build.targets.wheel]
packages = ["src/ov_analytics"]

[tool.uv]
package = true
conflicts = [[{ extra = "cpu" }, { extra = "gpu" }]]
override-dependencies = ["opencv-python; sys_platform == 'never'"]

[tool.uv.sources]
cv-edge-sdk = { git = "https://github.com/nkthienai-lucky/cv-edge-sdk.git", rev = "ba592bca457641d4506b2970bba999a5e4f8d105" }
torch = [{ index = "pytorch-cu128" }]
torchvision = [{ index = "pytorch-cu128" }]

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src", "."]
```

### 2.2. Layer 2 (`ruff TID251` + `mypy --strict`)
- `[tool.ruff]`: `target-version = "py312"`, `line-length = 100`, `extend-exclude = [".sdk-src"]`.
- `[tool.ruff.lint]`: `select = ["E", "F", "I", "UP", "B", "SIM", "TID251"]`.
- `[tool.ruff.lint.flake8-tidy-imports.banned-api]`:
  - `"ultralytics"`: *"AGPL-3.0 boundary: ultralytics is strictly forbidden everywhere in open-vocab-video-analytics."* (không ngoại lệ).
  - `"cv2.imshow"`: *"Headless Edge runtime: cv2.imshow is banned."*
  - `"torch"` / `"torchvision"` / `"tensorrt"` / `"transformers"` / `"accelerate"` / `"bitsandbytes"` / `"sam2"`: *"Heavy ML/GPU isolation: only permitted inside designated adapter/trt modules (M2–M5)."*
  - `"pynvml"`: *"NVML isolation: pynvml is only permitted inside src/ov_analytics/runtime/nvml_probe.py."*
- `[tool.ruff.lint.per-file-ignores]`: trong `M1` chỉ mở `TID251` cho `src/ov_analytics/runtime/nvml_probe.py` (M2–M5 mới thêm đường dẫn adapter tương ứng khi tạo file).
- `[tool.mypy]`: `python_version = "3.12"`, `strict = true`, `warn_unreachable = true`, `disallow_any_generics = true`; `overrides` `ignore_missing_imports = true` cho `["cv2", "cv2.*", "cv_edge_sdk_rs", "cv_edge_sdk_rs.*", "onnxruntime", "onnxruntime.*", "pynvml", "scipy.*", "tensorrt", "tensorrt.*", "torch", "torch.*", "torchvision", "torchvision.*"]`.
- `tests/unit/test_import_boundaries.py`: kiểm tra AST toàn bộ `src/`, `tests/`, `eval/`, `ops/`:
  1. Tuyệt đối không xuất hiện `ultralytics`, `cv2.imshow`, `from cv2 import imshow`, hoặc lách luật `getattr(cv2, "imshow")` / `__import__("ultralytics")` / `importlib.import_module("ultralytics")`.
  2. `nvml_probe.py` chỉ được import `pynvml` bên trong hàm/method (không nằm ở `Module.body` top-level), để CPU CI không lỗi `ModuleNotFoundError`.

### 2.3. Layer 6 (`./ops/verify.sh` & `.github/workflows/ci.yml`) & Layer 7 (`AGENTS.md`)
- `./ops/verify.sh` (`< 30s`):
  - Tự thêm `.venv/bin` và `$HOME/.cargo/bin` vào `PATH` nếu tồn tại.
  - Chạy tuần tự: `ruff format --check .` -> `ruff check .` -> `mypy src/ov_analytics` -> `pytest tests/unit tests/integration -q`.
- `.github/workflows/ci.yml`:
  - Trigger: `push: branches: [main]`, `pull_request: branches: [main]`, `workflow_dispatch`.
  - `concurrency: { group: ${{ github.workflow }}-${{ github.event.pull_request.number || github.ref }}, cancel-in-progress: ${{ github.event_name == 'pull_request' }} }`.
  - Job **`verify`** (`ubuntu-latest`):
    1. Checkout repo hiện tại và checkout `nkthienai-lucky/cv-edge-sdk` tại đúng `ba592bca457641d4506b2970bba999a5e4f8d105` vào `.sdk-src`.
    2. Setup Rust (`dtolnay/rust-toolchain@stable` + `Swatinem/rust-cache@v2` trên `.sdk-src/crates/cv-edge-sdk-rs`) + cài `ffmpeg` qua `apt-get`.
    3. `astral-sh/setup-uv@v5` (`python-version: "3.12"`, `enable-cache: true`, `cache-dependency-glob: uv.lock`) -> `uv sync --locked --python 3.12 --extra cpu`.
    4. Build & cài `cv_edge_sdk_rs` vào `.venv`:
       `uvx --from 'maturin>=1.7,<2.0' maturin build --release -m .sdk-src/crates/cv-edge-sdk-rs/Cargo.toml --interpreter .venv/bin/python -o /tmp/rust_wheels && uv pip install --reinstall /tmp/rust_wheels/*.whl`.
    5. Chạy `./ops/verify.sh`.
- `AGENTS.md` (`<= 30` dòng): chỉ trỏ tới `./ops/verify.sh`, cấu trúc `src/ov_analytics/`, quy tắc không đặt worktree/`.venv` trên `/tmp`, và nhắc không điền số ước lượng vào `STATUS.md`.
- `src/ov_analytics/__init__.py`: thiết lập `os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|timeout;5000000")` (khớp `cv-edge-sdk` & FFmpeg 5+) trước khi import `cv2`.

---

## 3. Task 2 — Layer 1 + Layer 5 (`errors.py` & `schemas.py`)

### 3.1. `src/ov_analytics/errors.py`
- Kế thừa `DEFAULT_ERROR_REGISTRY`, `ErrorMeta`, `ErrorRegistry`, `AppError` từ `cv_edge_sdk.observability.errors` và `scrub_secrets` từ `cv_edge_sdk.observability.logging`.
- Định nghĩa `OV_ERROR_META: dict[str, ErrorMeta]` với **14 mã lỗi** đã chốt ở [03 — Datasets, Benchmarks & Conventions](../../03-DATASETS-BENCHMARKS-AND-CONVENTIONS.md) (`CV_GROUND_001..003`, `CV_MASK_001..003`, `CV_VLM_001..004`, `CV_VRAM_001..002`, `CV_QUERY_001..002`).
- `OV_ERROR_REGISTRY: ErrorRegistry = DEFAULT_ERROR_REGISTRY.extend(OV_ERROR_META)`.
- Helper `ov_error(code: str, message: str, details: Mapping[str, Any] | None = None) -> AppError` gắn sẵn `registry=OV_ERROR_REGISTRY` và **scrub đệ quy message/details qua `scrub_ov_secrets`** để mọi exception không rò rỉ token.
- `scrub_ov_secrets(value: Any) -> Any`: gọi `scrub_secrets(value)` của SDK và bổ sung regex `\bhf_[A-Za-z0-9_]+\b` đệ quy trên `str`, `bytes`, `BaseException`, `Mapping`, `list`/`tuple`/`set`/`frozenset` (vì SDK chỉ scrub `KGAT_*` và `HF_TOKEN=...`, chưa scrub `hf_*` đứng độc lập).

### 3.2. `src/ov_analytics/schemas.py`
Mọi model kế thừa base `_StrictModel(BaseModel)` với `model_config = ConfigDict(extra="forbid", frozen=True)`:
- **Validators chống silent coercion (Layer 5):**
  - `_reject_bool_and_non_finite(v)`: từ chối `bool` trên **cả trường `int` lẫn `float`** (Pydantic v2 mặc định ép `True -> 1`) và từ chối `NaN`/`Inf` trên mọi trường số thực (`conf`, `score`, `bbox`, `threshold`, `siglip_logit_scale`).
  - `_validate_xyxy(box)`: đảm bảo `x1 < x2`, `y1 < y2`, toàn bộ hữu hạn và `>= 0.0`.
- **Các hợp đồng cốt lõi:**
  - `PromptSpec` (discriminated union theo `kind`):
    - `TextPromptSpec(kind="text", text: str)` (strip & min_length=1)
    - `BoxPromptSpec(kind="box", xyxy: tuple[float, float, float, float], label: str | None = None)`
    - `PointPromptSpec(kind="point", xy: tuple[float, float], is_positive: bool = True)`
  - `OpenVocabDetection`: `xyxy: tuple[float, float, float, float]`, `conf: float` (`[0.0, 1.0]`), `label: str` (`min_length=1`), `prompt_index: int = Field(ge=0)`.
  - `MaskRLE`: `size_hw: tuple[int, int]` (`H > 0, W > 0`, non-bool), `counts: tuple[int, ...]` (Fortran-order alternating `[zeros, ones, zeros, ...]`, mọi phần tử `c >= 0` non-bool, tổng `sum(counts) == H * W`).
  - `TrackMaskRecord`: `track_id: int`, `frame_idx: int`, `ts_ms: int`, `class_label: str`, `bbox_xyxy: tuple[float, float, float, float]`, `mask_rle: MaskRLE`, `j_score: float | None = None`, `f_score: float | None = None`.
  - `SemanticIndexRecord`: `uid: str`, `track_id: int`, `cam_id: str`, `class_label: str`, `t_start_ms: int`, `t_end_ms: int`, `embedding_dim: int = 768`, `confidence: float`.
  - `NaturalLanguageQuery`: `query_text: str` (`min_length=1`), `cam_id: str | None = None`, `min_t_ms: int | None = None`, `max_t_ms: int | None = None`, `top_k: int = Field(default=10, ge=1, le=200)`, `min_calibrated_score: float = Field(default=0.0, ge=0.0, le=1.0)`; validator kiểm tra `min_t_ms <= max_t_ms` (vi phạm ném `ValidationError` / chuyển thành `CV_QUERY_001` ở tầng boundary).
  - `QueryMatch`: `uid: str`, `track_id: int`, `cam_id: str`, `class_label: str`, `t_start_ms: int`, `t_end_ms: int`, `raw_cosine: float`, `calibrated_score: float`.
  - `VlmVerificationOutput`: `event_id: str`, `verified: bool`, `confidence: float` (`[0.0, 1.0]`), `reasoning: str` (`min_length=1`), `detected_attributes: tuple[str, ...] = ()`.
  - `VramBudgetConfig`: `physical_vram_mb: int = Field(default=8151, gt=0)`, `hard_ceiling_mb: int = Field(default=6656, gt=0)`, `driver_safety_margin_mb: int = Field(default=512, ge=0)`, `hot_tier_mb: int = Field(default=2200, ge=0)`, `mask_tier_mb: int = Field(default=1800, ge=0)`, `vlm_tier_mb: int = Field(default=3500, ge=0)`, `shed_cooldown_sec: float = Field(default=5.0, ge=0.0)` (validator kiểm tra `hard_ceiling_mb < physical_vram_mb` và `driver_safety_margin_mb < physical_vram_mb`).
  - `PipelineConfig`: `cam_id: str`, `keyframe_interval: int = Field(default=5, ge=1)`, `embedding_dim: int = Field(default=768, ge=1)`, `siglip_logit_scale: float = Field(default=10.0, gt=0.0)`, `siglip_logit_bias: float = -2.0`, `allow_non_commercial_teacher: bool = False`, `privacy_mode: Literal["strict", "relaxed"] = "strict"`, `motion_gate: MotionGateConfig`, `tracker: UnifiedTrackerConfig`, `vram_budget: VramBudgetConfig`.

---

## 4. Task 3 — Deterministic `VramBudgetGovernor` (`src/ov_analytics/runtime/`)

- **`src/ov_analytics/runtime/nvml_probe.py`** (file duy nhất mở ngoại lệ `TID251` cho `pynvml`):
  - `GpuMemoryProbe` Protocol: `used_vram_mb() -> int`, `total_vram_mb() -> int`.
  - `NullGpuProbe(total_mb=8151, used_mb=0)` cho CPU CI và unit/property tests xác định.
  - `NvmlGpuProbe(device_index=0)` lazy-import `pynvml` bên trong `__init__` / method, fallback an toàn nếu chưa có GPU.
- **`src/ov_analytics/runtime/vram_governor.py`**:
  - `TierName = Literal["hot", "mask", "vlm"]`
  - `GovernorState = Literal["HOT_ONLY", "MASK_ACTIVE", "VLM_BURST", "SHEDDING"]`
  - `@dataclass(frozen=True, slots=True) class VramLease(lease_id: str, tier: TierName, reserved_mb: int)`
  - `VramBudgetGovernor(config: VramBudgetConfig, probe: GpuMemoryProbe | None = None, logger: StructuredLogger | None = None, clock: Callable[[], float] = time.monotonic)`:
    - Đồng bộ bằng `threading.RLock`; tách bạch **`_active_leases: dict[TierName, int]`** (đếm số luồng đang thực thi bên trong `with acquire_tier(...)`) khỏi **`_resident_mb: dict[TierName, int]`** (weights đang cache trên GPU giữa các lần gọi).
    - `register_shed_handler(tier: TierName, handler: Callable[[], None])` & `evict_tier(tier: TierName)` (giải phóng tường minh weights cache khi không giữ active lease).
    - `state` property: nếu đang `"SHEDDING"` và `clock() >= _shed_until`, **tự động phục hồi** về trạng thái nền (`"VLM_BURST"` nếu `vlm` active/resident, `"MASK_ACTIVE"` nếu `mask` active/resident, ngược lại `"HOT_ONLY"`).
    - `@contextmanager acquire_tier(tier: TierName, estimated_mb: int | None = None) -> Iterator[VramLease]`:
      1. Validate `estimated_mb` (nếu truyền vào phải là `int >= 0`, không phải `bool`; ngược lại lấy mặc định theo tier).
      2. Kiểm tra cooldown sau `SHEDDING`; nếu `clock() < _shed_until` và `tier in ("mask", "vlm")`, ném `ov_error("CV_VRAM_001", ...)`.
      3. Tính **ngân sách quản lý nội bộ** (`total_managed = sum(max(_resident_mb[t], _peak_active_mb[t]) for t in tiers)`, `delta_managed = max(0, req_mb - _resident_mb[tier])`) và **ngưỡng thiết bị toàn cục** (`probe.used_vram_mb() + delta_managed <= physical_vram_mb - driver_safety_margin_mb`).
      4. Nếu `total_managed + delta_managed > config.hard_ceiling_mb` hoặc vượt ngưỡng probe thiết bị: tìm các tier khác theo thứ tự ưu tiên shed (`"vlm"` trước `"mask"`, không bao giờ tự shed `"hot"`; khi `tier == "hot"` được phép shed cả `"vlm"` và `"mask"`) **với điều kiện `_active_leases[other] == 0 and _resident_mb[other] > 0`**. Lấy danh sách `shed_fn` dưới lock, **nhả `self._lock` trước khi gọi `shed_fn()`** (chống ABBA deadlock), sau đó khóa lại, cập nhật `_resident_mb[other] = 0` và tái kiểm tra cả 2 điều kiện. Nếu vẫn vượt -> ném `ov_error("CV_VRAM_001", ...)`.
      5. Tăng `_active_leases[tier] += 1`, cập nhật `_resident_mb[tier] = max(_resident_mb[tier], req_mb)` (weights giữ resident sau lease cho tới khi bị `evict_tier`/`shed_fn`), cấp `VramLease`. Trong `finally`: giảm `_active_leases[tier] -= 1` và cập nhật `state`.
    - `record_oom_shedding(exc: BaseException) -> None`: đặt `state = "SHEDDING"` + `_shed_until = clock() + shed_cooldown_sec`, nhả lock khi gọi `shed_fn` của `"vlm"` và `"mask"` nếu idle (đánh dấu pending eviction nếu đang active để `finally` dọn ngay khi kết thúc frame), ghi log `CV_VRAM_002`.

---

## 5. Task 4 — `cv-edge-sdk` Bridge: `SemanticVideoIndex` & `HotPathPipeline`

### 5.1. `src/ov_analytics/index/semantic_store.py`
- **`calibrated_sigmoid_score(cos_sim: float, logit_scale: float = 10.0, logit_bias: float = -2.0) -> float`**:
  - Tính $\sigma(\text{logit\_scale} \cdot \text{cos\_sim} + \text{logit\_bias})$ một cách ổn định số học (clamp exponent `[-60.0, 60.0]`), trả về `[0.0, 1.0]`.
- **`SemanticVideoIndex`**:
  - Bảo vệ mọi truy cập `self._gallery` bằng **`self._lock = threading.RLock()`** (vì `PyRustVectorGallery` trong `cv_edge_sdk_rs` là `#[pyclass]` dùng `&mut self`, gọi đa luồng trực tiếp sẽ ném `RuntimeError: Already borrowed`). Thứ tự khóa luôn là `self._lock` -> `self._db.transaction()` để tránh deadlock.
  - Bao bọc `VectorGallery(dim=embedding_dim, max_entries=max_entries, part_layout="half_split", backend=gallery_backend, registry=OV_ERROR_REGISTRY)` và `SQLiteWalConnection(db_path, registry=OV_ERROR_REGISTRY)`.
  - Khởi tạo DDL SQLite WAL trong `with db.transaction():`:
    - Bảng `tracks(track_uid TEXT PRIMARY KEY, track_id INTEGER, cam_id TEXT, class_label TEXT, first_ts_ms INTEGER, last_ts_ms INTEGER, observation_count INTEGER)`
    - Bảng `observations(uid TEXT PRIMARY KEY, track_uid TEXT, frame_idx INTEGER, ts_ms INTEGER, x1 REAL, y1 REAL, x2 REAL, y2 REAL, conf REAL)`
    - Bảng `mask_events(event_id TEXT PRIMARY KEY, track_uid TEXT, frame_idx INTEGER, ts_ms INTEGER, size_h INTEGER, size_w INTEGER, rle_json TEXT, j_score REAL, f_score REAL)`
    - Bảng `vlm_verifications(event_id TEXT PRIMARY KEY, verified INTEGER, confidence REAL, reasoning TEXT, attrs_json TEXT, created_ts_ms INTEGER)`
  - `upsert_observation(...)`:
    - Quy ước định danh tường minh: `track_uid = f"{cam_id}:{track_id}"`, `obs_uid = f"{cam_id}:{track_id}:{frame_idx}"`.
    - Kiểm tra `emb.shape == (embedding_dim,)` (lệch chiều ném `ov_error("CV_QUERY_002", ...)`).
    - Dưới `with self._lock:`: gọi `self._gallery.upsert(uid=obs_uid, global_id=str(track_id), camera_id=cam_id, class_label=class_label, t_start_ms=ts_ms, t_end_ms=ts_ms, emb=emb, part_vis=(1.0, 1.0))` (đảm bảo dùng full L2 cosine ở cả Python và Rust SIMD) rồi ghi đồng bộ vào `tracks` + `observations` bên trong `with self._db.transaction():`.
  - `query(q: NaturalLanguageQuery, query_embedding: np.ndarray) -> list[QueryMatch]`:
    - Validate `query_embedding` (lệch chiều -> `CV_QUERY_002`).
    - Dưới `with self._lock:`: gọi `self._gallery.search(query_embedding, top_k=q.top_k, allowed_camera_ids=[q.cam_id] if q.cam_id else None, min_t_ms=q.min_t_ms, max_t_ms=q.max_t_ms, min_sim=-1.0, part_vis_q=(1.0, 1.0))`.
    - Ánh xạ `QueryMatch(uid=hit.uid, track_id=int(hit.global_id), cam_id=hit.camera_id, class_label=hit.class_label, t_start_ms=hit.t_start_ms, t_end_ms=hit.t_end_ms, raw_cosine=hit.sim, calibrated_score=...)`, lọc `>= q.min_calibrated_score` và sắp xếp giảm dần theo `calibrated_score`.

### 5.2. `src/ov_analytics/adapters/protocols.py`
- `@runtime_checkable class BaseOpenVocabGrounder(Protocol)`: `ground(frame_bgr: np.ndarray, prompts: Sequence[str], *, score_threshold: float = 0.25) -> list[OpenVocabDetection]`.
- `@runtime_checkable class BaseEmbeddingEncoder(Protocol)`: `dim: int`, `encode_crops(crops_bgr: Sequence[np.ndarray]) -> np.ndarray`, `encode_text(texts: Sequence[str]) -> np.ndarray`.
- `@runtime_checkable class BaseVideoMaskTracker(Protocol)`: `track_mask(...)` (khung chuẩn bị cho `M3`).
- `@runtime_checkable class BaseVideoVlm(Protocol)`: `verify_event(...)` (khung chuẩn bị cho `M4`, bắt buộc kiểm tra `allow_non_commercial_teacher` & `privacy_mode == "strict"`).
- **Deterministic CPU Fixtures (`SyntheticGrounder`, `SyntheticEmbeddingEncoder`):** Dùng đặc trưng màu sắc/tọa độ thật trên ảnh để tạo box (`conf >= 0.80` để vượt `UnifiedTrackerConfig.instant_confirm_conf=0.75` ngay frame `0`) & embedding `768-dim` chuẩn hóa L2 có ý nghĩa tách biệt hình học/màu (đỏ vs xanh) phục vụ test tích hợp thật ở `M1` mà **không mock** `HotPathPipeline` hay `VectorGallery`.

### 5.3. `src/ov_analytics/pipeline/hot_path.py`
- `DynamicLabelRegistry`: ánh xạ hai chiều xác định `label: str <-> class_id: int` cho `UnifiedTracker` (vì `UnifiedTracker` dùng `class_id: int`).
- `HotPathPipeline`:
  - Khởi tạo `MotionGate(config.motion_gate)`, `UnifiedTracker(config.tracker, backend=tracker_backend, registry=OV_ERROR_REGISTRY)`, `VramBudgetGovernor`, `SemanticVideoIndex`, `LiveFrameHub`, `StructuredLogger`.
  - `process_frame(frame: VideoFrame, prompts: Sequence[str]) -> HotPathFrameResult`:
    1. Kiểm tra `prompts` không rỗng (`not prompts` hoặc toàn chuỗi trắng -> ném `ov_error("CV_GROUND_003", ...)`).
    2. Gọi `gate_decision = self._motion_gate.evaluate(frame.frame_bgr)`.
    3. Nếu `not gate_decision.should_run_detector` hoặc `(frame.frame_idx % keyframe_interval != 0)`: gọi `self._tracker.predict_only(frame.frame_idx, frame.ts_ms, frame_wh=(w, h), is_stride_skip=True)`.
    4. Ngược lại (keyframe có chuyển động): xin `with self._governor.acquire_tier("hot", ...)`, gọi `grounder.ground(...)` -> quy đổi `OpenVocabDetection` sang `RawDetection` qua `DynamicLabelRegistry` -> `self._tracker.update(...)` -> cắt crop **clip chặt trong `[0, w] × [0, h]` và bỏ qua crop rộng/cao `< 1px`** trước khi gọi `encoder.encode_crops(...)` -> `index.upsert_observation(...)`.
    5. Xuất bản khung hình/tóm tắt mới nhất lên `LiveFrameHub.publish(...)` (nếu cấu hình JPEG/metadata).
  - `run_source(source: VideoSourceProtocol, prompts: Sequence[str], *, max_frames: int | None = None) -> HotPathSummary`: lặp qua `VideoSourceProtocol` và trả thống kê thực tế (`frames_read`, `keyframe_ground_calls`, `motion_skips`, `tracks_emitted`, `embeddings_indexed`).

---

## 6. Task 5 — Mask RLE, `J&F` Evaluator & `BoundedMemoryBankPolicy` (`src/ov_analytics/masks/`)

### 6.1. `src/ov_analytics/masks/rle.py`
- `encode_mask_rle(mask: np.ndarray) -> MaskRLE`:
  - Validate mảng 2D `(H, W)` (`H > 0, W > 0`, numeric/bool không chứa `NaN`/`Inf`); chuyển về binary `{0, 1}` theo Fortran-order (`np.asfortranarray(mask).ravel(order="F")`) tương thích COCO RLE (bắt đầu bằng số đếm `0`, mọi count `>= 0`).
  - Lỗi kích thước/kiểu/`NaN` ném `ov_error("CV_MASK_002", ...)`.
- `decode_mask_rle(rle: MaskRLE) -> np.ndarray`:
  - Kiểm tra `sum(rle.counts) == H * W`, mọi phần tử `>= 0`; giải mã về `np.ndarray` `dtype=np.uint8` `(H, W)` (giá trị `0` hoặc `1`).
- `compute_jaccard_j(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float`:
  - Kiểm tra cùng shape 2D; nếu cả hai đều rỗng -> `1.0`; nếu chỉ một bên rỗng -> `0.0`; ngược lại `intersection / union`.
- `compute_contour_f(pred_mask: np.ndarray, gt_mask: np.ndarray, bound_th: float = 0.008) -> float`:
  - Cài đặt chuẩn DAVIS/SA-V contour F-measure: trích đường viền nhị phân bằng `scipy.ndimage.binary_erosion(binary, structure=..., border_value=0)` (`binary ^ eroded`, bắt buộc `border_value=0` để mặt nạ full-1 hoặc `1×1` vẫn có đường viền ngoài cùng); đối khớp theo bán kính `ceil(bound_th * hypot(H, W))`; quy ước biên đều rỗng -> `1.0`, một bên rỗng -> `0.0`, **`P + R == 0.0` -> `0.0`**, ngược lại `2 * P * R / (P + R)`.
- `compute_j_and_f(pred_mask: np.ndarray, gt_mask: np.ndarray, bound_th: float = 0.008) -> tuple[float, float, float]`: trả về `(j, f, 0.5 * (j + f))`.

### 6.2. `src/ov_analytics/masks/memory_policy.py`
- `MemorySlot(frame_idx: int, is_seed: bool, token_cost: int = 1)`
- `MemoryAdmissionResult(retained_frames: tuple[int, ...], evicted_frames: tuple[int, ...])`
- `BoundedMemoryBankPolicy(max_pinned_seed_frames: int = 1, max_recent_frames: int = 6, max_total_entries: int = 8, pin_first_seed: bool = True)`:
  - Validate `max_pinned_seed_frames >= 1`, `max_recent_frames >= 1`, `max_total_entries >= max_pinned_seed_frames + 1`.
  - `record_frame(frame_idx: int, *, is_seed: bool = False) -> MemoryAdmissionResult`:
    1. Validate `frame_idx >= 0` và không phải `bool`.
    2. Nếu `frame_idx` đã nằm trong `seeds`: giữ nguyên vị trí ghim trong `seeds` (tuyệt đối không hạ cấp kể cả khi gọi `is_seed=False`), trả kết quả không evict.
    3. Nếu `is_seed=True`: nếu `len(seeds) < max_pinned_seed_frames`, thêm vào `seeds` (và xóa khỏi `recent` nếu đã có ở `recent`); nếu `len(seeds) >= max_pinned_seed_frames` với `pin_first_seed=True`, giữ seed gốc và đưa `frame_idx` vào `recent` (hoặc với `pin_first_seed=False`, evict seed cũ nhất trừ seed đầu nếu cần).
    4. Nếu `is_seed=False`: chèn / đẩy lên cuối `recent` (`OrderedDict`).
    5. **Luôn luôn (sau cả nhánh seed lẫn non-seed):** tính `allowed_recent = min(max_recent_frames, max_total_entries - len(seeds))` và pop FIFO từ `recent` cho tới khi `len(recent) <= allowed_recent`. Bất biến `len(seeds) + len(recent) <= max_total_entries` luôn giữ đúng 100%.

---

## 7. Task 6 — Layer 3 Verification & Benchmark Ledger (`eval/bench_m1_core.py`)

### 7.1. Kiểm thử Đơn vị & Thuộc tính (`tests/unit/`)
- `test_import_boundaries.py`: AST scan cấm `ultralytics`, `cv2.imshow`, cô lập `pynvml`.
- `test_errors_and_schemas.py`: kiểm tra toàn bộ `OV_ERROR_REGISTRY` (15 SDK + 14 P3 = 29 mã), reject `bool`/`NaN`/`Inf` ở mọi schema (cả `int` và `float`), reject `min_t_ms > max_t_ms`, kiểm tra `scrub_ov_secrets` với standalone `hf_*`, `HF_TOKEN=...`, `RTSP`, `Bearer`.
- `test_vram_governor_properties.py` (`hypothesis`): sinh chuỗi ngẫu nhiên các lệnh `acquire_tier`/`evict_tier`/`record_oom_shedding` và multi-thread stress -> khẳng định bất biến `total_managed_mb <= hard_ceiling_mb`, không shed tier đang giữ active lease, tự phục hồi sau cooldown, và không deadlock.
- `test_masks_and_memory_properties.py` (`hypothesis`):
  - Roundtrip `decode_mask_rle(encode_mask_rle(m)) == m` trên ma trận boolean/uint8 kích thước bất kỳ `(1..128, 1..128)`.
  - `compute_j_and_f`: `0.0 <= j, f, jf <= 1.0`, `m == gt -> (1.0, 1.0, 1.0)`, `m` và `1 - m` (không chồng lấn) -> `j == 0.0`.
  - `BoundedMemoryBankPolicy`: qua `10,000` frame, `len(bank) <= max_total_entries` và seed frame đầu tiên không bao giờ nằm trong `evicted_frames`.
- `test_semantic_store_parity.py`:
  - Parity `VectorGallery(dim=768, backend="python")` vs `VectorGallery(dim=768, backend="rust")` (`max_abs_diff <= 1e-6` khi `cv_edge_sdk_rs` được cài; test luôn chạy không skip trong CI vì CI build `cv_edge_sdk_rs`).
  - `SQLiteWalConnection` multi-thread concurrent write stress (`6` threads × `50` tx) kiểm tra `journal_mode=wal` và toàn vẹn `tracks`/`observations`.

### 7.2. Kiểm thử Tích hợp Thực tế (`tests/integration/test_hot_path_mp4.py`)
- Dùng `cv2.VideoWriter` tạo clip MP4 thật (`640×360`, `24` frames, có 2 đối tượng màu di chuyển giữa các frame tĩnh) -> nạp qua `OpenCvVideoSource` -> chạy `HotPathPipeline` với `SyntheticGrounder` + `SyntheticEmbeddingEncoder` -> truy vấn `NaturalLanguageQuery` trên `SemanticVideoIndex` -> kiểm tra:
  - `MotionGate` thật sự kích hoạt `static_skip` trên đoạn tĩnh và `motion` trên đoạn di chuyển.
  - `UnifiedTracker` giữ ổn định ID qua stride skip (`predict_only(is_stride_skip=True)`).
  - Truy vấn văn bản trả đúng đối tượng mục tiêu với `calibrated_score` cao hơn đối tượng nhiễu.
  - `LiveFrameHub.snapshot()` trả `(seq, None)` trước khi chạy và có payload sau khi `run_source()`.

### 7.3. `eval/bench_m1_core.py`
- Chạy `./ops/verify.sh` + đo thông số thực tế (`VectorGallery dim=768` Rust vs Python speedup với `N=1,000` & `N=10,000`, `HotPathPipeline` synthetic MP4 throughput, `SQLiteWalConnection` concurrency) -> xuất JSON ra `eval/results/m1_core_benchmark.json` (gitignored hoặc lưu artifact theo chuẩn) và cập nhật bảng `2.1` của `STATUS.md` bằng số đo thật kèm Git SHA.
