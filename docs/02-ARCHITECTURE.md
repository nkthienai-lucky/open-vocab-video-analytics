# 02 — System Architecture (`open-vocab-video-analytics`)

- **Ngày lập:** `2026-12-14`
- **Phương án được duyệt:** **Phương án A — Decoupled 3-Tier Fast-Slow Cascade**
- **Phần cứng mục tiêu:** `NVIDIA GeForce RTX 5060` (`8151 MiB` VRAM, `sm_120`), `i7-10700`, `23 GiB` RAM

---

## 1. Luồng xử lý End-to-End (3-Tier Fast-Slow Cascade)

```mermaid
sequenceDiagram
    autonumber
    participant VMS as MediaMTX (RTSP)
    participant ING as cv_edge_sdk.ingest<br/>(NVDEC + MotionGate)
    participant GOV as VramBudgetGovernor<br/>(Ceiling 6656 MiB)
    participant T1 as Tier 1 Hot Path<br/>(Grounder + UnifiedTracker + SigLIP2)
    participant IDX as SemanticVideoIndex<br/>(VectorGallery SIMD + SQLite WAL)
    participant T2 as Tier 2 Mask Burst<br/>(SAM 2.1 + BoundedMemoryBank)
    participant T3 as Tier 3 Slow Async<br/>(SmolVLM2 4-bit + Student)

    VMS->>ING: VideoFrame (BGR, ts_ms)
    ING->>ING: MotionGate.evaluate()
    alt static_skip
        ING->>T1: UnifiedTracker.predict_only(is_stride_skip=True)
    else motion / keyframe
        T1->>GOV: acquire_tier("hot", ~2048 MiB)
        GOV-->>T1: Lease granted (HOT_ONLY)
        T1->>T1: Grounder(keyframe) -> UnifiedTracker.update()
        T1->>T1: SigLIP2 Vision Encode (768-dim L2)
        T1->>IDX: upsert(VectorGallery) + atomic transaction(SQLite WAL)
    end

    Note over IDX,T2: Khi nhận Natural-Language Query hoặc Trigger Sự kiện
    IDX->>GOV: acquire_tier("mask", ~1600 MiB)
    GOV-->>T2: Lease granted (MASK_ACTIVE)
    T2->>T2: SAM 2.1 propagate với BoundedMemoryBankPolicy (<= 8 slots)
    T2->>IDX: Lưu MaskRLE + J&F metadata

    Note over IDX,T3: Hàng đợi bất đồng bộ cho sự kiện mơ hồ
    IDX->>GOV: acquire_tier("vlm", ~3400 MiB)
    GOV->>T2: Shed/suspend Tier 2 nếu active + 3400 > 6656 MiB
    GOV-->>T3: Lease granted (VLM_BURST)
    T3->>IDX: Ghi VlmVerificationOutput (JSON validated)
```

---

## 2. Ma trận Tái sử dụng `cv-edge-sdk v0.1.0` (`ba592bca`)

Mọi thành phần hạ tầng đã có trong `cv-edge-sdk v0.1.0` được tái sử dụng trực tiếp, không sao chép mã nguồn vào Project 3:

| Module `cv-edge-sdk v0.1.0` | Symbol / Contract tái sử dụng trực tiếp | Vai trò trong `open-vocab-video-analytics` |
|---|---|---|
| `cv_edge_sdk.observability.errors` | `ErrorRegistry`, `DEFAULT_ERROR_REGISTRY`, `ErrorMeta`, `AppError` | Kế thừa 15 mã lõi qua `DEFAULT_ERROR_REGISTRY.extend(OV_ERROR_META)` (14 mã P3) |
| `cv_edge_sdk.observability.logging` | `StructuredLogger`, `get_logger`, `scrub_secrets` | JSON log 1 dòng, rate-limit `10s`, che RTSP/Bearer/API tokens (bọc thêm `scrub_ov_secrets` cho `hf_*`) |
| `cv_edge_sdk.ingest` | `VideoFrame`, `VideoSourceProtocol`, `probe_video_stream`, `OpenCvVideoSource`, `FFmpegNvdecSource`, `MotionGate`, `MotionGateConfig` | Giải mã RTSP/MP4 (NVDEC + CPU fallback `CV_INGEST_002`) và lọc frame tĩnh trước Grounder |
| `cv_edge_sdk.tracking` | `RawDetection`, `TrackOutput`, `ClosedTrackRecord`, `UnifiedTrackerConfig`, `UnifiedTracker` | Theo dõi đối tượng taxonomy-agnostic (`class_id` ánh xạ từ open-vocab label bảng động ở P3) + tăng tốc Rust `cv_edge_sdk_rs` |
| `cv_edge_sdk.reid` | `VectorGallery(dim=768, backend="auto")`, `GalleryHit`, `validate_and_normalize_embedding`, `WeightedQualityPooler`, `LazyQualityGate` | Lưu & truy vấn `SigLIP 2` (`768-dim`) với Rust SIMD (`part_vis=(1.0, 1.0)` cho full cosine chuẩn) |
| `cv_edge_sdk.inference` (`runner` / `trt`) | `TensorRunner`, `create_tensor_runner`, `cv_edge_sdk.inference.trt.get_trt_logger`, `build_sidecar_meta`, `write_sidecar_meta`, `read_sidecar_meta`, `sha256_file` | Chạy `SigLIP 2` Vision/Text Encoder & `SAM 2.1` Image Encoder (đơn đầu vào); dùng chung singleton `_TRT_LOGGER` |
| `cv_edge_sdk.export` | `evaluate_precision_gate` (`CV_MODEL_004`), `build_trt_engine`, `export_openvino_ir` | Kiểm định suy hao lượng tử hóa & build TensorRT `sm_120` kèm `.meta.json` |
| `cv_edge_sdk.runtime` | `SQLiteWalConnection`, `LiveFrameHub` | Lưu metadata track/mask/event (`with db.transaction():`) và phát frame MJPEG/WS |

### Ranh giới mở rộng riêng tại `open-vocab-video-analytics` (Không đẩy ngược vào SDK)
1. **`MultiTensorRunner` (`M5`):** `cv_edge_sdk.inference.runner.TensorRunner.infer(batch: np.ndarray)` là single-input/single-output. Các mô hình đa đầu vào như `Grounding-DINO-Tiny` (`pixel_values`, `input_ids`, `attention_mask`, `token_type_ids`) và `SAM 2.1` Mask/Memory Decoder dùng `MultiTensorRunner` trong P3, nhưng vẫn gọi `get_trt_logger()` và `read_sidecar_meta()` từ SDK.
2. **`VramBudgetGovernor`:** Điều phối co-residency GPU trên `8151 MiB` VRAM giữa 3 Tier.
3. **`BoundedMemoryBankPolicy` + `MaskRLE` / `J&F`:** Quản lý bộ nhớ mặt nạ streaming và chấm điểm phân đoạn.
4. **Open-Vocab Prompt Registry & Dynamic Label Map:** Ánh xạ linh hoạt chuỗi nhãn tự do (`"red suitcase"`, `"forklift"`) sang `class_id: int` cho `UnifiedTracker` và `class_label: str` cho `VectorGallery`.

---

## 3. Thiết kế `VramBudgetGovernor` (RTX 5060 `8151 MiB` Guardrail)

```mermaid
stateDiagram-v2
    [*] --> HOT_ONLY: Init Tier 1 (~1.8–2.2 GB)
    HOT_ONLY --> MASK_ACTIVE: acquire_tier("mask") & projected <= 6656 MiB
    MASK_ACTIVE --> HOT_ONLY: release_tier("mask")
    HOT_ONLY --> VLM_BURST: acquire_tier("vlm") & projected <= 6656 MiB
    MASK_ACTIVE --> VLM_BURST: Evict/suspend Tier 2 -> run Tier 3 (nếu projected > 6656 MiB)
    VLM_BURST --> HOT_ONLY: release_tier("vlm")
    MASK_ACTIVE --> SHEDDING: CUDA OOM caught (CV_VRAM_002)
    VLM_BURST --> SHEDDING: CUDA OOM caught (CV_VRAM_002)
    SHEDDING --> HOT_ONLY: Tier 2 & 3 evicted + cooldown elapsed
```

### Quy tắc bất biến của `VramBudgetGovernor`
- **Tách bạch hai ngưỡng kiểm tra (tránh double-counting WDDM/CUDA context):**
  1. **Ngân sách Model quản lý (`hard_ceiling_mb = 6656` MiB):** Tổng bộ nhớ các tier đang thường trú + đang xin cấp phát (`total_managed_mb + delta_mb <= 6656 MiB`), chừa ~`1495 MiB` trên `8151 MiB` cho CUDA context, desktop/WDDM và activation spikes.
  2. **Ngưỡng phần cứng toàn thiết bị (`physical_vram_mb - driver_safety_margin_mb = 8151 - 512 = 7639` MiB):** Kiểm tra qua `GpuMemoryProbe` (`NvmlGpuProbe` đọc toàn thiết bị, `NullGpuProbe` trả `0` trên CPU CI): `probe_used_mb + delta_mb <= 7639 MiB`.
- **Tách `active_leases` (đang thực thi) khỏi `resident_mb` (weights đang cache) & Chống ABBA Deadlock:**
  1. Một tier đang giữ `active_leases[tier] > 0` **tuyệt đối không bị evict/shed giữa chừng**. Chỉ tier nhàn rỗi (`active_leases[other] == 0` và `resident_mb[other] > 0`) mới được phép shed (`"vlm"` -> `"mask"` khi `"hot"` hoặc tier khác cần chỗ).
  2. Thu thập callback `shed_fn` dưới `RLock`, **nhả lock trước khi gọi `shed_fn()`**, rồi giữ lock lại để cập nhật `resident_mb` và tái kiểm tra điều kiện cấp phát; nếu vẫn vượt trần -> từ chối bằng `AppError("CV_VRAM_001")` (`503`, `retryable=True`).
- **Emergency OOM Recovery & Cooldown (`CV_VRAM_002`):** Bắt `torch.cuda.OutOfMemoryError` hoặc thông điệp `CUDA error: out of memory` -> chuyển `SHEDDING`, giải phóng các tier không giữ execution lock (`mask`/`vlm`) + `torch.cuda.empty_cache()`, đặt `shed_cooldown_sec` và **tự động phục hồi** về trạng thái nền (`HOT_ONLY`) sau khi hết thời gian cooldown.

---

## 4. Cấu trúc Thư mục Dự kiến (Triển khai từ `M1`)

```text
open-vocab-video-analytics/
├── LICENSE
├── .gitignore
├── AGENTS.md                        # M1 Task 1 (<= 30 dòng)
├── pyproject.toml                   # M1 Task 1 (uv, ruff TID251, mypy --strict, pin cv-edge-sdk @ ba592bc)
├── README.md                        # M0
├── STATUS.md                        # M0 (khởi tạo 100% TBD)
├── LESSONS.md                       # M0 (Pre-Code Research vs Post-Execution Incidents)
├── .github/
│   ├── PULL_REQUEST_TEMPLATE.md     # M0
│   └── workflows/ci.yml             # M1 Task 1 (Python 3.12 + cv_edge_sdk_rs + ./ops/verify.sh)
├── ops/
│   ├── verify.sh                    # M1 Task 1 (Layer 6 gate < 30s)
│   └── mediamtx.yml                 # M6
├── configs/
│   └── rtx5060_8gb.yaml             # M1/M2+
├── docs/
│   ├── 01-PRD-AND-SCOPE.md          # M0
│   ├── 02-ARCHITECTURE.md           # M0
│   ├── 03-DATASETS-BENCHMARKS-AND-CONVENTIONS.md # M0
│   ├── adr/ADR-001..004.md          # M0
│   └── superpowers/specs/           # M0 (Audited M1 Design Spec)
├── src/ov_analytics/
│   ├── __init__.py                  # Thiết lập OPENCV_FFMPEG_CAPTURE_OPTIONS (timeout)
│   ├── errors.py                    # OV_ERROR_REGISTRY (M1)
│   ├── schemas.py                   # Strict Pydantic v2 contracts (M1)
│   ├── runtime/                     # VramBudgetGovernor + NvmlGpuProbe (M1)
│   ├── index/                       # SemanticVideoIndex (VectorGallery + SQLite WAL) (M1)
│   ├── masks/                       # MaskRLE + J&F + BoundedMemoryBankPolicy (M1)
│   ├── adapters/                    # Protocols + Grounder / SigLIP2 / SAM2.1 / SmolVLM2 (M1–M4)
│   ├── pipeline/                    # HotPathPipeline, MaskPipeline, AsyncVlmWorker (M1–M4)
│   └── api/                         # FastAPI Query & LiveFrameHub endpoints (M6)
├── eval/                            # M1–M5 benchmark & ablation scripts
└── tests/
    ├── unit/                        # M1+ (AST boundaries, hypothesis properties, contracts)
    └── integration/                 # M1+ (synthetic MP4 -> HotPath -> SQLite WAL)
```
