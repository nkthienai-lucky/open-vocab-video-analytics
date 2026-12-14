# ADR-003: Tái sử dụng `cv-edge-sdk v0.1.0` & Ranh giới `MultiTensorRunner`

- **Trạng thái:** `Accepted`
- **Ngày:** `2026-12-14`

## Bối cảnh
`cv-edge-sdk v0.1.0` (`ba592bca457641d4506b2970bba999a5e4f8d105`) cung cấp sẵn hạ tầng Edge CV đã kiểm chứng trên `RTX 5060 sm_120`: `observability`, `ingest`, `tracking`, `reid.VectorGallery`, `inference.TensorRunner`, `export.precision_gate`, `runtime.SQLiteWalConnection` & `LiveFrameHub`. Tuy nhiên, kiểm toán mã nguồn SDK cho thấy 3 điểm cần xử lý đúng hợp đồng:
1. `TensorRunner.infer(batch: np.ndarray) -> np.ndarray` chỉ hỗ trợ **đơn đầu vào / đơn đầu ra**; trong khi `Grounding-DINO-Tiny` (4 tensor đầu vào) và `SAM 2.1` Mask Decoder / Memory Attention cần **nhiều tensor đầu vào/đầu ra**.
2. `VectorGallery` được thiết kế với `part_aware_cosine_sim`, trong đó tham số `part_vis=(1.0, 1.0)` cho cả query và gallery item kích hoạt fast-path full L2-normalized cosine similarity cho **mọi số chiều** (bao gồm `dim=768` của `SigLIP 2`).
3. `SQLiteWalConnection` mở ở chế độ `isolation_level=None` (autocommit), còn `LiveFrameHub.snapshot()` trả `(seq, None)` trước khi có frame đầu tiên.

## Quyết định
1. **Ghim chặt `cv-edge-sdk`** tại SHA `ba592bca457641d4506b2970bba999a5e4f8d105` (`v0.1.0`) trong `pyproject.toml` và `.github/workflows/ci.yml` (cùng bản build wheel `cv_edge_sdk_rs`).
2. **Dùng trực tiếp SDK** cho:
   - `DEFAULT_ERROR_REGISTRY.extend(OV_ERROR_META)` (`OV_ERROR_REGISTRY`)
   - `StructuredLogger` + `scrub_secrets`
   - `OpenCvVideoSource`, `FFmpegNvdecSource`, `MotionGate`
   - `UnifiedTracker` (`backend="auto"`) với dynamic label-to-int mapping tại P3
   - `VectorGallery(dim=768, part_layout="half_split", backend="auto")` luôn truyền `part_vis=(1.0, 1.0)` và `part_vis_q=(1.0, 1.0)`
   - `TensorRunner` cho `SigLIP 2` vision/text encoder và `SAM 2.1` vision encoder
   - `SQLiteWalConnection` (mọi thao tác ghi nhiều bảng bọc trong `with db.transaction():`) và `LiveFrameHub`
3. **Giữ `MultiTensorRunner` trong `open-vocab-video-analytics`** cho các graph đa đầu vào (`Grounding DINO`, `SAM 2.1` decoder/memory) và vẫn tái dùng `get_trt_logger()`, `read_sidecar_meta()`, `sha256_file()`, `AppError` từ SDK để tránh sửa API ổn định của `cv-edge-sdk v0.1.0`.

## Hệ quả
- Không phải fork hay chỉnh sửa `cv-edge-sdk v0.1.0` ở `M0–M4`; tận dụng ngay tốc độ Rust `PyO3` (`cv_edge_sdk_rs`) cho `UnifiedTracker` và `VectorGallery(dim=768)`.
