# M3 Design Spec — `SAM 2.1 Hiera-Tiny` Streaming Video Mask Tracking & `BoundedMemoryBankPolicy`

- **Ngày lập:** `2026-12-14`
- **Trạng thái:** `Approved (Adversarial Spec Audited — 2 Critical, 4 Major, 3 Minor Resolved)`
- **Phạm vi Milestone:** `M3` — Triển khai Tier 2 Video Mask Tracker **`facebook/sam2.1-hiera-tiny`** (`Apache-2.0`) qua native `transformers 5.27.1` (`Sam2VideoModel`, `Sam2VideoProcessor`), tích hợp **`VramBudgetGovernor`** (`tier="mask"`) và **`BoundedMemoryBankPolicy`** (`O(1)` VRAM cho chuỗi dài `>= 1,800` frames), bổ sung lưu trữ `mask_events` trong `SemanticVideoIndex`, và chạy benchmark thực tế trên **RTX 5060 `8151 MiB` VRAM (`sm_120`)**.

---

## 1. Dependencies, Schema Update & Layer 2 Import Boundaries

### 1.1. Schema Update (`src/ov_analytics/schemas.py`)
- Cập nhật `TrackMaskRecord.bbox_xyxy` từ `tuple[float, float, float, float]` thành **`tuple[float, float, float, float] | None = None`** (vẫn chạy `_validate_xyxy` khi khác `None`).
- **Lý do:** Khi đối tượng bị che khuất hoặc ra khỏi khung hình (`object_score_logits <= 0`), `SAM 2.1` điền `NO_OBJ_SCORE = -1024.0` tạo mask toàn `0` (hoặc `PointPromptSpec` sinh mask rỗng); khi đó `bbox_xyxy = None` thay vì dựng box giả hay ném `ValidationError`.

### 1.2. Import Boundaries (`pyproject.toml` & `test_import_boundaries.py`)
- Không thêm gói ngoài `--extra gpu` hiện tại (`transformers 5.27.1` đã có sẵn `Sam2VideoModel` & `Sam2VideoProcessor`).
- `pyproject.toml`: thêm `"src/ov_analytics/adapters/sam2_tracker.py" = ["TID251"]` vào `[tool.ruff.lint.per-file-ignores]`.
- `tests/unit/test_import_boundaries.py`: thêm `"src/ov_analytics/adapters/sam2_tracker.py"` vào `ML_ALLOWED_FILES` (mọi import `torch`/`transformers`/`PIL` chỉ nằm bên trong hàm/method).
- `eval/bench_m3_sam2_tracking.py`: cấm import `torch`/`PIL`; đọc VRAM qua `NvmlGpuProbe` + `adapter.last_peak_vram_mb`, và giải mã PNG bảng màu (`PLTE`) của `DAVIS-2017` bằng pure stdlib (`struct`/`zlib`) + `cv2.imdecode`.

---

## 2. `Sam2VideoTrackerAdapter` (`src/ov_analytics/adapters/sam2_tracker.py`)

### 2.1. Hợp đồng `VramBudgetGovernor` & Dọn dẹp Session
- Mặc định `model_id = "facebook/sam2.1-hiera-tiny"` (`Apache-2.0`), `estimated_vram_mb = 1600`, `dtype = torch.bfloat16` trên CUDA (`torch.float32` trên CPU).
- `load()`: thử `local_files_only=True` trước rồi mới fallback tải mạng; cast tường minh `model.to(device=target_device, dtype=target_dtype)` (khớp `session.dtype` tránh lỗi `BFloat16` vs `Float` matmul ở `memory_attention`); đăng ký `self.unload` trên `governor` ở tier `"mask"` (`key=f"Sam2VideoTrackerAdapter:{id(self)}"`).
- `unload()`: xóa toàn bộ session & policy đang giữ tensor GPU (`self._sessions.clear()`, `self._policies.clear()`), giải phóng `_model`/`_processor`, `gc.collect()`, và `torch.cuda.empty_cache()`.
- Thứ tự cấp phát bắt buộc:
  1. Nếu nhận `TextPromptSpec` (cho session mới), giải quyết prompt qua `grounder.ground(...)` (`"hot"`) **trước khi** vào `governor.acquire_tier("mask", ...)` để tránh giữ đồng thời lease `"mask"` + `"hot"` gây deadlock shed hoặc OOM.
  2. Vào `with governor.acquire_tier("mask", self.estimated_vram_mb):` **trước** `self.load()`.
  3. Giữ `except AppError: raise` để bảo toàn `CV_VRAM_001`; CUDA OOM -> `governor.record_oom_shedding(exc)` (nếu có) + `self.unload()` + ném `ov_error("CV_VRAM_002", ...)`.

### 2.2. Streaming API trong `transformers 5.27.1` & `BoundedMemoryBankPolicy`
- Khởi tạo session streaming cho 1 hoặc nhiều object (`session_id`):
  ```python
  session = processor.init_video_session(
      video=None,
      inference_device=target_device,
      inference_state_device=target_device,
      video_storage_device=target_device,
      max_vision_features_cache_size=1,
      dtype=target_dtype,
  )
  ```
- **Chữ ký Streaming Session Đa đối tượng:**
  - `start_session(session_id: str, frame_bgr: np.ndarray, prompts: Mapping[int, PromptSpec], *, frame_idx: int = 0, ts_ms: int = 0) -> dict[int, TrackMaskRecord]`
  - `propagate_frame(session_id: str, frame_bgr: np.ndarray, *, frame_idx: int, ts_ms: int) -> dict[int, TrackMaskRecord]` (bắt buộc `frame_idx > last_frame_idx`, ngược lại ném `ov_error("CV_MASK_001", ...)`).
  - `end_session(session_id: str) -> None`
- **Hợp đồng `BaseVideoMaskTracker.track_mask(frame_bgr, prompt, *, frame_idx, ts_ms, track_id) -> TrackMaskRecord`:**
  - Validate `track_id` (int non-bool), `frame_idx >= 0` (non-bool), `ts_ms >= 0` (non-bool), `frame_bgr` 3-channel không rỗng (`CV_MASK_001`).
  - Nếu `track_id` chưa có session `f"track:{track_id}"`: giải `TextPromptSpec` (nếu có) -> `start_session(...)`.
  - Nếu đã có session: chỉ propagate khi `frame_idx > last_frame_idx` (tuyệt đối không gọi lại `add_inputs_to_inference_session` gây xóa trí nhớ tạm thời); nếu `frame_idx <= last_frame_idx`, ném `ov_error("CV_MASK_001", ...)`.
- **Chi tiết điều phối `Sam2VideoInferenceSession` (`transformers 5.27.1`):**
  - Thêm prompt trên frame khởi tạo bằng `processor.add_inputs_to_inference_session(..., original_size=(h, w))` với `input_boxes=[[[x1, y1, x2, y2]]]` hoặc `input_points=[[[[x, y]]]]` + `input_labels=[[[1 if is_positive else 0]]]`.
  - Chạy từng frame streaming: `pixel_values = processor(images=pil_img, return_tensors="pt")["pixel_values"]` -> `outputs = model(inference_session=session, frame=pixel_values, frame_idx=frame_idx)`.
  - Hậu xử lý mask: `logits = processor.post_process_masks([outputs.pred_masks.float()], original_sizes=[[h, w]], binarize=False)[0]` (bắt buộc bọc list `[...]`). Với multi-object session, giải quyết chồng lấn theo `argmax` trên logit (chỉ gán pixel cho object có logit lớn nhất và `> 0.0`).
  - **Eviction chống rò rỉ VRAM (O(1)):** Gọi `BoundedMemoryBankPolicy.record_frame(frame_idx, is_seed=...)`. Với mọi `evict_idx` trong `evicted_frames`, xóa sạch key `evict_idx` khỏi:
    - `session.processed_frames.pop(evict_idx, None)` (tránh rò ~`6 MiB/frame` = `10.8 GiB` trên `1,800` frames!)
    - `session.output_dict_per_obj[obj_idx]["non_cond_frame_outputs"].pop(evict_idx, None)` (và `"cond_frame_outputs"` chỉ khi `evict_idx` là seed bị thay thế)
    - `session.frames_tracked_per_obj[obj_idx].pop(evict_idx, None)`
    - `session.point_inputs_per_obj[obj_idx].pop(evict_idx, None)`
    - `session.mask_inputs_per_obj[obj_idx].pop(evict_idx, None)`

---

## 3. Lưu trữ `mask_events` trong `SemanticVideoIndex`

- Bổ sung vào `src/ov_analytics/index/semantic_store.py`:
  - `record_mask_event(event_id: str, cam_id: str, record: TrackMaskRecord) -> str`:
    - Validate `event_id.strip()` và `cam_id.strip()` không rỗng (`ValueError`).
    - Dưới `with self._lock, self._db.transaction():`: dùng `INSERT OR REPLACE INTO mask_events (event_id, track_uid, frame_idx, ts_ms, size_h, size_w, rle_json, j_score, f_score)` với `track_uid = f"{cam_id}:{record.track_id}"` và `rle_json = json.dumps(record.mask_rle.model_dump())`.
  - `mask_event_count() -> int`.
- Re-export `Sam2VideoTrackerAdapter` từ `src/ov_analytics/adapters/__init__.py`.

---

## 4. Verification & Real RTX 5060 Benchmark (`eval/bench_m3_sam2_tracking.py`)

- **CPU CI (`./ops/verify.sh`):** kiểm thử `test_m3_sam2_tracker.py` (`BaseVideoMaskTracker`, `CV_VRAM_001` khi chặn `"mask"`, `TextPromptSpec` thiếu `grounder` -> `CV_MASK_001`, `TrackMaskRecord(bbox_xyxy=None)`, `BoundedMemoryBankPolicy` eviction hook, `record_mask_event` WAL).
- **Real RTX 5060 Benchmark (`--extra gpu`):**
  1. **`DAVIS-2017` (`val`, `30` sequences, `59` objects):** Tải từ `https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip` vào `data/raw/davis2017/`, giải mã exact palette IDs qua `PLTE` PNG parser, tạo `BoxPromptSpec` từ mask GT frame `0` (bỏ qua object rỗng ở frame 0 nếu có). Chấm $\mathcal{J}$, $\mathcal{F}$, $\mathcal{J}\&\mathcal{F}$ theo chuẩn `davis2017-evaluation` (**loại trừ frame đầu `0` và frame cuối `T-1`**, trung bình không trọng số trên toàn bộ `59` đối tượng, giải quyết chồng lấn `argmax`), đo `FPS` và `Peak VRAM (MiB)`.
  2. **`1,800`-Frame Long-Term Streaming Soak:** Chạy `1,800` frame liên tục qua `Sam2VideoTrackerAdapter` + `BoundedMemoryBankPolicy(1, 6, 8)` và ghi nhận PyTorch + NVML VRAM tại các mốc `100`, `600`, `1200`, `1800` để chứng minh VRAM đi ngang O(1) dưới `6656 MiB`.
  3. Xuất `docs/benchmarks/m3_sam2_benchmark.json`. Trong `STATUS.md`: điền số đo thật cho `DAVIS-2017 (val)` & `1,800-Frame Soak`, giữ nguyên `TBD` cho `SA-V`, `Ref-YouTube-VOS`, `LVOS v2` (các bộ dữ liệu yêu cầu tải thủ công/gated).
