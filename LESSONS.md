# LESSONS — Kinh nghiệm Kỹ thuật & Nhật ký Sự cố (`open-vocab-video-analytics`)

> **Quy tắc tách bạch:**  
> - **Mục 1 (`Pre-Code Research`)** ghi lại các ràng buộc phần cứng, bản quyền, mô hình và bẫy tích hợp `cv-edge-sdk v0.1.0` đã kiểm chứng trước khi viết code.  
> - **Mục 2 (`Post-Execution Incidents`)** chỉ ghi sự cố, benchmark và bài học thực thi xảy ra từ Milestone **`M1`** trở đi (theo định dạng `YYYY-MM-DD [SUCCESS|WARNING|FAILURE]`).

---

## 1. Pre-Code Research (Khảo sát trước khi viết code)

### `[HARDWARE — RTX 5060 sm_120]` — Giới hạn VRAM `8151 MiB` & Rủi ro OOM khi chạy đồng thời 3 Tier
- **Thực tế đo tại host (`nvidia-smi`):** `NVIDIA GeForce RTX 5060` có tổng VRAM **`8151 MiB`** (Blackwell `sm_120`, CUDA 13.3 UMD). Sau khi trừ CUDA/cuBLAS context (~`450–600 MiB`) và desktop/WDDM/WSL overhead (~`900 MiB`), phần VRAM khả dụng an toàn cho các model quản lý nằm quanh **`6.5 GiB` (`6656 MiB`)**.
- **Hệ quả thiết kế:** Không thể giữ thường trú đồng thời `Grounding-DINO-Tiny` (~`0.8–1.0 GB` FP16) + `SigLIP 2` (~`0.5–0.7 GB` FP16) + `SAM 2.1 Hiera-Tiny` (~`1.5–1.8 GB` BF16) + `SmolVLM2-2.2B` (`~3.0–3.5 GB` 4-bit NF4 + KV cache) ở mức tải đỉnh cùng lúc mà không vượt `8151 MiB`. Đồng thời lưu ý **bẫy tính trùng (double-counting)**: `nvmlDeviceGetMemoryInfo().used` trả về tổng VRAM toàn thiết bị (đã bao gồm desktop/CUDA context), nên không được cộng trực tiếp `probe_used_mb` vào `req_mb` rồi so với `6656 MiB` (sẽ chặn oan `VLM_BURST`).
- **Phòng ngừa cơ khí hóa:** Xây dựng **`VramBudgetGovernor`** ở ngay **`M1`** tách bạch hai kiểm tra: (1) ngân sách model nội bộ (`resident_mb + req_mb <= hard_ceiling_mb=6656 MiB`) và (2) kiểm tra phần cứng toàn thiết bị (`probe_used_mb + delta_alloc_mb <= physical_vram_mb - driver_safety_margin_mb`), kết hợp `MotionGate` + keyframe gating cho Tier 1a và time-slicing không deadlock giữa Tier 2 (`MASK_ACTIVE`) và Tier 3 (`VLM_BURST`).

### `[MODEL MEMORY — SAM 2.1]` — Bẫy rò rỉ VRAM của Memory Bank không giới hạn trên video dài (`LVOS v2` / RTSP)
- **Thực tế kỹ thuật:** `facebook/sam2.1-hiera-tiny` (~`38.9M` tham số, `Apache-2.0`) dùng kiến trúc streaming memory (`64`-channel memory features + object pointers + RoPE cross-attention). Nếu giữ nguyên toàn bộ `non_cond_frame_outputs` trong `inference_state` qua hàng nghìn frame của `LVOS v2` hoặc luồng RTSP 24/7, RAM/VRAM tăng tuyến tính cho tới khi OOM.
- **Phòng ngừa cơ khí hóa:** Thiết kế **`BoundedMemoryBankPolicy`** ngay từ `M1` (`max_pinned_seed_frames=1`, `max_recent_frames=6`, `max_total_entries=8`), ép buộc FIFO eviction tường minh cho các frame trung gian ngoài seed frame và cửa sổ trượt `6` frame gần nhất, phát `CV_MASK_003` / structured log khi evict.

### `[LICENSE BOUNDARY]` — Bẫy bản quyền `Qwen2.5-VL-3B-Instruct` & `ultralytics`
- **Phát hiện khi kiểm tra model card:**
  - `Qwen/Qwen2.5-VL-3B-Instruct` phát hành dưới **`Qwen Research License Agreement`** (hạn chế mục đích nghiên cứu/phi thương mại, không phải Apache-2.0 như bản 32B).
  - `HuggingFaceTB/SmolVLM2-2.2B-Instruct` (~`2.25B` tham số) phát hành dưới **`Apache-2.0`**, tải được ở `4-bit NF4` (`bitsandbytes`) trong ~`3.0–3.5 GB` VRAM.
  - `ultralytics` mang giấy phép **`AGPL-3.0`**, bị cấm ở `cv-edge-sdk` và các runtime sản phẩm trong `AI-Engineer-CV`.
- **Phòng ngừa cơ khí hóa:**
  - Chọn **`SmolVLM2-2.2B-Instruct` (`Apache-2.0`)** làm Tier 3 VLM mặc định.
  - Cho phép `Qwen2.5-VL-3B-Instruct` *chỉ* như offline research teacher tùy chọn khi config bật tường minh `allow_non_commercial_teacher=True` (mặc định `False`, vi phạm ném `CV_VLM_001`).
  - Cấm `ultralytics` toàn repo ở Layer 2 (`ruff TID251` + AST test `test_import_boundaries.py`), không mở ngoại lệ cho bất kỳ file nào.

### `[ONNX / TRT EXPORT]` — Bẫy Export cho `Grounding DINO`, `OWLv2`, `SigLIP 2` & `TRT 10.16 sm_120`
- **Bẫy 1 (`Grounding-DINO-Tiny`):** Dùng block-diagonal self-attention mask giữa các cụm từ lớp văn bản; export ONNX naive với 1 prompt sẽ hardcode điều kiện vòng lặp và hỏng khi đổi số lớp động -> cần refactor attention mask theo tensor layout động (opset `17/18`) ở `M2/M5`.
- **Bẫy 2 (`OWLv2`):** Kiến trúc dual-encoder chưa có đủ ONNX config chuẩn trong mọi phiên bản `optimum` -> dùng wrapper export tách biệt và fallback `ONNX CUDA` / `PyTorch BF16` trước khi qua `TRT`.
- **Bẫy 3 (`SigLIP 2`):** Khác với CLIP softmax thuần, `SigLIP 2` dùng **sigmoid loss** với `logit_scale` và `logit_bias` học sẵn; lưu vector thô `768-dim` L2-normalized vào `VectorGallery` rồi chuẩn hóa điểm truy vấn qua `sigmoid(logit_scale * cos_sim + logit_bias)` để ngưỡng `min_sim` ổn định theo ngữ nghĩa.
- **Bẫy 4 (`TRT 10.16` trên `sm_120`, kế thừa từ P1 & P2):** Không bật đồng thời `BuilderFlag.INT8` + `BuilderFlag.FP16` khi build pure-INT8 trên TRT `10.16` (gây `MyelinCheckException`); giữ `cv_edge_sdk.export.precision_gate.evaluate_precision_gate` (`CV_MODEL_004`) tự fallback `trt_fp16`.

### `[SDK INTEGRATION — cv-edge-sdk v0.1.0 @ ba592bc]` — 6 Ràng buộc API thực tế từ P1/P2
Kiểm toán trực tiếp mã nguồn `cv-edge-sdk v0.1.0` (`ba592bca457641d4506b2970bba999a5e4f8d105`) ghi nhận 6 điểm bắt buộc tuân thủ:
1. **`TensorRunner.infer(batch: np.ndarray) -> np.ndarray` chỉ nhận đơn đầu vào / đơn đầu ra:** Phù hợp trực tiếp cho `SigLIP 2` vision/text encoder và `SAM 2.1` vision encoder; các model đa đầu vào (`Grounding DINO`, `SAM 2.1` prompt+memory decoder) dùng `MultiTensorRunner` của P3 nhưng tái sử dụng `get_trt_logger()` (singleton tránh GC UAF), `read_sidecar_meta()`, `sha256_file()`, và `AppError` từ SDK.
2. **`VectorGallery` hỗ trợ mọi `dim` & Cosine chuẩn khi `part_vis=(1.0, 1.0)`:** Trong `cv_edge_sdk.reid.pooling.part_aware_cosine_sim`, khi `part_vis_q=(1.0, 1.0)` và `part_vis_p=(1.0, 1.0)` (`>= occ_threshold=0.40`), hàm trả về chính xác full L2-normalized `dot(q, p)` cho bất kỳ số chiều nào (bao gồm `dim=768` của `SigLIP 2`) mà vẫn tận dụng được tăng tốc SIMD của `cv_edge_sdk_rs`.
3. **`SQLiteWalConnection` dùng `isolation_level=None` (autocommit):** Mọi ghi nhiều bảng (`tracks`, `observations`, `events`) phải bọc trong `with db.transaction():` thay vì gọi `conn.commit()` rời rạc.
4. **`LiveFrameHub.snapshot()` trả `(seq, None)` trước lần `publish()` đầu tiên:** Endpoint API/UI ở `M6` phải kiểm tra `payload is None` và trả dict mặc định thay vì giả định luôn có `jpeg_b64`.
5. **CI `uv` + `maturin` + `.sdk-src`:** Checkout `cv-edge-sdk @ ba592bca457641d4506b2970bba999a5e4f8d105` vào `.sdk-src/`, thêm `.sdk-src` vào `.gitignore` và Ruff `extend-exclude`, và build wheel Rust bằng `uvx --from 'maturin>=1.7,<2.0' maturin build --release -m .sdk-src/crates/cv-edge-sdk-rs/Cargo.toml ...` (kèm `$HOME/.cargo/bin` trong `PATH`).
6. **Không đặt worktree hay `.venv --extra gpu` trên `/tmp` (`tmpfs`):** Đặt cùng filesystem `/dev/sdd` với `~/.cache/uv` để tránh `ENOSPC` khi kéo `torch-cu128`.

---

## 2. Post-Execution Incidents (Từ `M1` trở đi)

- **2026-12-14 [WARNING] `SQLiteWalConnection.transaction()` kết hợp `executescript()` gây `sqlite3.OperationalError: cannot commit - no transaction is active`:** Khi khởi tạo DDL trong `SemanticVideoIndex.__init__`, bọc `self._db.executescript(_DDL_SCRIPT)` bên trong `with self._db.transaction():` đã lỗi lúc thoát context vì `sqlite3.Connection.executescript()` tự động phát `COMMIT` ngầm trước khi chạy script, đóng mất `BEGIN IMMEDIATE` của `transaction()`. **Phòng ngừa:** Chỉ gọi `executescript()` ngoài `transaction()` (chỉ dưới `self._lock`), còn `with self._db.transaction():` chỉ dùng cho các lệnh `execute()` / `executemany()`.
- **2026-12-14 [SUCCESS] Hoàn tất `M1` (`157fa9c`) — Guardrails, SDK Bridge & Core Contracts:** `./ops/verify.sh` PASS trong `4.06s` (`38` files formatted, `ruff` + `TID251` 0 errors, `mypy --strict` 15 files 0 issues, `26 passed`), `VectorGallery(dim=768)` Rust vs Python parity `max_abs_diff = 2.65e-08` (`9.87×` ở `N=1k`, `6.73×` ở `N=10k`), `HotPathPipeline` synthetic MP4 `620.61 FPS` (`tracker=rust`), và `SQLiteWalConnection` `6×50` stress `300/300` rows (`43.09 ms`). Post-M1 Adversarial Audit PASS (`0` Critical, `0` Major, `6` Minor đã vá dứt điểm).
- **2026-12-14 [WARNING] 3 bẫy thực tế khi chạy `LVIS v1.0` & `transformers 5.27.1` trong `M2`:** (1) `lvis_v1_val.json` không điền trường `pos_category_ids` trên mỗi object `image` (dẫn đến lượt benchmark đầu thiếu toàn bộ lớp dương tính, `AP=0.0048`) -> bắt buộc tổng hợp `pos_category_ids` từ `annotations`; (2) `Owlv2Processor` ở `transformers 5.27.1` đã xóa `post_process_object_detection` nên truyền `self._processor.post_process_object_detection` làm đối số mặc định cho `getattr()` gây `AttributeError` ngay -> phải dùng `getattr(..., ..., None)`; (3) `huggingface_hub` thử kết nối mạng trước rồi retry `1+2+4+8+16s` khi offline/IPv6 lỗi (`[Errno 99]`) -> luôn thử `from_pretrained(..., local_files_only=True)` trước rồi mới fallback tải mạng.
- **2026-12-14 [SUCCESS] Hoàn tất `M2` (`7ca2413`) — Open-Vocab Grounding & `SigLIP 2` trên RTX 5060:** `./ops/verify.sh` CPU CI PASS (`3.30s`, `47` formatted, `mypy --strict` 21 files, `32 passed`); trên `RTX 5060 8151 MiB` (`BF16`, `100` ảnh LVIS minival `COCO val2017`, `269` lớp, mean `20.15` prompts/ảnh): `OWLv2-base` đạt `AP=0.5410` (`142.94 ms/frame`, `751.3 MiB` Torch), `Grounding-DINO-Tiny` đạt `AP=0.4823` (`484.44 ms/frame`, `2074.5 MiB` Torch), `SigLIP 2 ViT-B/16` (`BF16 autocast`) + `VectorGallery` Rust SIMD đạt `Recall@1=0.7500` / `Recall@5=0.8889` (`2.237 ms/crop`, Rust `10.26×` speedup, `0.3123 ms/query`, `max_abs_diff=2.86e-08`). PR `#2` đã qua review đối kháng (`0` Critical, `4` Major, `6` Minor — toàn bộ đã vá ở `7ca2413`).
- **2026-12-14 [RESEARCH] `Sam2VideoProcessor.add_inputs_to_inference_session` ghi đè `obj_with_new_inputs` (`processing_sam2_video.py:734`):** Gọi `add_inputs_to_inference_session` theo vòng lặp từng đối tượng sẽ ghi đè `inference_session.obj_with_new_inputs = obj_ids`, làm rơi prompt của các đối tượng trước đó trên cùng frame. Phải gộp batch `box_ids` và `pt_ids` rồi gán lại `session.obj_with_new_inputs = list(obj_ids)` nếu cần truyền cả box lẫn point prompt.
- **2026-12-14 [RESEARCH] Rò rỉ VRAM không giới hạn trong `Sam2VideoInferenceSession` khi stream dài:** Nếu không dọn `session.processed_frames` cùng `output_dict_per_obj`, `frames_tracked_per_obj`, `point_inputs_per_obj` và `mask_inputs_per_obj`, luồng `1,800` frames tích lũy memory bank làm phình VRAM; `_evict_session_frames` với `BoundedMemoryBankPolicy` (`1` pinned + `6` recent, `max_total_entries=8`) giữ ổn định `7` memory slots và `434.3 -> 432.3 MiB` Torch peak suốt `1,800` frames.
- **2026-12-14 [SUCCESS] Hoàn tất `M3` (`b6942a0`) — `SAM 2.1 Hiera-Tiny` Video Mask Tracking trên RTX 5060:** `./ops/verify.sh` CPU CI PASS (`2.80s`, `51` formatted, `mypy --strict` `22` files, `35 passed`); trên `RTX 5060 8151 MiB`: `DAVIS-2017 val` (`30` seqs, `61` objs, `1,999` frames, eval `1..T-2`) đạt `J=0.7931`, `F=0.8736`, `J&F=0.8333`, `5.64 FPS`, `533.3 MiB` Torch / `1079 MiB` NVML; `1,800`-frame streaming soak đạt `11.02 FPS`, `438.8 MiB` peak (`432.3 MiB` @ frame `1799`) Torch / `1340 MiB` NVML, giữ nguyên `7` slots; `SA-V`, `Ref-YouTube-VOS`, `LVOS v2` giữ `TBD` do chưa có archive trên đĩa.

