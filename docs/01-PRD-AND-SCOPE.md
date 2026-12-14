# 01 — Product Requirements & Scope (`open-vocab-video-analytics`)

- **Ngày lập:** `2026-12-14`
- **Trạng thái:** `M0 Baseline Approved (Phương án A — 3-Tier Fast-Slow Cascade)`
- **Repository:** `open-vocab-video-analytics` (`MIT` License)
- **Nền tảng phụ thuộc:** `cv-edge-sdk v0.1.0` (`ba592bca457641d4506b2970bba999a5e4f8d105`)

---

## 1. Bối cảnh & Bài toán

Các hệ thống CV truyền thống (như bộ detector đóng kín ở **Project 1** và **Project 2**) chỉ nhận diện được tập nhãn cố định (`0..5`). Khi triển khai thực tế ở Smart City, bán lẻ, kho bãi hay an toàn lao động, người vận hành cần đặt câu hỏi mở bằng ngôn ngữ tự nhiên:
- *"Tìm người mặc áo phản quang đang đi vào khu vực xe nâng lúc 14:00–14:15"*
- *"Khoanh vùng mặt nạ chính xác chiếc vali màu đỏ bị bỏ quên từ frame 120 đến hết clip"*
- *"Xác minh xem đối tượng có hành vi trèo rào thật hay chỉ đi ngang qua hàng rào"*

**`open-vocab-video-analytics` (Project 3)** giải quyết 3 bài toán này trên **1 GPU consumer RTX 5060 (`8151 MiB` VRAM, `sm_120`)** mà vẫn đảm bảo:
1. Tận dụng tối đa hạ tầng đã kiểm chứng của `cv-edge-sdk v0.1.0` (`NVDEC`, `MotionGate`, `UnifiedTracker`, `VectorGallery` Rust SIMD, `ErrorRegistry`, `StructuredLogger`, `SQLiteWalConnection`, `LiveFrameHub`).
2. Không làm sập VRAM (`OOM`) khi phối hợp Open-Vocab Grounding + Vision-Language Embedding + SAM 2.1 Mask Tracking + Small VLM.
3. Giữ 100% chuỗi model mặc định dưới giấy phép **`Apache-2.0` / `MIT`** (thương mại hóa sạch, zero `ultralytics` AGPL-3.0).

---

## 2. Ba Luồng Người dùng Cốt lõi (Core Workflows)

1. **Workflow 1 — Natural-Language Video Indexing & Retrieval (Hot Path):**
   - Video từ `MediaMTX` RTSP/file qua `MotionGate` -> Open-Vocab Grounder chạy theo keyframe -> `UnifiedTracker` giữ ID ổn định qua các frame trung gian -> `SigLIP 2 ViT-B/16` mã hóa crop thành vector `768-dim` lưu vào `VectorGallery` (Rust SIMD) + `SQLiteWalConnection`.
   - Người dùng gửi truy vấn văn bản -> mã hóa câu truy vấn qua `SigLIP 2` text encoder -> tìm kiếm cosine trên `VectorGallery` + chuẩn hóa sigmoid -> trả về `(track_id, cam_id, t_start_ms, t_end_ms, bbox, calibrated_score)`.
2. **Workflow 2 — Open-Vocab Grounding & Referring Mask Tracking (On-Demand Tier 2):**
   - Từ prompt văn bản/box/điểm (hoặc kết quả Tier 1), kích hoạt **`SAM 2.1 Hiera-Tiny`** trong ngân sách `VramBudgetGovernor` để bám mặt nạ (`MaskRLE`) xuyên suốt chuỗi video dài qua **`BoundedMemoryBankPolicy`**.
3. **Workflow 3 — Async Semantic Event Verification & Distillation (Tier 3):**
   - Các sự kiện mơ hồ (high false-alarm risk hoặc tương tác phức tạp) được đưa vào hàng đợi bất đồng bộ cho **`SmolVLM2-2.2B-Instruct`** (`4-bit NF4`) kiểm chứng bằng JSON schema nghiêm ngặt (`EventRuleResult` / `VlmVerificationOutput`), đồng thời tạo nhãn giả có độ tin cậy cao để distill sang bộ phân loại nhẹ (`Student Classifier`).

---

## 3. Goals, Non-Goals & Anti-Goals

### Goals
1. **3-Tier Fast-Slow Cascade điều phối bởi `VramBudgetGovernor`:** Giữ trạng thái nền (`HOT_ONLY`) quanh `1.8–2.2 GB` và trần cứng toàn hệ thống `<= 6656 MiB` trên `RTX 5060 8151 MiB`.
2. **Tái sử dụng `cv-edge-sdk v0.1.0` không tái phát minh bánh xe:** Dùng nguyên bộ `ingest`, `tracking`, `reid.VectorGallery`, `observability`, `runtime`, `export.precision_gate`.
3. **Đo lường định lượng minh bạch:** Đánh giá chuẩn trên `LVIS v1.0`, `SA-V`, `Ref-YouTube-VOS`, `LVOS v2` kèm Ablation Study cho VLM verification & distillation.
4. **Sạch bản quyền & bảo mật:** Repo `MIT`, model mặc định `Apache-2.0`, `PRIVACY_MODE=strict` chặn gọi Cloud VLM trái phép (`CV_VLM_004`).

### Non-Goals
- **Không tự xây Monolith VMS:** Dùng `MediaMTX` làm Media Plane (`ADR-004` từ Roadmap).
- **Không đóng gói lại SDK chung:** Các cải tiến lõi chỉ đưa vào `cv-edge-sdk` nếu thỏa Rule of Three; `open-vocab-video-analytics` chỉ giữ logic đặc thù Open-Vocab / Mask / VLM.
- **Không triển khai Multi-Camera 3D BEV:** Thuộc **Project 4 (`bev-3d-perception`)**.
- **Không fine-tune lại nền tảng VLM quy mô lớn (> 7B) trên GPU 8GB:** Chỉ dùng `SmolVLM2-2.2B` (4-bit) inference & distillation sang student nhỏ.

### Anti-Goals (Thất bại dù kỹ thuật có chạy)
- Chạy hết mọi frame qua VLM hoặc Grounding DINO khiến tốc độ tụt còn `1–2 FPS` hoặc nổ CUDA OOM trên `RTX 5060`.
- Để `Qwen2.5-VL-3B` (Qwen Research License) hoặc `ultralytics` (AGPL-3.0) lọt vào đường dẫn runtime mặc định.
- Lưu trữ unbounded memory bank trong `SAM 2.1` làm tràn VRAM trên video `LVOS v2` dài hơn 1 phút.

---

## 4. Target KPIs (Chỉ tiêu Mục tiêu — Không phải số đo thực tế)

> Lưu ý: Mọi số bên dưới là **ngưỡng mục tiêu thiết kế (Target Gates)** để nghiệm thu từng milestone; số đo thực nghiệm thật sau khi chạy sẽ được ghi riêng vào [`STATUS.md`](../STATUS.md).

| Hạng mục | Chỉ số KPI | Ngưỡng mục tiêu (Target Gate) | Milestone nghiệm thu |
|---|---|---|---|
| **Static & Parity Guardrails** | `ruff + TID251 + mypy --strict + pytest` + `VectorGallery` `dim=768` parity | `100% PASS`, `max_abs_diff <= 1e-6`, `./ops/verify.sh < 30s` | `M1` |
| **VRAM An toàn trên RTX 5060** | Peak GPU Memory (3-Tier Soak) / `8151 MiB` | `<= 6656 MiB` (`<= 6.5 GiB`), `0` unhandled CUDA OOM | `M1–M5` |
| **Open-Vocab Grounding (`LVIS v1.0`)** | `AP` / `APr` (minival) | Đánh giá baseline thực đo & cải thiện keyframe gating | `M2` |
| **Text-to-Video Retrieval (`SigLIP 2`)** | `VectorGallery` Rust SIMD query latency (`N=10,000`, `dim=768`) | `< 5 ms` / query, speedup `>= 5×` vs pure Python | `M2` |
| **Video Mask Tracking (`SAM 2.1`)** | `J&F` trên `SA-V`, `Ref-YouTube-VOS`, `LVOS v2` | Không OOM trên video `>= 1,800` frames; cân bằng `J&F` vs `max_total_entries` | `M3` |
| **VLM & Distillation** | Event `F1` & False Alarm Reduction | VLM giảm false alarm so với heuristic; Student giữ `>= 90%` F1 với latency `< 10 ms` | `M4` |
| **E2E MediaMTX Edge Stream** | Sustained Hot-Path FPS (`720p/1080p`, keyframe-gated) | `>= 20 FPS` sustained trên `RTX 5060` | `M5–M6` |

---

## 5. Lộ trình Milestone (`M0–M6`)

- **M0:** Scope, Foundation Docs, Issue Triage (`0` open), Audited M1 Design Spec, Public GitHub repo + Branch Protection.
- **M1:** Guardrails First (`L6+L2+L7`), `OV_ERROR_REGISTRY`, Strict Schemas, `VramBudgetGovernor`, `SemanticVideoIndex` (`VectorGallery` + `SQLiteWalConnection`), `HotPathPipeline`, `MaskRLE` + `J&F` + `BoundedMemoryBankPolicy`.
- **M2:** Tier 1 Real Models (`Grounding-DINO-Tiny` / `OWLv2` + `SigLIP 2 ViT-B/16`), benchmark `LVIS v1.0` & retrieval.
- **M3:** Tier 2 Real Model (`SAM 2.1 Hiera-Tiny`) + `BoundedMemoryBankPolicy`, benchmark `SA-V`, `Ref-YouTube-VOS`, `LVOS v2`.
- **M4:** Tier 3 Real Model (`SmolVLM2-2.2B-Instruct` 4-bit NF4) async verification + Student Distillation & Ablation.
- **M5:** RTX 5060 `sm_120` TensorRT / ONNX optimization, Multi-Tensor Runner, Precision Gate `CV_MODEL_004`, 3-Tier VRAM soak.
- **M6:** FastAPI Query/Ingest Service, `LiveFrameHub`, `MediaMTX` E2E integration, Final Post-Milestone Audit.
