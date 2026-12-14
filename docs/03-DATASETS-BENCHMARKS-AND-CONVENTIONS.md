# 03 — Datasets, Benchmarks, License & Error Conventions (`open-vocab-video-analytics`)

- **Tham chiếu chuẩn:** [`AI-Engineer-CV-Roadmap/CONVENTIONS.md`](https://github.com/nkthienai-lucky/AI-Engineer-CV-Roadmap/blob/main/CONVENTIONS.md) & [`cv-edge-sdk/docs/03-ERROR-REGISTRY-AND-CONVENTIONS.md`](https://github.com/nkthienai-lucky/cv-edge-sdk/blob/main/docs/03-ERROR-REGISTRY-AND-CONVENTIONS.md)

---

## 1. Datasets & Evaluation Metrics

| Dataset | Nhiệm vụ đánh giá | License / Điều khoản | Metric chính | Milestone |
|---|---|---|---|---|
| **LVIS v1.0** (minival) | Open-Vocabulary Detection & Long-tail Grounding (`1,203` classes: rare / common / frequent) | `CC BY 4.0` (annotations) + COCO image terms | `AP`, `APr`, `APc`, `APf`, latency (ms), VRAM (MiB) | `M2` |
| **SA-V** (val) | Class-agnostic Video Object Segmentation (`SAM 2.1`) | `CC BY 4.0` (Meta SA-V) | $\mathcal{J}$, $\mathcal{F}$, $\mathcal{J}\&\mathcal{F}$, FPS, Peak VRAM | `M3` |
| **Ref-YouTube-VOS** (val) | Referring Video Object Segmentation từ truy vấn ngôn ngữ tự nhiên | `CC BY 4.0` / Research terms | $\mathcal{J}$, $\mathcal{F}$, $\mathcal{J}\&\mathcal{F}$ | `M3` |
| **LVOS v2** (val) | Long-Term Video Object Segmentation (chuỗi dài `> 60s`, tái xuất hiện sau che khuất) | `CC BY 4.0` (annotations) / Non-commercial video sources; eval toolkit `BSD-3-Clause` | $\mathcal{J}$, $\mathcal{F}$, $\mathcal{J}\&\mathcal{F}$, **Peak VRAM trên video dài** | `M3` |
| **Synthetic & Curated Event Clips** | Text-to-Video Retrieval & VLM Event Verification / Distillation | Tự tạo / Apache-2.0 | `Recall@1`, `Recall@5`, `Event F1`, `False Alarm Rate` | `M1, M2, M4, M6` |

### Công thức Định nghĩa Metric Phân đoạn ($\mathcal{J}$, $\mathcal{F}$, $\mathcal{J}\&\mathcal{F}$)
- **Jaccard ($\mathcal{J}$):** $\mathcal{J}(P, G) = \frac{|P \cap G|}{|P \cup G|}$ (quy ước `1.0` nếu cả $P$ và $G$ cùng rỗng, `0.0` nếu chỉ một bên rỗng).
- **Contour Accuracy ($\mathcal{F}$):** Độ chính xác biên dựa trên F1-measure giữa đường viền nhị phân của $P$ và $G$ với ngưỡng khoảng cách chuẩn `bound_th = 0.008` theo đường chéo khung hình.
- **Combined ($\mathcal{J}\&\mathcal{F}$):** $\frac{\mathcal{J} + \mathcal{F}}{2}$.

---

## 2. Ranh giới Bản quyền & Quyền riêng tư (License & Privacy Guardrails)

1. **Repository & Code:** Phát hành dưới giấy phép **`MIT`**.
2. **Model mặc định thương mại sạch (`Apache-2.0`):**
   - Tier 1a: `IDEA-Research/grounding-dino-tiny` (`Apache-2.0`) và/hoặc `google/owlv2-base-patch16-ensemble` (`Apache-2.0`).
   - Tier 1b: `google/siglip2-base-patch16-224` (`Apache-2.0`).
   - Tier 2: `facebook/sam2.1-hiera-tiny` (`Apache-2.0`).
   - Tier 3: `HuggingFaceTB/SmolVLM2-2.2B-Instruct` (`Apache-2.0`).
3. **Cấm tuyệt đối (`Layer 2 TID251` + AST test):**
   - `ultralytics` (`AGPL-3.0`): **Cấm 100%** trên toàn bộ `src/`, `tests/`, `eval/`, `ops/`.
   - `cv2.imshow`: **Cấm 100%** (Headless Edge Worker).
   - `openssl-sys`: **Cấm** nếu phát sinh crate Rust (ưu tiên `rustls` hoặc tái dùng trực tiếp `cv_edge_sdk_rs`).
4. **Cách ly Model Phi thương mại (Non-Commercial Teacher Gate):**
   - `Qwen/Qwen2.5-VL-3B-Instruct` dùng **Qwen Research License** (phi thương mại). Hệ thống **từ chối nạp** model phi thương mại ở runtime mặc định (`CV_VLM_001`) trừ khi chạy offline research script với cờ cấu hình tường minh `allow_non_commercial_teacher=True`.
5. **Chốt `PRIVACY_MODE=strict`:**
   - Mặc định mọi suy luận VLM/Grounding/Mask chạy **100% local trên RTX 5060**. Mọi cấu hình chuyển tiếp frame/crop ra Cloud API ngoài biên khi `PRIVACY_MODE=strict` sẽ bị chặn ngay ở biên cấu hình/runtime bằng `CV_VLM_004`.

---

## 3. Danh mục Mã lỗi Mở rộng (`OV_ERROR_REGISTRY`)

`OV_ERROR_REGISTRY` được khởi tạo bằng `DEFAULT_ERROR_REGISTRY.extend(OV_ERROR_META)` từ `cv_edge_sdk.observability.errors` (giữ nguyên toàn bộ **15 mã lỗi lõi** của SDK và bổ sung **14 mã nghiệp vụ Project 3** chuẩn regex `^CV_[A-Z0-9]+_[0-9]{3}$`):

| Code | Severity | Retryable | HTTP | Ý nghĩa trong `open-vocab-video-analytics` |
|---|---|---|---|---|
| `CV_GROUND_001` | `P1` | `False` | `None` | Lỗi nạp Open-Vocab Grounder hoặc tokenize prompt văn bản |
| `CV_GROUND_002` | `P2` | `True` | `503` | Open-Vocab Grounder inference timeout / suy giảm tạm thời |
| `CV_GROUND_003` | `P3` | `False` | `400` | Danh sách prompt rỗng, quá dài hoặc ngưỡng tin cậy không hợp lệ |
| `CV_MASK_001` | `P1` | `False` | `None` | Lỗi khởi tạo `SAM 2.1` hoặc chạy mask/memory decoder |
| `CV_MASK_002` | `P2` | `False` | `400` | Payload `MaskRLE` hỏng hoặc lệch kích thước `(H, W)` |
| `CV_MASK_003` | `P2` | `True` | `None` | `BoundedMemoryBankPolicy` đạt giới hạn slot và thực hiện eviction FIFO |
| `CV_VLM_001` | `P1` | `False` | `None` | Lỗi nạp Small VLM hoặc vi phạm license gate (non-commercial model bị chặn) |
| `CV_VLM_002` | `P2` | `True` | `503` | Hàng đợi Async VLM đầy hoặc quá hạn inference -> kích hoạt shedding |
| `CV_VLM_003` | `P2` | `False` | `None` | Kết quả JSON từ VLM không khớp schema `VlmVerificationOutput` |
| `CV_VLM_004` | `P1` | `False` | `403` | Lời gọi Cloud/External VLM bị chặn bởi `PRIVACY_MODE=strict` |
| `CV_VRAM_001` | `P1` | `True` | `503` | `VramBudgetGovernor` từ chối cấp phát tier (`projected > hard_ceiling_mb`) |
| `CV_VRAM_002` | `P0` | `True` | `503` | Bắt được `CUDA OOM` lúc chạy thật -> kích hoạt emergency shedding về `HOT_ONLY` |
| `CV_QUERY_001` | `P3` | `False` | `400` | Truy vấn ngôn ngữ tự nhiên không hợp lệ (chuỗi rỗng, `t_start > t_end`, `top_k <= 0`) |
| `CV_QUERY_002` | `P1` | `False` | `500` | Lệch số chiều embedding giữa encoder (`SigLIP 2`) và `VectorGallery` |

### Quy chuẩn Logging & Scrubbing
- Toàn bộ service sử dụng `cv_edge_sdk.observability.logging.StructuredLogger` (`rate_limit_sec=10.0` theo `(cam_id, error_code)`).
- Vì `cv_edge_sdk.observability.logging.scrub_secrets` chỉ che URI credentials, `Bearer`/`Basic`, `KGAT_*` và key-value (`HF_TOKEN=...`), Project 3 bổ sung wrapper `scrub_ov_secrets` gọi `scrub_secrets` rồi quét đệ quy thêm pattern `\bhf_[A-Za-z0-9_]+\b` để bảo đảm **không rò rỉ token `hf_*` đứng độc lập** trong thông điệp lỗi hoặc JSON log.
