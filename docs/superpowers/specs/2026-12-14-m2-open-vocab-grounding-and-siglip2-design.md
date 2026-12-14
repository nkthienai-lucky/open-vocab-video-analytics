# M2 Design Spec — Open-Vocab Grounding & `SigLIP 2` Semantic Index

- **Ngày lập:** `2026-12-14`
- **Trạng thái:** `Approved (Adversarial Spec Audited — 3 Critical, 2 Major, 3 Minor Resolved)`
- **Phạm vi Milestone:** `M2` — Triển khai các adapter **100% `Apache-2.0`** cho Tier 1a (`Grounding-DINO-Tiny`, `OWLv2-base`) và Tier 1b (`SigLIP 2 ViT-B/16`, `dim=768`), bộ chấm điểm chuẩn **LVIS v1.0 Federated AP** (`AP`, `APr`, `APc`, `APf`) & **Retrieval `Recall@K`**, và chạy benchmark thực tế trên **RTX 5060 `8151 MiB` VRAM (`sm_120`)** kết hợp `VectorGallery` Rust SIMD (`cv_edge_sdk_rs`).

---

## 1. Dependencies, Lockfile & Layer 2 Import Boundaries

### 1.1. `pyproject.toml` (`--extra gpu` Isolation & `uv.lock`)
- Giữ `--extra cpu` nhẹ và sạch (không kéo `torch`/`transformers` lên GitHub Actions CPU CI).
- Bổ sung vào `[project.optional-dependencies].gpu`:
  - `transformers>=4.49.0,<6.0.0`, `huggingface-hub>=0.28.0`, `safetensors>=0.4.5`, `pillow>=10.4.0`, `accelerate>=1.3.0`, `sentencepiece>=0.2.0` (cùng `torch`, `torchvision`, `nvidia-ml-py`, `onnxruntime-gpu`, `tensorrt-cu12` đã có).
- Bắt buộc chạy `uv lock` và kiểm chứng `uv sync --locked --python 3.12 --extra cpu` (CI runs `--locked`) trước khi kết thúc M2.
- `[tool.mypy.overrides]`: bổ sung `["PIL", "PIL.*", "transformers", "transformers.*", "huggingface_hub", "huggingface_hub.*", "safetensors", "safetensors.*", "accelerate", "accelerate.*", "sentencepiece", "sentencepiece.*"]` với `ignore_missing_imports = true`.

### 1.2. Layer 2 (`TID251` + `test_import_boundaries.py`)
- Cập nhật `[tool.ruff.lint.flake8-tidy-imports.banned-api]` và `HEAVY_ML_MODULES` trong `tests/unit/test_import_boundaries.py` để **cô lập đầy đủ** toàn bộ gói GPU/HF:
  `{"torch", "torchvision", "tensorrt", "transformers", "accelerate", "bitsandbytes", "sam2", "PIL", "huggingface_hub", "safetensors", "sentencepiece"}`.
- Chỉ mở ngoại lệ `TID251` & `ML_ALLOWED_FILES` cho **3 file adapter**:
  - `src/ov_analytics/adapters/grounding_dino.py`
  - `src/ov_analytics/adapters/owlv2.py`
  - `src/ov_analytics/adapters/siglip2.py`
- `test_import_boundaries.py` quét toàn bộ AST để bảo đảm trong 3 file adapter trên, **mọi** import thuộc `HEAVY_ML_MODULES` chỉ nằm bên trong thân hàm/method (`ast.FunctionDef` / `ast.AsyncFunctionDef`), tuyệt đối không nằm ở module scope (kể cả trong `if`/`try`).
- `eval/bench_m2_grounding_siglip2.py` **không** được import `torch` hay `PIL`; Peak VRAM được đo qua `NvmlGpuProbe` và thuộc tính `last_peak_vram_mb` do adapter tự ghi nhận.
- `ultralytics` (`AGPL-3.0`) và `cv2.imshow` tiếp tục bị cấm 100% trên toàn repo.

---

## 2. Evaluation Metrics (`src/ov_analytics/eval_metrics/`)

### 2.1. `src/ov_analytics/eval_metrics/lvis_eval.py`
- Cài đặt chuẩn **LVIS v1.0 Federated AP** bằng NumPy thuần:
  - `LvisCategory(id: int, name: str, frequency: Literal["r", "c", "f"], image_count: int = 0)`
  - `LvisImageInfo(id: int, pos_category_ids: frozenset[int], neg_category_ids: frozenset[int], not_exhaustive_category_ids: frozenset[int])`
  - `LvisAnnotation(image_id: int, category_id: int, bbox_xywh: tuple[float, float, float, float], is_crowd: bool = False, ignore: bool = False)` (quy đổi `[x, y, w, h]` -> `(x, y, x + w, y + h)`, bỏ qua GT có `w <= 0` hoặc `h <= 0`)
  - `LvisPrediction(image_id: int, category_id: int, bbox_xyxy: tuple[float, float, float, float], score: float)`
  - `LvisEvalResult(ap: float, ap_rare: float | None, ap_common: float | None, ap_frequent: float | None, num_evaluated_categories: int, per_category_ap: dict[int, float])`
  - **Quy tắc LVIS v1.0 Federated (`compute_lvis_ap`):**
    1. Trên mỗi ảnh, giữ tối đa `max_dets_per_img = 300` dự đoán có `score` cao nhất toàn cục (xuyên mọi category).
    2. Với từng category `c`: chỉ xét tập ảnh thuộc `pos_category_ids(c) | neg_category_ids(c)`. Mọi dự đoán trên ảnh ngoài tập đó bị bỏ qua.
    3. GT có `ignore=True` hoặc `is_crowd=True` không tính vào `npig` và được ghép sau GT chuẩn (dự đoán khớp GT ignore bị đánh dấu ignored, không phải TP hay FP).
    4. Trên ảnh thuộc `not_exhaustive_category_ids(c)`, mọi dự đoán không ghép được vào GT (kể cả dự đoán thứ 2 trúng GT đã ghép) được bỏ qua (không tính FP).
    5. Tính AP trên `10` ngưỡng IoU `0.50:0.05:0.95` bằng nội suy `101` điểm recall (`np.linspace(0.0, 1.0, 101)`). Nếu `num_evaluated_categories == 0`, trả `ap=0.0` và các bucket `None`; bucket `APr`/`APc`/`APf` phân theo `LvisCategory.frequency` (`"r"`, `"c"`, `"f"`).

### 2.2. `src/ov_analytics/eval_metrics/retrieval_eval.py`
- `compute_recall_at_k(ranked_labels_per_query: Sequence[Sequence[str]], target_labels_per_query: Sequence[str], ks: Sequence[int] = (1, 5)) -> dict[int, float]`:
  - Kiểm tra `len(ranked) == len(targets) > 0`, mọi `k >= 1` (non-bool).

---

## 3. Tier 1a & 1b Adapters (`Apache-2.0`, RTX 5060 `BF16` + `VramBudgetGovernor`)

### 3.1. Cải tiến `VramBudgetGovernor` Hỗ trợ Đa Handler cho `"hot"`
- Cập nhật `VramBudgetGovernor` hỗ trợ nhiều callback theo `key` cho mỗi tier (`register_shed_handler(tier, handler, *, key="default")`, tương thích ngược 100% với lời gọi 2 tham số ở `M1`).
- Mỗi adapter M2 nhận `governor: VramBudgetGovernor | None = None`:
  - Nếu `governor is not None`, đăng ký `self.unload` với `key=f"{self.__class__.__name__}:{id(self)}"` trên `"hot"` và cập nhật `last_peak_vram_mb` mỗi lượt chạy (`torch.cuda.max_memory_allocated() // (1024 * 1024)`).
  - Nếu `governor is None`, xử lý CUDA OOM (`torch.cuda.OutOfMemoryError` hoặc `"out of memory"`) bằng tự gọi `self.unload()`, dọn cache CUDA, và ném `ov_error("CV_VRAM_002", ...)` an toàn không `AttributeError`.
  - Khi chạy tuần tự nhiều model trong benchmark, caller gọi tường minh `adapter.unload()` + `governor.evict_tier("hot")` giữa các model để tách bạch VRAM.

### 3.2. `GroundingDinoAdapter` (`src/ov_analytics/adapters/grounding_dino.py`)
- Mặc định `model_id = "IDEA-Research/grounding-dino-tiny"` (`Apache-2.0`), `dtype = "bf16"` trên CUDA (`fp32` trên CPU).
- Validate `prompts` non-empty (`CV_GROUND_003`) và `score_threshold` hữu hạn trong `[0.0, 1.0]` (`CV_GROUND_003`).
- Chia prompt thành chunk tối đa `max_prompts_per_call = 15` (giới hạn BERT `256` tokens), ghép `"label1 . label2 ."` (lowercase), chạy dưới `torch.inference_mode()` + `torch.autocast("cuda", dtype=torch.bfloat16)` trên CUDA.
- Hỗ trợ an toàn cả `threshold=` lẫn `box_threshold=` trong `post_process_grounded_object_detection`, đọc `result.get("text_labels", result.get("labels", []))`, ánh xạ nhãn về prompt gốc + `prompt_index` toàn cục, **clamp box vào `[0.0, W] × [0.0, H]` trước khi kiểm tra `x2 > x1 and y2 > y1`**, bỏ qua nhãn rỗng/không khớp trước khi khởi tạo `OpenVocabDetection`.

### 3.3. `Owlv2Adapter` (`src/ov_analytics/adapters/owlv2.py`)
- Mặc định `model_id = "google/owlv2-base-patch16-ensemble"` (`Apache-2.0`), `dtype = "bf16"` trên CUDA.
- Validate `prompts` & `score_threshold` (`CV_GROUND_003`), chia chunk `max_prompts_per_call = 15`, truyền `text=[chunk_prompts]` cho `Owlv2Processor`, hậu xử lý qua `post_process_grounded_object_detection(..., threshold=score_threshold, target_sizes=..., text_labels=[chunk_prompts])` (fallback `post_process_object_detection`), clamp box `[0.0, W] × [0.0, H]` và gán `prompt_index` toàn cục.

### 3.4. `Siglip2Encoder` (`src/ov_analytics/adapters/siglip2.py`)
- Mặc định `model_id = "google/siglip2-base-patch16-224"` (`Apache-2.0`, `dim = 768`), `batch_size = 32`, `dtype = "bf16"` trên CUDA.
- `encode_crops(crops_bgr) -> np.ndarray`: trả `(0, 768)` khi rỗng; validate crop không rỗng; ép `pixel_values` sang `bf16` trên CUDA (không ép integer `input_ids`), unwrap `BaseModelOutputWithPooling.pooler_output` nếu `transformers 5.x` không trả trực tiếp `Tensor`, ép `.float().cpu().numpy()` và chuẩn hóa L2 -> `(N, 768)` `float32`.
- `encode_text(texts) -> np.ndarray`: trả `(0, 768)` khi `texts` rỗng (khớp `BaseEmbeddingEncoder` / `SyntheticEmbeddingEncoder`), từ chối chuỗi trắng bằng `CV_QUERY_001`; tokenize với `padding="max_length", max_length=64, truncation=True`.
- Đọc `logit_scale` & `logit_bias` thật từ model (`.detach().float().reshape(()).item()`) sau khi load, và bổ sung `SemanticVideoIndex.set_calibration(logit_scale, logit_bias)` để đồng bộ cấu hình hiệu chuẩn sau lazy-load.

---

## 4. Verification & Real RTX 5060 Benchmark (`eval/bench_m2_grounding_siglip2.py`)

- **CPU CI (`./ops/verify.sh`):** kiểm thử `lvis_eval` (`hypothesis` + `neg_category_ids`, `not_exhaustive_category_ids`, `ignore`/`iscrowd`), `retrieval_eval`, `test_import_boundaries.py` (quét toàn bộ AST module scope + `eval/`), và contract test 3 adapter (`CV_GROUND_003`, `CV_QUERY_001`, OOM/shedding) không tải weights.
- **Real Hardware Benchmark (`RTX 5060 8151 MiB`):**
  1. Tải `lvis_v1_val.json` vào `data/raw/lvis/`, khớp tên file từ `coco_url` với thư mục `/home/ad1/Code/AI-Engineer-CV/smart-traffic-vn/data/raw/coco_val2017/val2017` (`5,000` ảnh hiện có) để lọc đúng **LVIS minival trên `val2017`**, sau đó chọn tập con phân tầng xác định (`seed=42`, `100` ảnh phủ đủ `r`, `c`, `f`).
  2. Trên từng ảnh, đánh giá chunked `<= 15` lớp/lượt cho tập vocabulary ứng viên của ảnh (`pos_category_ids | neg_category_ids | sampled distractors`, ghi rõ số lớp trung bình/ảnh & tổng số chunk trong JSON artifact), chạy lần lượt `Grounding-DINO-Tiny` rồi `unload()` + `evict_tier("hot")`, tiếp theo `OWLv2-base` (`AP`, `APr`, `APc`, `APf`, `ms/frame`, `Peak VRAM MiB`).
  3. Cắt crop GT, đồng bộ `SemanticVideoIndex.set_calibration(encoder.logit_scale, encoder.logit_bias)`, đo `SigLIP 2 ViT-B/16` + `VectorGallery` (`python` vs `rust` SIMD): `Recall@1`, `Recall@5`, `encode_ms`, `gallery_query_ms`, `speedup_x`, `Peak VRAM`.
  4. Xuất JSON ra `docs/benchmarks/m2_grounding_siglip2_benchmark.json` và cập nhật `STATUS.md` Mục `2.2` & `2.3`.
