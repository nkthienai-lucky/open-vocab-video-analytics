# M4 Design Spec — `SmolVLM2-2.2B` Async Event Verification & Student Distillation

- **Ngày lập:** `2026-12-14`
- **Trạng thái:** `Approved (Adversarial Spec Audited — 3 Critical, 4 Major, 4 Minor Resolved)`
- **Phạm vi Milestone:** `M4` — Triển khai Tier 3 Async Small VLM **`HuggingFaceTB/SmolVLM2-2.2B-Instruct`** (`Apache-2.0`, `4-bit NF4`), worker nền `AsyncVlmWorker`, lưu vết `vlm_verifications` trong `SemanticVideoIndex`, mô hình `DistilledEventStudent` + `DistillationTrainer` (CPU-only zero-VRAM), và benchmark ablation 3 nhánh trên dữ liệu thật (`DAVIS-2017 val`, `30` chuỗi) cùng `RTX 5060 8151 MiB` (`sm_120`).

---

## 1. Dependencies, License/Privacy Gates & Import Boundaries

### 1.1. Dependencies (`pyproject.toml`)
- Bổ sung vào `[project.optional-dependencies] gpu`:
  - `"bitsandbytes>=0.45.3"` (`4-bit NF4` double-quant cho `SmolVLM2-2.2B-Instruct`).
  - `"num2words>=0.5.14"` (bắt buộc bởi `SmolVLM2` `AutoProcessor`).
- Thêm `"bitsandbytes"` và `"bitsandbytes.*"` vào `[[tool.mypy.overrides]]` (`ignore_missing_imports = true`) để `mypy --strict` chạy sạch trên môi trường CPU CI không cài GPU extras.
- Chạy `uv lock` để cập nhật `uv.lock`, thử trên `--extra gpu` rồi khôi phục `--extra cpu` cho CI.

### 1.2. Import Boundaries (`Layer 2`)
- `pyproject.toml`: thêm `"src/ov_analytics/adapters/smolvlm2.py" = ["TID251"]` vào `[tool.ruff.lint.per-file-ignores]`.
- `tests/unit/test_import_boundaries.py`: thêm `"src/ov_analytics/adapters/smolvlm2.py"` vào `ML_ALLOWED_FILES` (mọi import `torch`, `transformers`, `PIL`, `bitsandbytes` chỉ nằm bên trong hàm/method của adapter).
- `AsyncVlmWorker`, `DistilledEventStudent`, `DistillationTrainer`, và `eval/bench_m4_vlm_distillation.py` không import trực tiếp module ML nặng hay `pynvml`.

### 1.3. License Gate (`CV_VLM_001`) & Privacy Gate (`CV_VLM_004`)
- Validate kiểu dữ liệu tường minh (`isinstance(allow_non_commercial_teacher, bool)`, `privacy_mode in ("strict", "relaxed")`) ngay trong `SmolVLM2Adapter.__init__`.
- **Non-Commercial Teacher Gate (`allow_non_commercial_teacher: bool = False`):**
  - Model mặc định: `HuggingFaceTB/SmolVLM2-2.2B-Instruct` (`Apache-2.0`).
  - Từ chối các model phi thương mại (`qwen2.5-vl`, `qwen2-vl`, `internvl`, `minicpm-v`, ...) bằng `ov_error("CV_VLM_001", ...)` khi `allow_non_commercial_teacher=False`.
- **Privacy Gate (`privacy_mode: Literal["strict", "relaxed"] = "strict"`):**
  - Cho phép HuggingFace Hub repo ID hoặc đường dẫn thư mục local (`Path(...).exists()`).
  - Nếu `privacy_mode == "strict"` và nhận endpoint/URL/API cloud (`http://`, `https://`, `api.openai`, `anthropic`, `generativelanguage`, `vertex`, `bedrock`, `use_remote_api=True`), ném `ov_error("CV_VLM_004", ...)`.

---

## 2. `SmolVLM2Adapter` (`src/ov_analytics/adapters/smolvlm2.py`)

- Tuân thủ giao thức `BaseVideoVlm`:
  `verify_event(event_id: str, frames_bgr: Sequence[np.ndarray], question: str) -> VlmVerificationOutput`.
- **Cấu hình mặc định (`RTX 5060 8GB`):**
  - `model_id = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"`
  - `estimated_vram_mb = 2200` (hiệu chỉnh từ peak VRAM thực đo `1545.5–1588.5 MiB` trên RTX 5060 cho cấu hình `4-bit NF4`, `do_image_splitting=False`, `4` frames; ghi rõ `VramBudgetConfig.vlm_tier_mb = 3500` giữ nguyên làm ngân sách tối đa khi cần chạy nhiều frame hơn). Trong soak benchmark, thiết lập `governor_soak_ceiling_mb = 3500` để kiểm chứng bắt buộc cơ chế shed `"mask"` (`1600 + 2200 = 3800 > 3500`).
  - `quantization = "nf4_4bit"` (`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)` trên CUDA; trên CPU dùng `dtype=torch.float32` không `bitsandbytes`).
  - `max_frames = 8`, `max_image_size = 384`, `max_new_tokens = 192`.
- **Điều phối `VramBudgetGovernor` & Thread Safety:**
  - Dùng `self._model_lock = threading.RLock()` bảo vệ `load()`/`unload()`/`verify_event()`.
  - Đăng ký `self.unload` trên `governor` ở tier `"vlm"` (`key=f"SmolVLM2Adapter:{id(self)}"`); `unload()` idempotent, giải phóng `_model`/`_processor`, `gc.collect()`, `torch.cuda.empty_cache()`.
  - `load()` **chỉ được gọi bên trong** `with governor.acquire_tier("vlm", self.estimated_vram_mb):`. Nếu `"mask"` đang bận (`active_leases > 0`), caller bên ngoài (`AsyncVlmWorker`) chịu trách nhiệm xử lý `CV_VRAM_001` (`retryable=True`) với backoff giới hạn.
  - Bắt `AppError` trước để bảo toàn `CV_VRAM_001` / `CV_VLM_003`; CUDA OOM -> `governor.record_oom_shedding(exc)` + `self.unload()` + `ov_error("CV_VRAM_002", ...)`.
- **Tải model (`transformers 5.27.1`) & Tiền xử lý Multi-Image an toàn:**
  - `load()`: thử `local_files_only=True` trước rồi mới fallback `local_files_only=False`.
  - Dùng `AutoProcessor` và `AutoModelForImageTextToText.from_pretrained(model_id, dtype=target_dtype, quantization_config=..., device_map={"": target_device}, ...)`: **dùng `dtype=` (không dùng `torch_dtype=` đã deprecated)** và **cấm gọi `.to(device)`** sau khi nạp `bitsandbytes` 4-bit với `device_map`.
  - Tiền xử lý `frames_bgr`: validate không rỗng và từng frame là `HxWx3 uint8`; lấy mẫu đều tối đa `max_frames` frames; resize cạnh dài nhất về `<= max_image_size`.
  - Chat template chuẩn multi-image: tạo đúng 1 placeholder cho mỗi frame (`[{"type": "image"} for _ in pil_frames] + [{"type": "text", "text": prompt}]`), truyền `do_image_splitting=False` và `size={"longest_edge": max_image_size}` để tránh `5×` bùng nổ visual tokens (`40` crops cho `8` frames).
  - Di chuyển input tensors sang `target_device`, chỉ ép kiểu `target_dtype` (`bfloat16`) đối với tensor floating-point (`torch.is_floating_point(v)`), giữ nguyên `input_ids`/`attention_mask` dạng nguyên/bool. Sinh bằng `model.generate(**inputs, max_new_tokens=..., do_sample=False)` và cắt `generated_ids[:, prompt_len:]` trước khi `batch_decode`.
- **Strict JSON Parser (`CV_VLM_003`):**
  - Prompt hướng dẫn rõ: `confidence` là mức tin cậy cho quyết định `verified` (khoảng `[0.5, 1.0]`), schema JSON gồm `verified` (bool), `confidence` (float 0..1), `reasoning` (non-empty string), `detected_attributes` (list of strings).
  - Parser tìm object JSON cân bằng ngoặc `{...}` đầu tiên (trong hoặc ngoài ` ```json ` fence), parse `json.loads`, chỉ trích 4 trường hợp lệ (`verified`, `confidence`, `reasoning`, `detected_attributes`, bỏ qua key dư thừa mà LLM 2.2B hay tự thêm thay vì fail bởi `extra="forbid"`), gán `event_id = clean_event_id`, validate qua `VlmVerificationOutput.model_validate(...)`. Mọi lỗi syntax hoặc thiếu/sai kiểu trường bắt buộc ném `ov_error("CV_VLM_003", ...)`.

---

## 3. Lưu trữ `vlm_verifications` & `AsyncVlmWorker`

### 3.1. `SemanticVideoIndex` (`src/ov_analytics/index/semantic_store.py`)
- Bổ sung 3 phương thức thread-safe dưới `self._lock`:
  - `record_vlm_verification(*, output: VlmVerificationOutput, created_ts_ms: int) -> str`: validate `created_ts_ms` (non-bool `int >= 0`), `INSERT OR REPLACE INTO vlm_verifications (...)`.
  - `get_vlm_verification(event_id: str) -> VlmVerificationOutput | None`: validate `isinstance(event_id, str)` & không rỗng; đọc `verified` từ SQLite `INTEGER` (`0`/`1`), kiểm tra `row[1] in (0, 1)` rồi ép `bool(row[1])` tường minh để thỏa `StrictBool` của `VlmVerificationOutput`, và decode `attrs_json` thành `tuple[str, ...]`.
  - `vlm_verification_count() -> int`.

### 3.2. `AsyncVlmWorker` (`src/ov_analytics/pipeline/async_vlm_worker.py`)
- Chữ ký: `AsyncVlmWorker(vlm, index=None, max_queue_size=16, created_ts_fn=..., vram_retry_attempts=2, vram_retry_delay_sec=0.05)`.
- Mặc định `created_ts_fn` dùng `int(time.time() * 1000)` (validate non-bool `int >= 0` mỗi lần ghi DB).
- **Đồng bộ & Shutdown an toàn:**
  - Dùng `self._state_lock` bảo vệ `_running` / `_stopping` cùng `queue.put_nowait`.
  - `submit(event_id, frames_bgr, question) -> Future[VlmVerificationOutput]`:
    - Validate đồng bộ ngay trước khi xếp hàng: nếu chưa `start()` hoặc đang `stop()`, ném `ov_error("CV_VLM_002", "AsyncVlmWorker is not running")`; nếu `event_id` rỗng, `question` rỗng hoặc `frames_bgr` rỗng, ném `ValueError`; nếu queue đầy (`queue.Full`), tăng `dropped_count` và ném `ov_error("CV_VLM_002", ...)`.
    - Nếu worker loop gặp `AppError("CV_VRAM_001")` (`retryable=True`, ví dụ khi `"mask"` đang giữ lease ngắn), thử lại tối đa `vram_retry_attempts` lần với sleep `vram_retry_delay_sec` trước khi fail `Future`.
    - Nếu có `index`: gọi `index.record_vlm_verification(output=out, created_ts_ms=ts)` trước khi hoàn tất `Future`. Caller **bắt buộc** gọi `worker.stop()` xong xuôi rồi mới gọi `index.close()`.
  - `stop(timeout_sec: float = 5.0)`:
    - Đặt `_stopping = True` dưới `_state_lock`, chờ tới `timeout_sec` cho worker xử lý item hiện tại; sau đó rút toàn bộ item chưa bắt đầu còn trong queue và hoàn tất `Future` của chúng bằng `fut.set_exception(ov_error("CV_VLM_002", "AsyncVlmWorker stopped before task started"))` để không caller nào bị treo vô hạn.
- Thống kê thread-safe (`submitted_count`, `completed_count`, `failed_count`, `dropped_count`, `mean_latency_ms` đo thời gian `verify_event` + ghi DB của các task chạy thực tế, `pending_count`).

---

## 4. `DistilledEventStudent` & `DistillationTrainer` (`src/ov_analytics/pipeline/distillation.py`)

- **Vector đặc trưng cố định (`dim = 6`, bất biến theo `D = 768`):**
  - Đầu vào cho mỗi clip event: `frame_embs: (T, D)` (non-empty `T >= 1`, `ndim == 2`, mỗi hàng được L2-normalize an toàn trong helper) và `query_emb: (D,)` (L2-normalize an toàn) cùng `(logit_scale, logit_bias)` **đọc từ `encoder.logit_scale` / `encoder.logit_bias` sau khi encoder đã nạp weights** (không dùng giá trị hardcoded cũ).
  - Tính `sims = frame_embs @ query_emb` (`(T,)`), suy ra 6 đặc trưng theo thứ tự cố định:
    1. `mean_sim = float(np.mean(sims))`
    2. `max_sim = float(np.max(sims))`
    3. `min_sim = float(np.min(sims))`
    4. `std_sim = float(np.std(sims))`
    5. `calibrated_mean = calibrated_sigmoid_score(mean_sim, logit_scale, logit_bias)`
    6. `calibrated_max = calibrated_sigmoid_score(max_sim, logit_scale, logit_bias)`
  - Chuẩn hóa Z-score $\tilde{x} = (x - \mu) / \sigma$ fit trên tập train với chặn chia `0`: `sigma = np.where(sigma < 1e-8, 1.0, sigma)`.
- **Ánh xạ Soft Target nhất quán & Mục tiêu Knowledge Distillation:**
  - Quy đổi đầu ra Teacher (`VlmVerificationOutput`) sang xác suất dương tính đơn điệu:
    - Nếu `verified=True`: $p_{\text{teacher}} = 0.5 + 0.5 \cdot \operatorname{clip}(\text{confidence}, 0.0, 1.0)$ (nằm trong `[0.5, 1.0]`).
    - Nếu `verified=False`: $p_{\text{teacher}} = 0.5 - 0.5 \cdot \operatorname{clip}(\text{confidence}, 0.0, 1.0)$ (nằm trong `[0.0, 0.5]`).
    - Kẹp an toàn $y_i = \operatorname{clip}(p_{\text{teacher}}, 10^{-4}, 1 - 10^{-4})$.
  - Hàm mục tiêu ổn định số học với temperature $T > 0$ ($z_i = (w^\top \tilde{x}_i + b) / T$):
    $$\mathcal{L}(w, b) = \frac{1}{N}\sum_{i=1}^N \left[\operatorname{logaddexp}(0, z_i) - y_i z_i\right] + \frac{\lambda}{2}\|w\|_2^2$$
  - Tối ưu bằng `scipy.optimize.minimize(..., method="L-BFGS-B")`; nếu tập train chỉ có 1 lớp soft target (`min(y) >= 0.5` hoặc `max(y) <= 0.5`) hoặc `not res.success`, vẫn xuất mô hình hợp lệ có `weights`, `bias` hữu hạn cùng log cảnh báo.
  - **Threshold Tuning không rò rỉ GT:** Sweep ngưỡng `[0.25..0.85]` theo bước `0.025` tối ưu **`Event F1` so với `teacher.verified`** trên tập train (100% pseudo-label KD, zero GT leakage). Lưu `weights`, `bias`, `feature_mean`, `feature_std`, `threshold`, `logit_scale`, `logit_bias`, `temperature` ở JSON độ chính xác `float64` (`save` / `load`, parity `<= 1e-6`).
- **`compute_event_metrics(y_true: Sequence[bool], y_pred: Sequence[bool]) -> EventEvalMetrics`:**
  - Trả về `tp, fp, tn, fn`, `precision` (`1.0` nếu `tp+fp==0 and tp+fn==0` else `tp/(tp+fp)` nếu `tp+fp>0` else `0.0`), `recall` (`1.0` nếu `tp+fn==0` else `tp/(tp+fn)`), `event_f1` (`1.0` nếu `tp==fp==fn==0` else `2*tp/(2*tp+fp+fn)`), `false_alarm_rate` (`fp/(fp+tn)` nếu `fp+tn>0` else `0.0`).
- Re-export `SmolVLM2Adapter` trong `src/ov_analytics/adapters/__init__.py`; re-export `AsyncVlmWorker`, `DistilledEventStudent`, `DistillationSample`, `DistillationTrainer`, `EventEvalMetrics`, `compute_event_metrics` trong `src/ov_analytics/pipeline/__init__.py`.

---

## 5. Benchmark Ablation Thực tế trên RTX 5060 (`eval/bench_m4_vlm_distillation.py`)

- **Dữ liệu `DAVIS-2017 val` (`30` chuỗi thật -> `15` train / `15` held-out eval, chia cố định theo chỉ số chẵn/lẻ sau sort):**
  - Đủ 30 chuỗi trong `val.txt`: `bike-packing`, `blackswan`, `bmx-trees`, `breakdance`, `camel`, `car-roundabout`, `car-shadow`, `cows`, `dance-twirl`, `dog`, `dogs-jump`, `drift-chicane`, `drift-straight`, `goat`, `gold-fish`, `horsejump-high`, `india`, `judo`, `kite-surf`, `lab-coat`, `libby`, `loading`, `mbike-trick`, `motocross-jump`, `paragliding-launch`, `parkour`, `pigs`, `scooter-black`, `shooting`, `soapbox`.
  - **Chống rò rỉ lớp ở Hard Negatives (Disjoint Super-Groups):** Phân toàn bộ 30 chuỗi vào các nhóm ngữ nghĩa loại trừ lẫn nhau (`canines`, `four_wheel_cars`, `two_wheelers`, `equestrian_livestock`, `aquatic_birds_fish`, `water_air_sports`, `human_dance_acrobatics`, `human_misc_work`). Mỗi chuỗi tạo:
    - **1 truy vấn Dương tính (`gt=True`):** mô tả đúng cảnh/đối tượng chuỗi đó.
    - **2 truy vấn Âm tính khó (`gt=False`):** lấy từ **nhóm siêu loại trừ khác** (ví dụ không bao giờ lấy `"dog"` làm âm tính cho `dogs-jump` hay `libby`, không lấy `"car"` cho `drift-chicane`, không lấy `"bicycle/motorcycle"` cho `bike-packing`/`bmx-trees`/`scooter-black`).
  - Dùng `event_id` duy nhất `f"{split}:{seq}:q{qidx}"` để không ghi đè khóa chính `vlm_verifications`.
- **Ablation 3 nhánh trên `45` eval clips độc lập:**
  1. `Baseline (SigLIP 2 Threshold Only)` (ngưỡng tune trên train split vs GT hoặc calibrate).
  2. `Async SmolVLM2-2.2B-Instruct (4-bit NF4)` qua `AsyncVlmWorker` + SQLite `SemanticVideoIndex` (sau đó mới gọi `worker.stop()` rồi `index.close()`).
  3. `Distilled Student Classifier (Teacher: SmolVLM2)` học thuần từ đặc trưng `SigLIP 2` + soft pseudo-labels của `SmolVLM2` trên `45` train clips.
- **3-Tier `VramBudgetGovernor` Burst Transition Soak:**
  - Kích hoạt `Sam2VideoTrackerAdapter` (`"mask"`, `1600 MiB`) -> kích hoạt `SmolVLM2Adapter` (`"vlm"`, `2200 MiB`) với `governor_soak_ceiling_mb = 3500`: xác nhận `1600 + 2200 > 3500` ép governor **shed `"mask"` về `0`**, hoàn tất dưới **`6656 MiB` NVML**, zero `CUDA OOM`.
- Lưu JSON artifact vào `docs/benchmarks/m4_vlm_distillation_benchmark.json` và ghi vào `STATUS.md` §2.5.
