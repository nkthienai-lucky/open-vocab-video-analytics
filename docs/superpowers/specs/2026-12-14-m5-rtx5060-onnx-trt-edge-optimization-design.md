# M5 Design Spec — RTX 5060 `sm_120` Edge Optimization (`ONNX CUDA` / `TensorRT 10.16 FP16`, `CV_MODEL_004` Precision Gate & `MultiTensorRunner`)

- **Ngày lập:** `2026-12-14`
- **Trạng thái:** `Approved (Adversarial Spec Audited — 4 Critical, 4 Major, 5 Minor Resolved)`
- **Phạm vi Milestone:** `M5` — Tối ưu suy luận biên cho `RTX 5060 8151 MiB` (`Blackwell sm_120`, `TensorRT 10.16.1.11`, `onnxruntime-gpu 1.26.0`, `onnx 1.23.2`): triển khai **`MultiTensorRunner`**, **`PrecisionGate` (`CV_MODEL_004`)**, **`export_siglip2_vision_onnx`** & **`Siglip2EdgeVisionEncoder`**, kiểm chứng parity & tốc độ `PyTorch BF16` vs `ONNX CUDA` vs `TRT 10.16 FP16`, và stress soak `5` chu kỳ `VramBudgetGovernor` 3-Tier dưới `6656 MiB`.

---

## 1. Dependencies, Error Codes & Layer 2 Import Boundaries

- Toàn bộ gói (`onnx==1.23.2`, `onnxruntime`, `onnxruntime-gpu`, `tensorrt-cu12`, `cv-edge-sdk`) đã có sẵn trong `pyproject.toml` / `uv.lock`.
- Dùng `ov_error(...)` cho mọi `AppError` sinh mới tại P3 và truyền `registry=OV_ERROR_REGISTRY` cho các API của `cv-edge-sdk` (`create_tensor_runner`, `build_trt_engine`).
- **Import Boundaries (`Layer 2`):**
  - Thêm `"src/ov_analytics/runtime/multi_tensor_runner.py" = ["TID251"]` vào `pyproject.toml` và `"src/ov_analytics/runtime/multi_tensor_runner.py"` vào `ML_ALLOWED_FILES` trong `tests/unit/test_import_boundaries.py`.
  - Mọi import `tensorrt` hoặc `torch` trong `multi_tensor_runner.py` chỉ đặt bên trong hàm/method (lúc runtime). `onnx` / `onnxruntime` hợp lệ trong `eval/` & `runtime/` (không nằm trong `HEAVY_ML_MODULES`).
  - `precision_gate.py`, `siglip2_edge.py`, và `eval/bench_m5_edge_optimization.py` tuyệt đối không import `torch`, `transformers`, `PIL`, `tensorrt`, hay `pynvml`.

---

## 2. `MultiTensorRunner` (`src/ov_analytics/runtime/multi_tensor_runner.py`)

- **Protocol `BaseMultiTensorRunner`:**
  - `backend_name: str`, `input_names: tuple[str, ...]`, `output_names: tuple[str, ...]`
  - `infer_multi(inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]`
  - `close() -> None`
- **`OnnxMultiTensorRunner`:**
  - Kiểm tra `model_path` & sidecar `.meta.json` (`verify_sha256: bool = True`, `strict_meta: bool = False`) bằng `read_sidecar_meta()` & `sha256_file()` (`CV_MODEL_001` khi thiếu/lệch SHA).
  - Khi `use_cuda=True`, gọi `ort.preload_dlls()` (nếu có) trước `InferenceSession(..., providers=["CUDAExecutionProvider", "CPUExecutionProvider"])`; nếu `require_cuda=True` mà thiếu `CUDAExecutionProvider` -> `ov_error("CV_MODEL_002", ...)`. Gán `self.backend_name = "onnx_cuda"` nếu `CUDAExecutionProvider` hoạt động, ngược lại `"onnx_cpu"`.
  - `infer_multi(inputs)`: kiểm tra `set(inputs.keys()) == set(self.input_names)`, mảng không rỗng và hữu hạn với kiểu float, cast contiguous theo dtype từng input (`float32`, `float16`, `int32`, `int64`, `uint8`, `int8`, `bool`).
- **`TrtMultiTensorRunner`:**
  - Kiểm tra sidecar `.meta.json` (`engine_sha256`, cộng `strict_meta`: khớp `trt_version` major & `sm_capability`). Hỗ trợ tiêm `trt_mod`, `torch_mod`, `trt_logger` cho CPU unit tests; khi `trt_mod` được tiêm mà `trt_logger=None`, fallback `trt_mod.Logger(...)` thay vì gọi `get_trt_logger()`.
  - `infer_multi(inputs)`: kiểm tra `set(inputs.keys()) == set(self.input_names)`, ánh xạ chặt chẽ `engine.get_tensor_dtype(name)` (`FLOAT`, `HALF`, `BF16`, `INT32`, `INT64`, `INT8`, `UINT8`, `BOOL` -> lỗi `CV_MODEL_002` nếu dtype lạ). Ép `np.ascontiguousarray` -> `torch.as_tensor(..., device=device).to(dtype=target_dtype)`, gọi `context.set_input_shape(...)` (kiểm tra != `False`), validate toàn bộ output dims `>= 0`, giữ mọi tensor GPU trong dict cục bộ suốt `execute_async_v3(...)` đến **sau** `stream.synchronize()`, rồi mới trích `cpu().numpy()`. Bảo vệ bởi `self._lock`; lỗi CUDA OOM -> `CV_MODEL_003` / runtime -> `CV_MODEL_002`.
  - `close()`: giải phóng tuần tự `self._context = None; self._engine = None; self._runtime = None`.
- **Factory `create_multi_tensor_runner(model_path, backend, ...)`:** hỗ trợ `"onnx_cpu"`, `"onnx_cuda"`, `"trt_fp16"`, `"trt_int8"`.

---

## 3. `PrecisionGate` (`src/ov_analytics/runtime/precision_gate.py`)

- `@dataclass(frozen=True, slots=True) class EmbeddingParitySummary`: `num_samples`, `embedding_dim`, `mean_cosine_sim`, `min_cosine_sim`, `max_abs_diff`, `mean_abs_diff`.
- `evaluate_embedding_parity(model_name, ref_embs, cand_embs, *, max_cosine_drop=0.005, candidate_backend="trt_fp16", fallback_backend="onnx_cuda") -> tuple[PrecisionGateReport, EmbeddingParitySummary]`:
  - Kiểm tra `math.isfinite(max_cosine_drop) and max_cosine_drop >= 0.0`, shape `(N >= 1, D >= 1)` khớp và 100% hữu hạn, chuẩn `norm > 0` (`CV_MODEL_004`).
  - L2-normalize `float64`, tính `cos_sims = np.clip(np.sum(ref_norm * cand_norm, axis=1), -1.0, 1.0)`, gọi `cv_edge_sdk.export.precision_gate.evaluate_precision_gate(model_name=model_name, fp32_score=1.0, candidate_score=min_cosine_sim, metric_name="min_cosine_sim", max_drop=max_cosine_drop, candidate_backend=candidate_backend, fallback_backend=fallback_backend)`.
- `assert_precision_gate_passed(report)` -> ném `ov_error("CV_MODEL_004", ...)` nếu `not report.passed`.

---

## 4. `export_siglip2_vision_onnx` & `Siglip2EdgeVisionEncoder`

- **`export_siglip2_vision_onnx(onnx_path, *, model_id=DEFAULT_SIGLIP2_MODEL, opset=17, device="cpu", imgsz_hw=(224, 224)) -> Path`** trong `src/ov_analytics/adapters/siglip2.py`:
  - Nạp `AutoModel.from_pretrained(model_id, attn_implementation="eager", local_files_only=...)` (tắt `sdpa` để `dynamo=False` opset 17 xuất đồ thị tương thích 100% `TensorRT 10.16` `OnnxParser`).
  - Wrapper `_Siglip2VisionWrapper` gọi `out = self.model.get_image_features(pixel_values=pixel_values)`, trích `pooled = out if isinstance(out, torch.Tensor) else out.pooler_output` (`BaseModelOutputWithPooling` ở `transformers 5.27.1`), chuẩn hóa `F.normalize(pooled.float(), p=2, dim=-1)`.
  - Xuất ONNX (`input_names=["images"]`, `output_names=["embeddings"]`, `dynamic_axes={"images": {0: "batch"}, "embeddings": {0: "batch"}}`, `opset_version=opset`, `dynamo=False`), gom inline về 1 file bằng `onnx.save_model(..., save_as_external_data=False)` và dọn mọi file `.onnx.data` phát sinh.
  - Ghi sidecar bằng `build_sidecar_meta(precision="fp32", onnx_sha256=sha256_file(onnx_path), param_count=..., imgsz_hw=imgsz_hw, input_name="images", output_names=("embeddings",), input_shapes={"min": (1, 3, *imgsz_hw), "opt": (8, 3, *imgsz_hw), "max": (32, 3, *imgsz_hw)})` và `write_sidecar_meta(...)`.
- **`Siglip2EdgeVisionEncoder`** (`src/ov_analytics/runtime/siglip2_edge.py`):
  - Tuân thủ `BaseEmbeddingEncoder` (`dim`, `encode_crops`, `encode_text` uỷ quyền `text_encoder` tùy chọn hoặc ném `ov_error("CV_MODEL_001", ...)` khi chạy vision-only).
  - Thêm `batch_size: int = 32` chunking (khớp `max_shape[0]=32`), validate non-empty 3-channel (`CV_GROUND_003`), `logit_scale: float = 10.0`, `logit_bias: float = -2.0`.
  - Tiền xử lý pure OpenCV/NumPy (không `PIL`/`torch`): BGR -> RGB, chọn **`cv2.INTER_AREA`** khi thu nhỏ (`h > target_h or w > target_w`) và **`cv2.INTER_LINEAR`** khi phóng lớn (không dùng `cv2.INTER_BILINEAR` không tồn tại!), chuẩn hóa `img.astype(np.float32) / 127.5 - 1.0`, `HWC -> CHW`.
  - Tự thực hiện `read_sidecar_meta()` + `sha256_file()` cho cả ONNX & TRT khi `verify_sha256=True` (do `OnnxTensorRunner` của SDK bỏ qua `verify_sha256`), rồi tạo runner qua `create_tensor_runner(..., registry=OV_ERROR_REGISTRY)`.
  - `unload()` gán `self._runner = None` (gọi `close()` nếu có) + `gc.collect()`, tích hợp `VramBudgetGovernor` tier `"hot"` (`estimated_vram_mb: int = 1200`).

---

## 5. Benchmark Thực tế RTX 5060 `sm_120` & 3-Tier Stress Soak (`eval/bench_m5_edge_optimization.py`)

1. **`SigLIP 2` Vision Export & Build (`224×224`, `max_shape=(32, 3, 224, 224)`):**
   - Xuất `data/models/siglip2_vision.onnx` và biên dịch `data/models/siglip2_vision_fp16.engine` qua `build_trt_engine(..., precision="fp16", min_shape=(1,3,224,224), opt_shape=(8,3,224,224), max_shape=(32,3,224,224), registry=OV_ERROR_REGISTRY)`.
   - Chấm trên `64` frame thật từ `DAVIS-2017 val` (`batch=8`):
     - **(a) Numerical backend parity (`max_cosine_drop=0.005`):** cùng một tensor `pixel_values` chuẩn (tính bằng helper `preprocess_crops_nchw` trên GPU/CPU) chạy qua `PyTorch BF16` vs `ONNX CUDA` vs `TRT 10.16 FP16`, xác nhận `CV_MODEL_004` Precision Gate PASS!
     - **(b) End-to-end preprocessing parity (`max_cosine_drop=0.020`):** `Siglip2Encoder` (`PIL BILINEAR`) vs `Siglip2EdgeVisionEncoder` (`cv2.INTER_AREA` + `ONNX CUDA` / `TRT FP16`), đo FPS, mean latency (ms/frame), peak VRAM (MiB).
2. **`MultiTensorRunner` Real ONNX CUDA vs TRT 10.16 FP16 Parity:**
   - Dùng pure `onnx.helper` + `onnx.numpy_helper` + `numpy` (không `torch`) dựng graph `2`-input / `2`-output tĩnh (`(4, 16)`) có `MatMul + Add + Relu`, build `.engine` qua `build_trt_engine(..., precision="fp16")` (static shapes), chạy `OnnxMultiTensorRunner("onnx_cuda")` vs `TrtMultiTensorRunner("trt_fp16")` và kiểm chứng `max_abs_diff`.
   - Giải phóng sạch các model/runner benchmark trước khi chạy Stress Soak.
3. **3-Tier `VramBudgetGovernor` Stress Soak (`5` chu kỳ đầy đủ):**
   - Dùng `VramBudgetConfig(hard_ceiling_mb=6656, hot_tier_mb=2200, mask_tier_mb=1800, vlm_tier_mb=3500)` với `Siglip2EdgeVisionEncoder` (`trt_fp16`, `2200 MiB` tier budget) + `Sam2VideoTrackerAdapter` (`1800 MiB` tier budget) + `SmolVLM2Adapter` (`3500 MiB` tier budget) -> `2200 + 1800 = 4000 <= 6656` cùng thường trú ở `MASK_ACTIVE`, và `+ 3500 = 7500 > 6656` ép governor **shed `"mask"` sạch sẽ về `0`** ở `VLM_BURST`!
   - Mỗi chu kỳ re-seed `sam2.start_session` + `propagate_frame`, trigger `vlm.verify_event`, xác nhận `not sam2.is_loaded` trong `VLM_BURST`, rồi `vlm.unload()` + quay lại `HOT_ONLY`, đảm bảo `peak_nvml_vram_mb <= 6656`, `cv_vram_001_events == 0`, `cv_vram_002_events == 0`.
4. Xuất `docs/benchmarks/m5_edge_optimization_benchmark.json` và ghi vào `STATUS.md` §2.6 (giữ dòng `MediaMTX RTSP E2E Soak` là `TBD` cho M6).
