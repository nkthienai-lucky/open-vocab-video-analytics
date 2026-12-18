# STATUS — Trạng thái Triển khai & Benchmark Ledger (`open-vocab-video-analytics`)

> **Quy tắc bất biến:** Mọi ô trong **Benchmark Ledger** dưới đây **tuyệt đối không được điền số ước lượng**. Toàn bộ chỉ số khởi tạo là **`TBD`** và chỉ được cập nhật sau khi chạy script kiểm chứng thực tế trên phần cứng thật (`RTX 5060 8151 MiB sm_120` / `i7-10700`), kèm **Git SHA**, **Hardware Profile** và đường dẫn artifact JSON/Log tái lập.

- **Issue Triage Gate (M0):** `0` open issues tại thời điểm khởi tạo repository (`nkthienai-lucky/open-vocab-video-analytics`).
- **Base SDK Pin:** `cv-edge-sdk v0.6.2` (`a83ddaeb5688378df57bcc7c10433d730162a5d9`, theo `uv.lock`; bump từ `v0.6.1` để nhận bản vá ingest NVDEC ring / FFmpeg exit / scrub credential URI). Các dòng benchmark cũ bên dưới được đo trên pin tại thời điểm đo.

---

## 1. Trạng thái Milestone (`M0–M6`)

| Milestone | Phạm vi chính | Trạng thái | Điều kiện hoàn thành (Exit Gate) |
|---|---|---|---|
| **M0** | Khởi tạo repo, `LICENSE`, `.gitignore`, PR template, `README`, `STATUS` (`TBD`), `LESSONS`, `docs/01..03`, `ADR-001..004`, và **M1 Design Spec** qua Adversarial Spec Audit | **Done** | Toàn bộ docs & M1 Spec sạch finding Critical/Major; push `origin/main` Public repo + bật Branch Protection |
| **M1** | **Guardrails First (`L6+L2+L7`) + `cv-edge-sdk` Bridge & Core Contracts:** `pyproject.toml`, `./ops/verify.sh`, CI, `TID251`, `mypy --strict`, `OV_ERROR_REGISTRY`, strict Pydantic schemas, `VramBudgetGovernor`, `SemanticVideoIndex` (`VectorGallery dim=768` + `SQLiteWalConnection`), `HotPathPipeline`, `MaskRLE` + `J&F` + `BoundedMemoryBankPolicy`, `hypothesis` & real-fixture MP4 tests | **Done** (`157fa9c`) | `./ops/verify.sh` PASS (`4.06s`, `38` formatted, `mypy --strict` 15 files, `26 passed`), `cv_edge_sdk_rs` `dim=768` parity `<= 2.65e-08`, `HotPath` & `hypothesis` suites PASS |
| **M2** | **Open-Vocab Grounding & SigLIP 2 Semantic Index:** `Grounding-DINO-Tiny` / `OWLv2` keyframe-gated + `SigLIP 2 ViT-B/16` (`dim=768` + sigmoid calibration) | **Done** (`7ca2413`) | `./ops/verify.sh` PASS (`3.30s`, `47` formatted, `mypy --strict` 21 files, `32 passed`), `LVIS v1.0` `100` imgs (`OWLv2 AP=0.5410`, `DINO AP=0.4823` — **oracle-candidate vocabulary, 100-image subset, not comparable to standard LVIS AP**; all `1203` classes prompted: `OWLv2 AP=0.5652` on the same 100 images under a different post-processing, `0.5971` for oracle prompts under that same post-processing, see §2.2), `SigLIP 2` `R@1=0.7500 / R@5=0.8889` (`2.237 ms/crop`; **only `250` GT crops from `37` images, `108` queries**, see §2.3), Rust `10.26×` speedup |
| **M3** | **Video Mask Tracking (`SAM 2.1 Hiera-Tiny`):** Streaming mask tracking với `BoundedMemoryBankPolicy` | **Done (`DAVIS-2017` + 1.8k Soak; Gated `SA-V`/`Ref-YT-VOS`/`LVOS v2` Pending Archive)** | Benchmark thật `DAVIS-2017 val` (`30` seqs, `61` objs, $\mathcal{J}\&\mathcal{F}=0.8333$, `5.64 FPS`, `533.3 MiB` Torch / `1079 MiB` NVML) + `1,800`-frame soak phẳng VRAM (`432.3 MiB` Torch, `7` memory slots); `SA-V`, `Ref-YouTube-VOS`, `LVOS v2` giữ `TBD` do chưa có archive trên đĩa |
| **M4** | **Async Small VLM & Student Distillation:** `SmolVLM2-2.2B-Instruct` (`4-bit NF4`) event verification + distilling sang classifier nhẹ | **Done** (`7c9fd38`) | Ablation thật `DAVIS-2017 val` (`15` train / `15` held-out eval seqs, `45` clips): Baseline `F1=0.6957` -> Async `SmolVLM2` `4-bit NF4` `F1=0.8889` (`1588.5 MiB` Torch / `2290 MiB` NVML) -> Distilled Student CPU `F1=0.9286` (`FAR=0.0000`, `0.0879 ms/clip`, `0 MiB` VRAM); **n = `15` eval videos (`45` video-query pairs, `15` positive), single split — see §2.5 caveats**; governor shed `"mask"` cleanly |
| **M5** | **RTX 5060 `sm_120` Edge Optimization:** `ONNX CUDA` / `TRT 10.16 FP16`, `CV_MODEL_004` Precision Gate, Multi-Tensor Runner | **Done** (`e4f0c42`) | Matched parity `ONNX CUDA FP32` vs `TRT FP16` PASS (`min_cos=0.999916`), `TRT FP16` `1073.01 FPS` (`2.16x` vs PyTorch `tensor-only`) / `380.49 FPS` (`1.67x` `E2E 854×480`), `1254 MiB` NVML; 5-cycle 3-tier soak `2840 MiB` peak (`<= 6656 MiB`), `5/5` mask shed, `0` `CV_VRAM_001/002`; [benchmark JSON](./docs/benchmarks/m5_edge_optimization_benchmark.json) |
| **M6** | **Service & VMS E2E:** FastAPI Query/Stream API + `LiveFrameHub` + `MediaMTX` RTSP/WebRTC E2E + Final Audit | **Done** (`4097243`) | `bluenviron/mediamtx:1.12.2` RTSP TCP `300` frames (`854×480`): **`69.55 FPS`** compute (`14.379 ms/frame`, `28.41 FPS` stream), `2899 MiB` peak NVML (`<= 6656 MiB`), FastAPI MJPEG + Query (`73.707 ms`, top-1 `"cow"`) + 3-Tier `SAM2` shed by `SmolVLM2` PASS, `0` `CV_VRAM_001/002`; [benchmark JSON](./docs/benchmarks/m6_mediamtx_e2e_soak.json) |
| **Waves 1–3 & Release** | **Edge Precision, Tracking, Reliability & Observability:** Wave 1 GPU optimizations (`d009035`), Wave 2 `SmolVLM2` NF4/BF16-vision & `SAM 2.1` occlusion guard (`cf2c213`), Wave 3 `OWLv2 TRT FP16` + SQLite retention + `/readyz` (`43ba1b5`), Prometheus `/metrics` + `ops/docker-compose.yml` + `ops/demo_server.py` + `900`-frame MediaMTX soak | **Done** (`85` CPU tests + `900`-frame RTX 5060 soak) | `./ops/verify.sh` PASS (`75` formatted, `mypy --strict` `32` files, `85 passed`); `OWLv2 TRT FP16` `42.17 ms/frame` (**`23.7 FPS`**, `1.20×` vs BF16, `top1_mean_IoU=0.9832`); `900`-frame MediaMTX RTSP soak **`53.16 FPS`** compute (`29.12 FPS` stream, `3226 MiB` peak NVML, `drift=222.0 MiB`, `0` `CV_VRAM_001/002`); [soak JSON](./docs/benchmarks/wave3_mediamtx_soak.json) |
| **Wave 4 (P0 Optimization + SDK `v0.2.1`)** | Retrofit `cv-edge-sdk v0.2.1` (`a9a130eb`, xóa `vram_governor`/`nvml_probe`/`multi_tensor_runner`, dùng `PrometheusMetricsBuilder` & `LiveFrameHub.subscribe()`), `OWLv2` GPU tensor zero-copy + CLIP ensembling + pruning, `SigLIP 2` LRU cache + `graph_l2_normalized`, `SmolVLM2` SDPA + cached tokens + `max_new_tokens=2` + motion-diverse frames, `HotPath` calibration sync + context margin + subscriber-gated JPEG + coasting Re-ID/quality-weighted EMA + SQLite indexes/counters/p95-p99 | **Done** (`93` CPU tests + `900`-frame RTX 5060 soak) | `./ops/verify.sh` PASS (`75` formatted, `mypy --strict` `29` files, **`93 passed`**); `900`-frame MediaMTX RTSP soak **`75.46 FPS`** compute (**`+42.0%`** vs Wave 3 `53.16 FPS`; `13.252 ms` mean / `47.498 ms` p95 / `52.075 ms` p99, `dedup_query=82.335 ms`, `drift=40.0 MiB`, peak `3268 MiB <= 6656 MiB`, `0` `CV_VRAM_001/002`); [Wave 4 JSON](./docs/benchmarks/wave4_p0_soak.json) |
| **Wave 5 (P1 Architecture & Telemetry)** | `OWLv2` fast OpenCV/NumPy preprocess (`_preprocess_owlv2_bgr_to_nchw`) + `ground_batch()`, `create_video_source()` NVDEC-first ingest factory, `async_capture=True` 1-slot drop-oldest thread + `capture_dropped_frames` metric, Re-ID velocity warp (`velocity_xy`) up to 10 frames, `SemanticVideoIndex` `lexical_boost` + periodic `wal_checkpoint(PASSIVE)`, `SmolVLM2` cold-load vs pure-infer latency split (`/metrics` + `stats()`) | **Done** (`97` CPU tests + `900`-frame RTX 5060 soak) | `./ops/verify.sh` PASS (`77` formatted, `mypy --strict` `30` files, **`97 passed`**); `OWLv2` fast preprocess `mean_top1_iou=0.9905` (`min=0.9676`, pure pre `45.00 -> 20.40 ms` **`2.21×`**); `900`-frame MediaMTX RTSP soak **`67.56 FPS`** compute (`29.29 FPS` stream, **`drift=0.0 MiB`**, peak **`2519 MiB <= 6656 MiB`**, `vlm_last_load=51314.09 ms` / `vlm_mean_infer=8172.21 ms`, `0` drops, `0` `CV_VRAM_001/002`); [Wave 5 JSON](./docs/benchmarks/wave5_p1_soak.json) |
| **Wave 6 (P2 Multi-Stream & OpenVINO Edge)** | `MultiStreamEdgePool` + `BatchedGrounderProxy` (group by `(prompts, score_threshold)`, parallel `stop_all`), `Siglip2EdgeVisionEncoder` thread-safe lock + `openvino_cpu` backend, FastAPI `/api/v1/streams/status` + `ov_pool_*` Prometheus metrics | **Done** (`101` CPU tests + 4-Stream RTX 5060 + CPU OpenVINO) | `./ops/verify.sh` PASS (`80` formatted, `mypy --strict` `31` files, **`101 passed`**); 4-Cam DAVIS (`800` frames tổng) **`95.38 FPS`** aggregate wall (**`100.74 FPS`** compute, batcher `mean_batch_size=1.901`, **`1089 MiB`** peak NVML `<= 6656 MiB`, `cross_camera_query_ok=true`, `0` `CV_VRAM_001/002`); `SigLIP 2` CPU `i7-10700` `openvino_cpu` **`12.63 FPS`** (`79.205 ms/crop`, **`1.47×`** vs `onnx_cpu` `8.59 FPS`); [Wave 6 JSON](./docs/benchmarks/wave6_p2_multistream.json) |
| **Wave 7 (Ultra-Fast Edge: CPU >= 30 FPS & CUDA Preprocess)** | `OWLv2` CUDA GPU preprocess (`infer_gpu_tensors` & PyTorch CUDA), `AsyncKeyframeGrounder` (epoch/error propagation) + CMC affine box warp compensation (`async_grounding`), lazy `max_crops_per_keyframe` prioritization (`unknown`-first), Apache-2.0 `EdgeOpenVocabAdapter` (`google/owlvit-base-patch32`), `export_siglip2_int8_cpu.py` (`CV_MODEL_004` parity audit), `ops/demo_server.py` async upgrade | **Done** (`105` CPU tests + RTX 5060 Dense + Pure CPU Edge) | `./ops/verify.sh` PASS (`85` formatted, `mypy --strict` `33` files, **`105 passed`**); Pure CPU `i7-10700` (`0 MiB` VRAM, `EdgeOpenVocabAdapter` + `openvino_cpu` FP32): **`242.44 FPS`** wall / **`242.97 FPS`** compute unpaced (`4.116 ms` mean, `2` async updates / `0` indexed trong `1.233 s`), **`29.97 FPS`** wall / **`88.54 FPS`** compute paced `30 FPS` (`p95=15.977 ms`, `10` ground updates, `5` indexed); RTX 5060 `OWLv2` CUDA preprocess **`23.263 ms`** (**`1.40×`** vs slow `32.584 ms`, `mean_best_same_class_iou=0.9100`, `min_top1_iou=0.0` ở `f09` threshold boundary), `vn_traffic_dense` `24.24 ->` **`30.98 FPS`** (**`1.28×`**, `p95 -56.2%` / `p99 -54.7%`, peak **`1409 MiB <= 6656 MiB`**); [Wave 7 JSON](./docs/benchmarks/wave7_ultrafast_edge.json) |
| **Wave 8 (OpenVINO Edge Grounder & Calibrated INT8 PTQ Audit)** | `OpenVinoMultiTensorRunner` (`.onnx`/IR `.xml`+`.bin` SHA-256 + `LATENCY`/`THROUGHPUT`/`INFERENCE_NUM_THREADS` + fused tensor port aliasing), `EdgeOpenVocabAdapter` decoupled LRU prompt cache (`text_embeds` L2-norm), `_preprocess_owlvit_bgr_to_nchw` (`cv2.INTER_CUBIC`), `export_vision_onnx()`, `export_siglip2_int8_static_cpu.py` (4-config QDQ DAVIS sweep under `CV_MODEL_004`), `export_owlvit_openvino.py` | **Done** (`108` CPU tests + Pure CPU OpenVINO + Calibrated PTQ Audit) | `./ops/verify.sh` PASS (`90` formatted, `mypy --strict` `34` files, **`108 passed`**); `SigLIP 2` 4-config static INT8 QDQ sweep rejected by `CV_MODEL_004` (`mean_cosine=0.6347..0.6479 < 0.985`, giữ `openvino_cpu` FP32 `8.32 FPS`); `owlvit-base-patch32` isolated vision backbone `onnx_cpu` **`357.07 ms`** (`2.80 FPS`) vs OpenVINO IR `435.60–547.30 ms`, keyframe E2E `493.23 ->` **`430.31 ms`** (`1.15×`, `mean_top1_iou=0.9937`, `min=0.9734`); Pure CPU `i7-10700` unpaced `159.31 ->` **`198.06 FPS`** wall (`198.47 FPS` compute, `1.24×`) & `30 FPS` paced `28.37 FPS` (`60.80 FPS` compute, `p95=11.541 ms`, `p99=608.169 ms` CPU contention); [Wave 8 JSON](./docs/benchmarks/wave8_openvino_int8_edge.json) |
| **Wave 9A (Hot-Path Ceiling: Async Embedder, CMC Cap & 4K GPU)** | `AsyncEmbedIndexWorker` (`async_embedding=True`, drop-oldest bounded, `_busy` drain + `_reid_lock`), `cmc_max_width` inverse-scaled `SparseFlowCMC`, pre-filter cooldown/`crop_cap` trước `CV_32F` Laplacian, `max_async_lag_frames=24`, CUDA resize-before-pad (`owlv2.py`), shared `_SHARED_OV_CORE` + `ENABLE_HYPER_THREADING=NO` (`openvino_multi.py`), fast `blobFromImage` + `imgsz_hw` override (`edge_grounder.py`) | **Done** (`111` CPU tests + RTX 5060 4K `5.08×` + Pure CPU `p99 8.74 ms`) | `./ops/verify.sh` PASS (`93` formatted, `mypy --strict` `35` files, **`111 passed`**); **RTX 5060 4K `vn_traffic_dense_200f`:** `24.27 ->` **`123.38 FPS`** (**`5.08×`**, `mean=8.097 ms`, `p95=20.005 ms`, `p99=26.893 ms`, `174` async embeddings `dropped=0`, peak NVML **`6043 MiB <= 6656 MiB`** với tải nền `3396 MiB`), static cam `1169.37 FPS` (`0.853 ms`); **Pure CPU `i7-10700` (`768×768` OpenVINO `google/owlvit-base-patch32` (OWL-ViT v1, không phải OWLv2) `IoU=0.9875`, giữ mặc định thay vì `512×512` `IoU=0.5433`):** `30 FPS` paced **`29.98 FPS`** wall / `294.04 FPS` compute (`mean=3.401 ms`, **`p99=8.742 ms`** vs Wave 8 `608.169 ms` **`69.6×`**, `3` updates / `4` async indexed), unpaced **`289.41 FPS`**; [Wave 9A JSON](./docs/benchmarks/wave9a_ceiling.json) |
| **Wave 9B (Multi-Stream Dynamic `B=1..4` TRT, SQLite `NOT EXISTS` & `SmolVLM2` NF4 NVMe)** | Dynamic `B=1..4` `export_owlv2_vision_onnx`/`build_owlv2_trt_engine` + true batched `Owlv2Adapter.ground_batch()` (`_meta`/`_engine` batch detection), `HotPathPipeline.drain_async()` + atomic post-close snapshot & clean-EOF drain, `SemanticVideoIndex` `NOT EXISTS` retention + atomic `_calibration` fast-path (`app.py`), `SmolVLM2Adapter` pre-quantized NF4 NVMe `save_prequantized`/`load` + config license gate | **Done** (`115` CPU tests + 4-Cam `539.38 FPS` / `3.24×` + VLM Cold-Load `3.37×`) | `./ops/verify.sh` PASS (`95` formatted, `mypy --strict` `35` files, **`115 passed`**); **4-Cam DAVIS (`800` frames):** `166.57` (W6) / `502.04` (`B=1 async`) -> **`539.38 FPS`** wall (**`3.24×`** vs W6 / **`1.07×`** vs `B=1 async`, **`614.51 FPS`** compute **`3.44×`**, `mean_batch_size=4.0`, `p95=8.573–10.033 ms`, `28/28` async embed `dropped=0`, peak NVML **`1441 MiB <= 6656 MiB`**; **unpaced throughput only: fresh detections were applied on `28/800` frames vs `173/800` in the sync baseline; at real time (4 × 30 FPS, same B4 engine, `0b1daa1`): `119.7` FPS processed, `25.55` fresh detections/s, detection age p95 `236.1 ms`, box recall `0.541` vs `0.573` for sync — see §2.8**); isolated `OWLv2@960×960` `B=4` **`91.17 ms`** vs `B=1` `91.04 ms` (`1.00×`, `IoU=1.0`, `4/4` label & count match); **`SmolVLM2` NF4 NVMe (fresh child process):** cold-load `73709.69 ->` **`21891.31 ms`** (**`3.37×`**, `warm_infer=357.79 ms`, `vqa_parity_ok=true`, `conf=0.9627`); [Wave 9B JSON](./docs/benchmarks/wave9b_multistream_and_vlm.json) |

---

## 2. Benchmark Ledger (Verified Real Measurements Only)

### 2.1. M1 Static Verification, Import Hygiene & Core Contract Parity

| Hạng mục kiểm chứng | Kết quả thực đo | Hardware / Env | Git SHA / Artifact |
|---|---|---|---|
| `./ops/verify.sh` (`ruff format`, `ruff check + TID251`, `mypy --strict`, `pytest tests/unit tests/integration`) | **PASS** (`38` formatted, `ruff` 0 errors, `mypy --strict` 15 files 0 issues, **`26 passed`** in `2.99s`, total `4.06s`) | `i7-10700` CPU (`Python 3.12.16`) | `157fa9c` / `./ops/verify.sh` |
| AST Import Boundary (`zero ultralytics`, `zero cv2.imshow`, isolated `torch`/`trt`/`transformers`/`sam2`/`bitsandbytes`/`pynvml`) | **PASS** (`test_import_boundaries.py`: 0 violations across `src/`, `tests/`, `eval/`, `ops/`) | `i7-10700` CPU | `157fa9c` / `tests/unit/test_import_boundaries.py` |
| `VectorGallery` Rust↔Python Parity (`dim=768`, `part_vis=(1.0, 1.0)`, exact cosine) | **PASS** (`N=1k`: `819.25 -> 83.04 ms` **`9.87×`** `max_abs_diff=2.12e-08`; `N=10k`: `9119.74 -> 1355.00 ms` **`6.73×`** `max_abs_diff=2.65e-08`) | `i7-10700` CPU (`cv_edge_sdk_rs 0.1.0`) | `157fa9c` / [m1_core_benchmark.json](./docs/benchmarks/m1_core_benchmark.json) |
| `HotPathPipeline` Real-Fixture Synthetic MP4 + `SQLiteWalConnection` Concurrency | **PASS** (`60` frames `640×360`: `620.61 FPS`, `tracker=rust`, `12` ground calls, `27` motion skips, `24` indexed; `6×50` WAL stress `journal_mode=wal`, `300/300` rows in `43.09 ms`) | `i7-10700` CPU (`Python 3.12.16`) | `157fa9c` / [m1_core_benchmark.json](./docs/benchmarks/m1_core_benchmark.json) |
| `MaskRLE` / `J&F` / `VramBudgetGovernor` / `BoundedMemoryBankPolicy` `hypothesis` Property Suite | **PASS** (`test_vram_governor_properties.py` + `test_masks_and_memory_properties.py` + `test_errors_and_schemas.py`: `100%` pass inside `26 passed`) | `i7-10700` CPU (`Python 3.12.16`) | `157fa9c` / `tests/unit/` |

### 2.2. M2 Open-Vocab Grounding (`LVIS v1.0` minival — tập con phân tầng `100` ảnh `COCO val2017`, `269` categories, từ vựng ứng viên theo ảnh `pos|neg|distractors` mean `20.15` prompts/ảnh, `200` chunks)

| Model / Profile | Precision | `AP` | `APr` (Rare) | `APc` (Common) | `APf` (Freq) | Latency (ms/frame) | Peak VRAM (MiB) | Git SHA / Artifact |
|---|---|---|---|---|---|---|---|---|
| `IDEA-Research/grounding-dino-tiny` (`score>=0.15`) | `BF16` (`RTX 5060`) | `0.4823` | `0.4738` | `0.4335` | `0.4977` | `484.44 ms` | `2074.5` Torch (`5847` NVML) | `7ca2413` / [m2_grounding_siglip2_benchmark.json](./docs/benchmarks/m2_grounding_siglip2_benchmark.json) |
| `google/owlv2-base-patch16-ensemble` (`score>=0.10`) | `BF16` (`RTX 5060`) | `0.5410` | `0.4946` | `0.5211` | `0.5545` | `142.94 ms` | `751.3` Torch (`1225` NVML) | `7ca2413` / [m2_grounding_siglip2_benchmark.json](./docs/benchmarks/m2_grounding_siglip2_benchmark.json) |

> **How to read these AP values: oracle-candidate vocabulary, 100-image subset, not comparable to standard LVIS AP.** Each image is prompted with its own ground-truth positive categories plus negatives/distractors (mean `20.15` prompts, see `eval/bench_m2_grounding_siglip2.py::_bench_grounder`), so the detector never has to pick the right classes out of the `1203`-category vocabulary. AP is computed by the repo's NumPy evaluator (not `lvis-api`) over the `269` categories present in the subset. 
>
> **Full-vocabulary result, same `100` images and GT (`1429` annotations, `269` evaluated categories), `OWLv2-base` BF16, `RTX 5060`:**

| Prompts per image | Post-processing | `AP` | `APr` | `APc` | `APf` | Git SHA / Artifact |
|---|---|---|---|---|---|---|
| Oracle candidates (mean `20.15`) | `score>=0.10`, adapter NMS (the row above) | `0.5410` | `0.4946` | `0.5211` | `0.5545` | `7ca2413` / [m2_grounding_siglip2_benchmark.json](./docs/benchmarks/m2_grounding_siglip2_benchmark.json) |
| Oracle candidates (mean `20.15`) | `score>=0.001`, per-class NMS `0.5`, top-`300` | `0.5971` | `0.6570` | `0.6209` | `0.5802` | `e425584` / [m2_lvis_owlv2_oracle_matched.json](./docs/benchmarks/m2_lvis_owlv2_oracle_matched.json) |
| **All `1203` classes** | `score>=0.001`, per-class NMS `0.5`, top-`300` | **`0.5652`** | `0.5641` | `0.5891` | `0.5585` | `e425584` / [m2_lvis_owlv2_full_vocab.json](./docs/benchmarks/m2_lvis_owlv2_full_vocab.json) |

> Only the last two rows isolate the vocabulary: removing the oracle costs `3.19` AP points (`0.5971 -> 0.5652`). `0.5652` being higher than `0.5410` is **not** a gain from the full vocabulary: the first row uses another score threshold, NMS, detection cap and an older code revision. All three rows are still 100-image numbers: each category is scored against far fewer negative images than on full LVIS val, so none is comparable to published LVIS AP. Single run each; no confidence intervals.

### 2.3. M2 `SigLIP 2` + `VectorGallery` Rust SIMD Text-to-Video Retrieval (`250` LVIS GT crops, `108` unique queries, `logit_scale=112.6689`, `logit_bias=-16.7717`)

| Model / Backend | Dim | Dataset / Query Set | `Recall@1` | `Recall@5` | Encode Latency (ms) | Gallery Query (ms) | Rust vs Python Speedup | Git SHA / Artifact |
|---|---|---|---|---|---|---|---|---|
| `google/siglip2-base-patch16-224` (`PythonVectorGallery`) | `768` | `LVIS minival` (`250` crops / `108` queries) | `0.7500` | `0.8889` | `2.237 ms/crop` (`70.36 ms` text) | `346.013 ms` total | `1.00×` | `7ca2413` / [m2_grounding_siglip2_benchmark.json](./docs/benchmarks/m2_grounding_siglip2_benchmark.json) |
| `google/siglip2-base-patch16-224` (`cv_edge_sdk_rs`) | `768` | `LVIS minival` (`250` crops / `108` queries) | `0.7500` | `0.8889` | `1489.5` MiB Torch (`2153` NVML) | `33.725 ms` (`0.3123 ms/query`) | **`10.26×`** (`diff=2.86e-08`) | `7ca2413` / [m2_grounding_siglip2_benchmark.json](./docs/benchmarks/m2_grounding_siglip2_benchmark.json) |

> **Sample size and scope:** the `250` crops come from `37` of the `100` images (first 250 eligible annotations; `e425584` / [headline_sample_sizes.json](./docs/benchmarks/headline_sample_sizes.json)). Crops are cut from ground-truth boxes, not detector output, and the `108` queries are exactly the category names present in the gallery, so every query has a positive. `R@1=0.7500` is `81/108` queries. It is not an end-to-end video retrieval number.

### 2.4. M3 Video Mask Tracking (`SAM 2.1 Hiera-Tiny` + `BoundedMemoryBankPolicy`)

| Dataset | Memory Policy (`max_total_entries`) | $\mathcal{J}$ | $\mathcal{F}$ | $\mathcal{J}\&\mathcal{F}$ | FPS | Peak VRAM (MiB) | Git SHA / Artifact |
|---|---|---|---|---|---|---|---|
| `DAVIS-2017` (val, 480p, `30` seqs / `61` objs / `1,999` frames, box prompt f0, eval `1..T-2`) | `8` (`1` pinned + `6` recent) | `0.7931` | `0.8736` | `0.8333` | `5.64` | `533.3` Torch / `1079` NVML | `b6942a0` / [m3_sam2_benchmark.json](./docs/benchmarks/m3_sam2_benchmark.json) |
| `1,800-Frame Streaming Soak` (synthetic `480p` long-stream soak) | `8` (`7` slots steady) | `N/A` | `N/A` | `N/A` | `11.02` | `438.8` peak (`432.3` @ f1799) Torch / `1340` NVML | `b6942a0` / [m3_sam2_benchmark.json](./docs/benchmarks/m3_sam2_benchmark.json) |
| `SA-V` (val) | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` *(external gated archive; harness ready in [eval/bench_m3_extended_vos.py](./eval/bench_m3_extended_vos.py))* |
| `Ref-YouTube-VOS` (val) | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` *(external gated archive; harness ready in [eval/bench_m3_extended_vos.py](./eval/bench_m3_extended_vos.py))* |
| `LVOS v2` (long-term val) | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` *(external gated archive; harness ready in [eval/bench_m3_extended_vos.py](./eval/bench_m3_extended_vos.py))* |

### 2.5. M4 Async `SmolVLM2-2.2B` Event Verification & Distillation Ablation (`DAVIS-2017 val`, `15` train / `15` held-out eval seqs, `45` eval clips)

| Cấu hình | Quantization / Runtime | Event `F1` | False Alarm Rate | Mean Verify Latency (ms) | Peak VRAM (MiB) | Git SHA / Artifact |
|---|---|---|---|---|---|---|
| Heuristic / `SigLIP 2` Threshold Only (Baseline) | `BF16` clip embs + CPU threshold (`0.05`) | `0.6957` (`P=1.0000 / R=0.5333`) | `0.0000` | `0.0088 ms` (`565.52 ms` encode/clip) | `1462.9` Torch (`1951` NVML) | `7c9fd38` / [m4_vlm_distillation_benchmark.json](./docs/benchmarks/m4_vlm_distillation_benchmark.json) |
| Async `SmolVLM2-2.2B-Instruct` (`AsyncVlmWorker`) | `4-bit NF4` (`vqa_yesno` logit softmax, `90/90` pass) | `0.8889` (`P=1.0000 / R=0.8000`) | `0.0000` | `547.86 ms` | `1588.5` Torch (`2290` NVML, `+2034` delta) | `7c9fd38` / [m4_vlm_distillation_benchmark.json](./docs/benchmarks/m4_vlm_distillation_benchmark.json) |
| Distilled Student Classifier (Teacher: `SmolVLM2`) | CPU L2-Logistic (`L-BFGS-B`, `0 MiB` VRAM thêm) | `0.9286` (`P=1.0000 / R=0.8667`) | `0.0000` | `0.0879 ms` | `0` extra (`<= 1462.9` `SigLIP 2`) | `7c9fd38` / [m4_vlm_distillation_benchmark.json](./docs/benchmarks/m4_vlm_distillation_benchmark.json) |

> **Sample size and scope:** the eval split is `15` DAVIS videos with `3` text queries each (`45` "clips" = video-query pairs, `15` positive / `30` negative), one split, one run. Student `0.9286` vs teacher `0.8889` is a difference of one true positive (`13/15` vs `12/15`, FP `0` for both), so it does not show that the student is better than the teacher. The split holds out videos, not queries: `37` of the `45` eval pairs use a query string that also appears in the train split (`e425584` / [headline_sample_sizes.json](./docs/benchmarks/headline_sample_sizes.json)).

### 2.6. M5/M6 RTX 5060 `sm_120` Edge Runtime & MediaMTX E2E Soak

| Pipeline / Backend | Resolution | Sustained FPS | Mean Latency (ms) | Peak VRAM (MiB / `8151 MiB`) | `CV_VRAM_001/002` Events | Git SHA / Artifact |
|---|---|---|---|---|---|---|
| `SigLIP 2` Vision — `tensor-only` (`PyTorch BF16` / `ONNX CUDA` / `TRT FP16`, `batch=8`) | `224×224` | `496.93` / `250.81` / `1073.01` (`2.16x` TRT, `4.28x` vs ONNX) | `2.012` / `3.987` / `0.932` | `2524` / `1504` / `1254` | `0 / 0` | `e4f0c42` (`min_cos=0.999916` TRT vs ONNX; [benchmark](./docs/benchmarks/m5_edge_optimization_benchmark.json)) |
| `SigLIP 2` Vision — `E2E crops` (`PyTorch PIL` / `ONNX OpenCV` / `TRT OpenCV`, `batch=8`) | `854×480 -> 224×224` | `227.76` / `172.48` / `380.49` (`1.67x` TRT vs PyTorch) | `4.391` / `5.798` / `2.628` | `2524` / `1504` / `1254` | `0 / 0` | `e4f0c42` (`e2e_mean_cos=0.99021`, `min=0.975794`; [benchmark](./docs/benchmarks/m5_edge_optimization_benchmark.json)) |
| 3-Tier `VramBudgetGovernor` Soak (5 cycles: `HOT -> MASK -> VLM burst`) | `480p` clips | `N/A` (soak) | `N/A` (soak) | `2840` (`<= 6656` ceiling) | `0 / 0` (`5/5` mask shed) | `e4f0c42` ([benchmark](./docs/benchmarks/m5_edge_optimization_benchmark.json)) |
| Full 3-Tier Cascade (`MediaMTX` RTSP E2E Soak, `OWLv2` + `SigLIP 2 TRT FP16` + `SAM 2.1` + `SmolVLM2 4-bit` + FastAPI) | `854×480` (`300` frames) | `69.55` compute (`28.41` stream) | `14.379` (`1662.41` cold load) | `2899` (`256` baseline, `<= 6656`) | `0 / 0` (`mask` shed verified, `2` VLM persisted) | `4097243` ([benchmark](./docs/benchmarks/m6_mediamtx_e2e_soak.json)) |

### 2.7. Waves 1–3 Optimization, Observability & `900`-Frame MediaMTX Soak (`RTX 5060 sm_120`)

| Hạng mục kiểm chứng | Kết quả thực đo | Hardware / Env | Git SHA / Artifact |
|---|---|---|---|
| **Wave 1** Edge Pipeline & Real-Video Benchmark (`vn_traffic` + 4 DAVIS scenes) | `./ops/verify.sh` `72 passed`; `vn_traffic`: `46.9 FPS`, `horsejump-high`: `62.5 FPS`, `hockey`: `57.9 FPS`, `cows`: `69.9 FPS`, `bus`: `63.8 FPS`; NVML VRAM `1469 -> 1129 MiB` | `RTX 5060` (`8151 MiB`) | `d009035` (PR `#9`) |
| **Wave 2** `SmolVLM2 NF4` (`llm_int8_skip_modules=["vision_model", "connector"]`) VQA + `SAM 2.1` Occlusion Skip | `./ops/verify.sh` `80 passed`; `SmolVLM2` `1986 MiB` NVML (`1435.7 MiB` peak alloc, `2210 MiB` final NVML), `5/5` real DAVIS VQA accurate (`horsejump-high 0.9797`, `hockey roller 0.9669 / ice neg 0.9876`, `cows 0.8267`, `bus 0.7979`); `SAM 2.1` `mem_before=2 -> black_bbox=None -> mem_after=2` (`618.0 MiB` peak) | `RTX 5060` (`8151 MiB`) | `cf2c213` (PR `#10`) |
| **Wave 3** `OWLv2 TRT FP16` (`owlv2_vision_fp16.engine`) + `/readyz` Gate | `./ops/verify.sh` `85 passed`; `OWLv2 TRT FP16`: `42.17 ms/frame` (**`23.7 FPS`**, `1.20×` vs PyTorch `BF16` `50.74 ms` / `19.7 FPS`), `1007 MiB` NVML, `top1_mean_IoU=0.9832`; `/readyz` `503 -> 200` | `RTX 5060` (`8151 MiB`) | `43ba1b5` (PR `#11`) |
| **Observability, Deploy & `900`-Frame MediaMTX Soak** (`eval/bench_wave3_soak.py`, `bluenviron/mediamtx:1.12.2` RTSP TCP) | **`900/900`** frames (`854×480`, `193` ground calls, `52` indexed, `tracker=rust`): **`53.16 FPS`** compute (`18.811 ms/frame`, `29.12 FPS` stream wall, `1596.97 ms` cold load, `0` reconnects); NVML baseline `523 MiB`, early `1518.0 ->` late `1740.0 MiB` (`drift=222.0 MiB`), peak **`3226 MiB`** (`<= 6656 MiB`); `/readyz=200`, `/metrics=200`, dedup query `321.366 ms` (`3` unique tracks), retention cap `500` (`52` obs after soak), `SAM 2.1` occlusion `2 -> 2`, `mask` shed by VLM (`true`), `prune_older_than` (`52/52/11/1/1`), `0` `CV_VRAM_001/002`; CPU `./ops/verify.sh` **`85 passed`** (`75` formatted, `32` mypy files) | `RTX 5060` (`8151 MiB`) + `i7-10700` | [wave3_mediamtx_soak.json](./docs/benchmarks/wave3_mediamtx_soak.json) |
| **Wave 4 P0 Optimization & `cv-edge-sdk v0.2.1` `900`-Frame MediaMTX Soak** (`eval/bench_wave3_soak.py`, `bluenviron/mediamtx:1.12.2` RTSP TCP) | **`900/900`** frames (`854×480`, `193` ground calls, `50` indexed, `tracker=rust`): **`75.46 FPS`** compute (`13.252 ms` mean / `47.498 ms` p95 / `52.075 ms` p99, `29.56 FPS` stream wall, `1535.2 ms` cold load, `0` reconnects); NVML baseline `825 MiB`, early `1738.0 ->` late `1778.0 MiB` (`drift=40.0 MiB`), peak **`3268 MiB`** (`<= 6656 MiB`); `/readyz=200`, `/metrics=200`, dedup query **`82.335 ms`** (`3` unique tracks), retention cap `500` (`50` obs after soak), `SAM 2.1` occlusion `2 -> 2`, `mask` shed by VLM (`true`, `vlm_mean_latency_ms=20549.92` incl. cold load), `prune_older_than` (`50/50/8/1/1`), `0` `CV_VRAM_001/002`; CPU `./ops/verify.sh` **`93 passed`** (`75` formatted, `29` mypy files) | `RTX 5060` (`8151 MiB`) + `i7-10700` | [wave4_p0_soak.json](./docs/benchmarks/wave4_p0_soak.json) |
| **Wave 5 P1 Architecture, Fast Preprocess & `900`-Frame MediaMTX Soak** (`eval/bench_wave3_soak.py`, `bluenviron/mediamtx:1.12.2` RTSP TCP, `OpenCvVideoSource` + `async_capture=False` apples-to-apples) | `OWLv2` fast preprocess (`_preprocess_owlv2_bgr_to_nchw`): `mean_top1_iou=0.9905` (`min=0.9676`, `8/8` DAVIS), pure preprocess `45.000 -> 20.395 ms` (**`2.21×`**), E2E `ground()` `43.910 -> 42.924 ms`; **`900/900`** frames (`854×480`, `194` ground calls, `49` indexed, `tracker=rust`): **`67.56 FPS`** compute (`14.802 ms` mean / `52.369 ms` p95 / `56.784 ms` p99, `29.29 FPS` stream wall, `2462.78 ms` cold load, `0` capture drops, `0` reconnects); NVML baseline `256 MiB`, early `1089.0 ->` late `1089.0 MiB` (**`drift=0.0 MiB`**), peak **`2519 MiB`** (`<= 6656 MiB`); `/readyz=200`, `/metrics=200`, dedup query `573.786 ms` (`3` unique tracks), retention cap `500` (`49` obs after soak), `SAM 2.1` occlusion `2 -> 2`, `mask` shed by VLM (`true`, `vlm_mean_latency_ms=59644.642 ms` incl. `vlm_last_load_ms=51314.087 ms` + `vlm_mean_infer_latency_ms=8172.211 ms` + ~`158.3 ms` frame/DB overhead), `prune_older_than` (`49/49/8/1/1`), `0` `CV_VRAM_001/002`; CPU `./ops/verify.sh` **`97 passed`** (`77` formatted, `30` mypy files) | `RTX 5060` (`8151 MiB`) + `i7-10700` | [wave5_p1_soak.json](./docs/benchmarks/wave5_p1_soak.json) |
| **Wave 6 P2 4-Stream Concurrent Edge Pool & CPU OpenVINO** (`eval/bench_wave6_multistream.py`, 4 scenes `DAVIS-2017` + `SigLIP 2 ONNX/OpenVINO`) | **4-Stream Concurrent (`800/800` frames tổng, `200f/cam` × `car-shadow`, `cows`, `bus`, `horsejump-high`, shared `OWLv2` + `SigLIP 2 TRT FP16` + `SemanticVideoIndex` + Rust `UnifiedTracker`):** **`95.38 FPS`** aggregate wall (`8.387 s`), **`100.74 FPS`** aggregate compute (`26.37 / 25.97 / 24.06 / 24.34 FPS`), `BatchedGrounderProxy` `173 -> 91` batches (`mean_batch_size=1.901`), `cross_camera_query_ok=true`, peak NVML **`1089 MiB`** (`256 MiB` baseline, `<= 6656 MiB`), `0` `CV_VRAM_001/002`; **CPU Edge (`SigLIP 2`, 64 crops, `batch=8`):** `onnx_cpu` `7447.79 ms` (`116.372 ms/crop`, `8.59 FPS`) -> **`openvino_cpu`** **`5069.11 ms` (`79.205 ms/crop`, `12.63 FPS`, `1.47×`)**; CPU `./ops/verify.sh` **`101 passed`** (`80` formatted, `31` mypy files) | `RTX 5060` (`8151 MiB`) + `i7-10700` | [wave6_p2_multistream.json](./docs/benchmarks/wave6_p2_multistream.json) |
| **Wave 7 Ultra-Fast Edge (CUDA Preprocess, Async Grounding & Pure CPU `>= 30 FPS`)** (`eval/bench_wave7_ultrafast_edge.py` + `eval/export_siglip2_int8_cpu.py`) | **Pure CPU Edge (`i7-10700`, `0 MiB` VRAM, `owlvit-base-patch32` + `openvino_cpu` `SigLIP 2` FP32 + `async_grounding=True` + `max_crops=4`):** Unpaced headroom **`242.44 FPS`** wall / **`242.97 FPS`** compute (`4.116 ms` mean / `6.194 ms` p95 / `7.449 ms` p99, `299` frames, `2` async updates / `0` indexed trong `1.233 s`); Real-time `30.0 FPS` paced (`149f / 4.972 s`): **`29.97 FPS`** wall / **`88.54 FPS`** compute (`11.294 ms` mean, `p95=15.977 ms`, `10` ground updates, `5` indexed); naive dynamic INT8 `SigLIP 2` rejected by `CV_MODEL_004` (`354.55 -> 94.89 MiB`, `mean_cosine=0.6423..0.8047 < 0.985`). **GPU `RTX 5060`:** `OWLv2` CUDA preprocess **`23.263 ms`** (`32.584 ms` HF slow, **`1.40×`**, `mean_top1_iou=0.8267`, `min_top1_iou=0.0`, `mean_best_same_class_iou=0.9100`, `min_best_same_class_iou=0.0078`); `vn_traffic_dense_200f`: sync `24.24 FPS` (`p95=108.296 ms`, `p99=120.989 ms`) -> **`30.98 FPS`** wall / **`30.99 FPS`** compute (**`1.28×`**, `p95=47.425 ms` **`-56.2%`**, `p99=54.819 ms` **`-54.7%`**, peak NVML **`1409 MiB <= 6656 MiB`**); CPU `./ops/verify.sh` **`105 passed`** (`85` formatted, `33` mypy files) | `RTX 5060` (`8151 MiB`) + `i7-10700` | [wave7_ultrafast_edge.json](./docs/benchmarks/wave7_ultrafast_edge.json) |
| **Wave 8 OpenVINO CPU Edge Grounder & Calibrated Static INT8 Audit** (`eval/export_siglip2_int8_static_cpu.py`, `eval/export_owlvit_openvino.py`, `eval/bench_wave8_openvino_int8_edge.py`) | **Static INT8 PTQ Sweep (`SigLIP 2`, `64` calib + `64` held-out DAVIS, `batch=8`):** 4 QDQ configs (`qdq_percentile_excl_norm_head` `112.24 MiB`, `qdq_minmax_excl_norm_head` `112.24 MiB`, `qdq_qint8_excl_norm_tail` `152.64 MiB`, `qdq_layers_0_to_7_only` `193.04 MiB`) đạt `mean_cosine=0.6347..0.6479 < 0.985` trên cả `onnx_cpu` lẫn `openvino_cpu`, bị `CV_MODEL_004` từ chối — giữ `openvino_cpu` FP32 (`7691.88 ms` / `120.186 ms/crop` = **`8.32 FPS`** vs `onnx_cpu` `9128.76 ms` / `7.01 FPS`). **OWL-ViT CPU Backbone & Keyframe (`owlvit_base_patch32_vision`):** isolated vision-only (`1×3×768×768`) `onnx_cpu` **`357.07 ms`** (`2.80 FPS`) vs OpenVINO `LATENCY` default `435.60 ms` (`2.30 FPS`) / `8t` `459.23 ms` (`2.18 FPS`) / `THROUGHPUT` `547.30 ms` (`1.83 FPS`); keyframe E2E (`12` DAVIS frames) `pytorch_cpu_slow` `493.23 ms` (`2.03 FPS`) -> `pytorch_cpu_fast_cached` `434.54 ms` (`2.30 FPS`, `1.14×`, `mean_top1_iou=0.9942`) -> **`openvino_cpu_vision_cached`** **`430.31 ms`** (`2.32 FPS`, `1.15×`, `mean_top1_iou=0.9937`, `min=0.9734`). **Pure CPU E2E (`0 MiB` VRAM, `async_grounding=True`, `max_crops=4`):** Unpaced `159.31 ->` **`198.06 FPS` wall / `198.47 FPS` compute** (`5.039 ms` mean, `p95=7.545 ms`); `30 FPS` paced (`149f`): Wave 7 `29.95 FPS` (`p95=12.333 ms`, `p99=227.507 ms`) -> Wave 8 **`28.37 FPS` wall / `60.80 FPS` compute** (`p95=11.541 ms`, `p99=608.169 ms` khi hai OpenVINO pool cạnh tranh 8 core lúc mã hóa 4 crop đồng bộ, `8` updates, `4` indexed) | `i7-10700` CPU (`0 MiB` GPU VRAM) | [wave8_openvino_int8_edge.json](./docs/benchmarks/wave8_openvino_int8_edge.json) |
| **Wave 9A Hardware-Ceiling Hot-Path (`AsyncEmbedIndexWorker`, Capped CMC, CUDA 4K Resize-Before-Pad)** (`eval/bench_wave9a_ceiling.py`) | **RTX 5060 4K `vn_traffic_dense_200f` (`3840×2160`):** `wave7_baseline` (`24.27 FPS`, `mean=41.201 ms`, `p95=65.090 ms`, `p99=85.342 ms`) -> **`wave9a_cmc480_async_embed`** **`123.38 FPS`** wall / **`123.50 FPS`** compute (**`5.08×`**, `mean=8.097 ms`, `p95=20.005 ms`, `p99=26.893 ms`, `29` ground updates, **`174`** async embeddings indexed `submitted=30, completed=30, dropped=0, failed=0`, `mean_embed_ms=28.803 ms`, baseline `3396 ->` peak NVML **`6043 MiB <= 6656 MiB`**); static cam (`enable_cmc=False`) **`1169.37 FPS`** wall / **`1172.82 FPS`** compute (`0.853 ms`, `p99=8.330 ms`). **Pure CPU `i7-10700` (`0 MiB` GPU VRAM, `async_grounding=True`, `async_embedding=True`, `cmc_max_width=320`, `max_async_lag_frames=24`, shared `_SHARED_OV_CORE` + `ENABLE_HYPER_THREADING=NO`):** `768×768` OpenVINO IR of `google/owlvit-base-patch32` (OWL-ViT v1, not OWLv2) (`531.62 ms/kf`, **`mean_top1_iou=0.9875`** vs PyTorch, **`min=0.9558`** — giữ làm mặc định chuẩn xác) đạt `30 FPS` paced **`29.98 FPS`** wall / **`294.04 FPS`** compute (`mean=3.401 ms`, `p95=5.876 ms`, **`p99=8.742 ms`**, `3` updates, `4` async indexed `submitted=4, completed=4, dropped=0`) và unpaced **`289.41 FPS`** wall / **`290.16 FPS`** compute (`mean=3.446 ms`); `512×512` IR giảm trễ xuống **`249.86 ms/kf`** (`4.00 Hz`, **`p99=7.172 ms`**, `16` updates, `2` async indexed `submitted=17, completed=17, dropped=0`) nhưng tụt `mean_top1_iou=0.5433` (`min=0.2503`); CPU `./ops/verify.sh` **`111 passed`** (`93` formatted, `35` mypy files) | `RTX 5060` (`8151 MiB`) + `i7-10700` | [wave9a_ceiling.json](./docs/benchmarks/wave9a_ceiling.json) |
| **Wave 9B Multi-Stream Dynamic `B=1..4` TRT, SQLite `NOT EXISTS` & `SmolVLM2` Pre-Quantized NF4 NVMe** (`eval/bench_wave9b_multistream.py`) | **Isolated `OWLv2@960×960` (`B=4` DAVIS, `b1_cap=1` vs `b4_cap=4`):** static `B=1` loop `91.04 ms` (`22.76 ms/img`) vs true 1-pass dynamic `B=4` **`91.17 ms`** (`22.79 ms/img`, **`1.00×`**, **`mean_top1_iou=1.0`** `min=1.0`, `4/4` top-1 label & count match `max_det_count_delta=0` — chứng minh RTX 5060 SM bão hòa ngay ở `B=1` với `3601` tokens, và engine dynamic không làm chậm `B=1`). **4-Stream Concurrent Pool Ablation (`800/800` frames tổng, `200f/cam` × `car-shadow`, `cows`, `bus`, `horsejump-high`):** `wave6_baseline` (`166.57 FPS` wall / `178.51 FPS` compute, `mean_batch_size=1.88`, `p95=93.876–104.798 ms`, peak `1109 MiB`) -> `wave9b_b1_async` (`502.04 FPS` wall / `556.62 FPS` compute, `mean_batch_size=3.727`, `p95=10.171–10.894 ms`, peak `1117 MiB`) -> **`wave9b_dynamic_b4_async`** **`539.38 FPS`** aggregate wall (**`3.24×`** vs W6 / **`1.07×`** vs `B=1 async`, `1.483 s`) / **`614.51 FPS`** aggregate compute (**`3.44×`** vs W6, `mean_compute=6.326–6.719 ms`, **`p95=8.573–10.033 ms`**), `mean_batch_size=4.0` (`44 -> 11` batches), `async_embed_totals` (`submitted=28, completed=28, dropped=0, failed=0, indexed_total=20`), `cross_camera_query_ok=true`, peak NVML **`1441 MiB <= 6656 MiB`** (`baseline=256 MiB`). **Read with the quality axis:** this is unpaced throughput. Summing `per_stream.*.keyframe_ground_calls` in the artifact, fresh detections were applied on **`28/800`** frames in this run, `22/800` in `wave9b_b1_async` and **`173/800`** in the sync `wave6_baseline`; so the `3.24×` is not a like-for-like speedup (the runs also differ in async embedding and CMC resolution), and that run measured no recall or detection age; the real-time measurement with both is in §2.8. The async runs in this artifact also predate the source-frame crop fix (see `LESSONS.md`), so their indexed embeddings were cropped from the wrong frame. **`SmolVLM2` Cold-Load (Isolated Fresh Subprocesses, `RTX 5060`):** HF on-the-fly NF4 **`73709.69 ms`** (`first_infer=6993.53 ms`, `warm_infer=349.43 ms`, `1918 MiB`) -> NVMe pre-quantized `data/models/smolvlm2_nf4` **`21891.31 ms`** (**`3.37×`**, `first_infer=2235.96 ms`, `warm_infer=357.79 ms`, `1898 MiB`, **`vqa_parity_ok=true`**, `verified=true`, `conf=0.9627` khớp tuyệt đối); CPU `./ops/verify.sh` **`115 passed`** (`95` formatted, `35` mypy files) | `RTX 5060` (`8151 MiB`) + `i7-10700` | [wave9b_multistream_and_vlm.json](./docs/benchmarks/wave9b_multistream_and_vlm.json) |

### 2.8. Real-time 4-camera run with a quality axis (the counterpart of the unpaced `539.38 FPS`)

`PYTHONPATH=. python -m eval.bench_wave9b_multistream --paced-fps 30`, `RTX 5060`, commit `0b1daa1`, clean tree. 4 DAVIS-2017 sequences (`car-shadow`, `cows`, `bus`, `horsejump-high`) played at `30 FPS` per camera (`120 FPS` offered, `600` frames per camera, `20 s`), 1-slot drop-oldest capture. Two runs per configuration, shown as `run 1 / run 2`. Artifacts: [wave9b_multistream_paced.json](./docs/benchmarks/wave9b_multistream_paced.json), [wave9b_multistream_paced_run2.json](./docs/benchmarks/wave9b_multistream_paced_run2.json).

| Configuration | Paced FPS processed (of `120` offered) | Frames dropped (of `2400`) | Fresh-detection Hz (4 cameras) | Detection age p95 | Box recall@0.5, all offered frames | Box recall@0.5, processed frames |
|---|---|---|---|---|---|---|
| Sync grounding, TRT `B=1` | `116.4 / 114.8` | `70 / 104` | `24.85 / 24.45` | **`137.7 / 138.1 ms`** | **`0.573 / 0.567`** | `0.582 / 0.581` |
| Async grounding, TRT `B=1` | `119.6 / 119.6` | `8 / 8` | `25.45 / 25.55` | `237.6 / 237.4 ms` | `0.532 / 0.531` | `0.535 / 0.533` |
| Async grounding, dynamic `B=4` (the `539 FPS` configuration) | `119.7 / 119.6` | `7 / 8` | `25.55 / 25.55` | `236.1 / 237.3 ms` | `0.541 / 0.535` | `0.544 / 0.538` |

> **How to read it.** `539.38 FPS` is unpaced throughput and is not a real-time capacity claim; in this run the input caps throughput at `120 FPS`. With live input, async grounding keeps almost every frame but its detections are about `100 ms` older at p95 and its box recall is about `3` points lower than sync. Recall is class-agnostic, on emitted track boxes against boxes of the DAVIS object masks. The aggregate is dominated by scene: `cows` and `bus` are above `0.98` in every configuration, `car-shadow` is `0.0` in every configuration including sync (no confirmed track on the car), and the fast-moving `horsejump-high` is where sync and async separate (`0.439` vs `0.362` at `B=4`, run 1). Four short sequences, two runs: this is a sanity-level quality axis, not a tracking benchmark.

### 2.9. Text -> moment retrieval and tracking quality on DAVIS-2017 val, before/after

`RTX 5060` + `i7-10700`, clean trees. **Before** = `b17c484` (the harness on top of `499cc44`, no runtime change). **After** = `7deeea4` for tracking and `dfd66fd` for retrieval (`7deeea4` changes only the async path). All 30 val videos, `15` dev / `15` test videos, split frozen before the first run ([split](./eval/davis_quality/split.json)); options were chosen on dev under a [rule committed before the first run](./eval/davis_quality/selection_rule.json) (`fcc14b9`), then test was run once per configuration.

> **Test was run a second time for the async path, only because of a bug fix.** The first run of the final configuration (`dfd66fd`) had object-motion compensation discarding camera zoom; code review found it, `7deeea4` fixes it, and the fixed-lag dev and test evaluations were re-run at that commit with nothing re-tuned. The numbers below are from the re-run. The first run is kept ([artifact](./docs/benchmarks/quality_tracking_test_final.json), [paired CIs](./docs/benchmarks/quality_tracking_test_final_vs_baseline.json)) and looked better at both lags (F1 delta `+0.047` / `+0.028`).

Reproduce: `PYTHONPATH=src:. python -m eval.bench_davis_tracking --split test --out <new.json>` and `python -m eval.bench_davis_retrieval --split test --threshold-from <dev.json> --out <new.json>`; paired CIs with `python -m eval.compare_davis_quality`.

**Tracking, test split** (`15` videos, class-agnostic CLEAR MOT matching at IoU `0.5`; `L` = frames between requesting detections and receiving them). Artifacts: [before](./docs/benchmarks/quality_tracking_test_baseline.json), [after](./docs/benchmarks/quality_tracking_test_final_zoomfix.json), [paired CIs](./docs/benchmarks/quality_tracking_test_final_zoomfix_vs_baseline.json).

| Metric | `L=0` (sync), before = after | `L=3` before | `L=3` after | `L=3` delta [95% CI] | `L=6` before | `L=6` after | `L=6` delta [95% CI] |
|---|---|---|---|---|---|---|---|
| Recall | `0.355` | `0.257` | `0.288` | `+0.031` [`+0.001`, `+0.069`] | `0.209` | `0.224` | `+0.015` [`-0.001`, `+0.053`] |
| Precision | `0.693` | `0.519` | `0.581` | `+0.063` [`+0.001`, `+0.179`] | `0.470` | `0.487` | `+0.017` [`-0.048`, `+0.082`] |
| F1 | `0.469` | `0.343` | `0.385` | `+0.042` [`+0.001`, `+0.096`] | `0.289` | `0.307` | `+0.018` [`-0.008`, `+0.062`] |
| False positives / frame | `0.270` | `0.409` | `0.356` | `-0.053` [`-0.130`, `0.000`] | `0.404` | `0.404` | `0.000` [`-0.070`, `+0.066`] |
| Identity switches | `2` | `2` | `2` | `0` | `2` | `2` | `0` |
| MOTA | `0.196` | `0.017` | `0.079` | `+0.062` [`+0.001`, `+0.138`] | `-0.028` | `-0.013` | `+0.015` [`-0.039`, `+0.093`] |

**Text -> moment retrieval, test split** (`30` positive queries against one index of all 30 videos; a moment hit needs the right video and IoU `>= 0.3` with a target object's GT box). Before and after are identical: the only default that changed affects async grounding, and indexing here is synchronous. Artifacts: [before](./docs/benchmarks/quality_retrieval_test_baseline.json), [after](./docs/benchmarks/quality_retrieval_test_final.json), [paired CIs](./docs/benchmarks/quality_retrieval_test_final_vs_baseline.json).

| | Video R@1 | Video R@5 | Moment R@1 | Moment R@5 | Moment MRR |
|---|---|---|---|---|---|
| Test (`30` queries) | `0.500` [`0.286`, `0.750`] | `0.633` [`0.407`, `0.846`] | `0.467` [`0.235`, `0.739`] | `0.500` [`0.256`, `0.778`] | `0.483` [`0.250`, `0.759`] |
| Dev (`32` queries, used for selection) | `0.688` | `0.938` | `0.500` | `0.562` | `0.534` |

"No confident match": the threshold on the top-1 calibrated score that admits `1/10` absent queries on dev (`0.00174`) admits **`5/10` absent queries on test** while accepting `76.7%` of positive queries (AUROC `0.767` on test vs `0.916` on dev). It does not transfer and is not a default.

**What was tried, on dev** (artifacts `docs/benchmarks/quality_*_dev_*.json`):

| Option | Dev result vs before | Default |
|---|---|---|
| `async_object_motion` | F1 `0.369 -> 0.381` at `L=3`, `0.310 -> 0.324` at `L=6`; MOTA `-0.065 -> -0.044`, `-0.126 -> -0.100` (re-measured at `7deeea4`, [artifact](./docs/benchmarks/quality_tracking_dev_final_zoomfix.json); selected on the pre-fix code and still passes the rule) | **on** in `PipelineConfig.for_open_vocab` |
| `class_aware_tracks` | F1 `0.4575 -> 0.4581` at `L=0`: `5` fewer false-positive boxes in one video, no recall change | off. Passed the rule, rejected by hand: it splits an object whose label oscillates between `cow` and `cattle` into two tracks (existing test), which this benchmark cannot see |
| `strip_leading_article` | MRR `0.534 -> 0.529`, video R@5 `0.938 -> 0.875`; mean F1 over lags `0.379 -> 0.387`, MOTA lower at all three lags | off (negative) |
| SigLIP 2 text templates | MRR `0.534 -> 0.446` (AUROC vs absent queries `0.916 -> 0.972`) | off (negative) |
| Track score = mean of top-3 observations | MRR `0.534 -> 0.538`, video R@5 `0.938 -> 0.906` | off (under the `+0.02` bar) |
| Lexical boost: probability `0.10`, logit `1` / `2` / `4` | MRR `0.534` for all four | off (no effect) |

> **How to read it.** Each split has 15 videos and there is no multiple-comparison correction. Tracking intervals are percentile bootstraps over videos. Retrieval intervals resample groups of queries that share the same set of target videos (`17` groups on test); a video can appear in more than one group, so they are not a bootstrap over independent videos. The test gain is concentrated: without `paragliding-launch` the `L=3` F1 delta falls from `+0.042` to `+0.017`, and without `car-roundabout` the `L=6` delta falls from `+0.018` to `-0.002`. The supported claim is an improvement at `L=3`; `L=6` is inconclusive on test. A fixed lag models detector latency deterministically; this is not a wall-clock streaming run. Object-motion compensation costs `5.74 ms` mean / `13.71 ms` p95 per applied async result, measured at `480p` with `4.1` boxes per call on average on the `i7-10700` (`7deeea4`, [artifact](./docs/benchmarks/quality_object_motion_latency_zoomfix.json)); it runs per box and is not capped, so crowded or larger frames will cost more, and end-to-end FPS was not re-measured. Queries and their target object ids were written by Claude and are not human-verified. DAVIS annotates foreground objects only, so tracks and retrievals on unannotated objects count as errors. The 15-prompt index vocabulary was chosen to cover DAVIS categories, so these numbers do not measure detection of unknown classes.

### 2.10. Folder demo, one end-to-end check on the `RTX 5060` (functional, not a benchmark)

Code at `b7ab047`, `RTX 5060`, WSL2, weights already in the Hugging Face cache. `$DAVIS` is `DAVIS/JPEGImages/480p`, `$PY` is an interpreter with the `gpu` extra. No artifact is committed: the videos and the index live under the gitignored `data/`.

```bash
mkdir -p data/demo-videos
for s in dog cows horsejump-high bus; do
  ffmpeg -framerate 24 -i $DAVIS/$s/%05d.jpg -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" \
    -c:v libx264 -pix_fmt yuv420p data/demo-videos/$s.mp4
done
# first run; stopped with SIGTERM after the queries below, then run again unchanged
PYTHONPATH=src:. $PY -u ops/demo_server.py --videos data/demo-videos --port 18088
curl -s localhost:18088/api/v1/query -H 'Content-Type: application/json' \
  -d '{"query_text": "a horse jumping over a fence", "top_k": 3, "deduplicate_tracks": true}'
curl -s -G localhost:18088/api/v1/observations/thumbnail \
  --data-urlencode 'uid=horsejump-high.mp4:1:15' -o horse.jpg
```

Observed:

- First run printed `4 indexed now, 0 reused` (`21` observations). Per-file indexing times it printed, one run, model loading excluded: bus `80` frames `2.0 s`, cows `104` frames `1.4 s`, dog `60` frames `1.1 s`, horsejump-high `50` frames `0.7 s`.
- Top-1 results (track range, best frame):

| Query | File | Track range | Best match | Label | Cosine |
|---|---|---|---|---|---|
| `a dog` | `dog.mp4` | `0.000-2.208 s` | frame `18` (`0.750 s`) | dog | `0.108` |
| `a horse jumping over a fence` | `horsejump-high.mp4` | `0.000-2.000 s` | frame `15` (`0.625 s`) | horse | `0.148` |
| `a bus on the street` | `bus.mp4` | `0.000-2.750 s` | frame `49` (`2.042 s`) | bus | `0.137` |
| `a cow` | `cows.mp4` | `0.000-3.750 s` | frame `15` (`0.625 s`) | cow | `0.140` |

- The served thumbnails for the dog, horse and bus rows were opened and show that dog, that horse over the fence and that bus. All `21` stored thumbnails were also compared with the crop cut from the mp4 at their row's `frame_idx` and box: same shape, largest mean absolute pixel difference `3.69/255` (JPEG).
- The search page at `/` was loaded in headless Chromium and showed the cards with thumbnails and time ranges.
- Second run printed `0 indexed now, 4 reused` and never loaded OWLv2. The top-3 results of all four queries were identical to the first run, and the four top-1 thumbnails were byte-identical.
- Not covered: a fresh clone through `uv run --extra gpu` including package and weight downloads, long videos, and retrieval quality (see §2.9 for that).

### 2.11. Detection recall: admitting low-score boxes by OWLv2 objectness

`RTX 5060` + `i7-10700`, clean trees. DAVIS-2017 trainval, `480p`, all frames, the 15-prompt vocabulary of §2.9, class-agnostic matching at IoU `0.5`; `L` = frames between requesting detections and receiving them. Protocol: `50` dev videos (all of val plus train videos related to val) and `28` held-out test videos, [frozen before any model ran on the test videos](./eval/davis_quality/split_recall.json) (`dd77888`); [selection rule](./eval/davis_quality/selection_rule_recall.json) committed before any arm was compared (`33d4c9b`); [selected configuration](./eval/davis_quality/selected_recall.json) committed before the test run (`186d39c`). Each configuration was run on the test videos once to produce the result below; after code-review fixes both were re-run at `d215e6b` as verification only, with nothing re-tuned, and reproduce every per-video count at both lags ([default profile](./docs/benchmarks/recall_tracking_test_default_verify.json), [search profile](./docs/benchmarks/recall_tracking_test_search_verify.json)).

> **Update, section 2.15:** objectness recovery became part of `for_open_vocab` once a vocabulary-competition filter removed most of its false tracks; the paragraph below and the tables of this section describe the state and the numbers *before* that, and the profile that was then called `default` is `for_open_vocab_classic` now.

**The result is an opt-in profile, not a default.** `PipelineConfig.for_open_vocab` is unchanged. `PipelineConfig.for_open_vocab_search` turns on objectness recovery, keyframe interval `3` and four-hit confirmation, and only folder ingest uses it. It raises false tracks for prompted classes that are not in the video (measured below), and four-hit confirmation delays short tracks or drops them, which is the wrong trade for live monitoring.

**Where recall was lost before the change** (dev, synchronous; `33d4c9b`, [artifact](./docs/benchmarks/recall_funnel_dev.json); stages are switched on top to bottom):

| Stage | Recall | Precision | Recall lost here |
|---|---|---|---|
| OWLv2 boxes with score `>= 0.05`, no NMS | `0.857` | `0.055` | `14.3` points never localised |
| + adapter NMS and area filter | `0.781` | `0.116` | `7.6` |
| + score `>= 0.10` | `0.750` | `0.177` | `3.1` |
| + score `>= 0.18` (grounding threshold, `tracker.conf_low`) | `0.549` | `0.377` | **`20.1`** |
| + tracker: matching, dedup, spawn guard (spawn at `0.18`, instant confirmation) | `0.539` | `0.374` | `1.0` |
| + spawn threshold `0.30` | `0.340` | `0.530` | **`19.9`** |
| + two-hit confirmation | `0.327` | `0.564` | `1.3` |
| + keyframe interval `5` with adaptive stride | `0.291` | `0.622` | `3.6` |
| + motion gate (= old defaults) | `0.291` | `0.632` | `0.0` |

Class handling is not a factor: removing cross-class NMS at `0.18` changes recall by `+0.5` points, `class_aware_tracks` by `-0.1`.

**The search profile.** `PipelineConfig.objectness_recovery` ([code](./src/ov_analytics/pipeline/objectness_recovery.py)): the adapter reports the probability of OWLv2's objectness head for each box. A box with class score in `[0.10, 0.18)` and objectness `>= 0.20` may extend an existing track; the box with the highest objectness in a frame (or within `3%` of it) may start a tentative track from class score `0.10`. No box that reached the tracker before is removed or weakened. Selected together with it: keyframe interval `3`, four-hit confirmation. No tracker or SDK change. The raised score a box is promoted with is tracker input only: emitted tracks and index rows keep the detector's class score, and recovered detections are marked (`recovered_track_ids`, `QueryMatch.recovered`).

**Held-out test**, `28` videos, `1962` frames, `4841` GT boxes, `186d39c`. Artifacts: [before](./docs/benchmarks/recall_tracking_test_baseline.json), [after](./docs/benchmarks/recall_tracking_test_selected.json), [paired CIs](./docs/benchmarks/recall_tracking_test_selected_vs_baseline.json) (bootstrap over videos).

| Metric | `L=0` before | `L=0` after | `L=0` delta [95% CI] | `L=3` before | `L=3` after | `L=3` delta [95% CI] |
|---|---|---|---|---|---|---|
| Recall | `0.084` | **`0.266`** | `+0.183` [`+0.121`, `+0.256`] | `0.066` | **`0.206`** | `+0.141` [`+0.092`, `+0.198`] |
| Precision | `0.387` | `0.588` | `+0.201` [`+0.083`, `+0.421`] | `0.329` | `0.491` | `+0.163` [`+0.046`, `+0.390`] |
| F1 | `0.137` | `0.367` | `+0.229` [`+0.143`, `+0.334`] | `0.109` | `0.290` | `+0.181` [`+0.112`, `+0.265`] |
| False positives / frame | `0.327` | `0.460` | `+0.134` [`+0.039`, `+0.242`] | `0.330` | `0.527` | `+0.196` [`+0.084`, `+0.319`] |
| ID switches / 1k GT | `0.00` | `0.62` | `+0.62` [`0.00`, `+1.70`] | `0.00` | `0.41` | `+0.41` [`0.00`, `+1.11`] |
| MOTA | `-0.049` | `0.079` | `+0.128` [`+0.058`, `+0.208`] | `-0.068` | `-0.008` | `+0.061` [`-0.004`, `+0.125`] |

At `L=0` recall rose on `22` of the `28` videos and fell on `2`; with any single video left out the recall delta stays `>= +0.172`. Recall, precision and F1 pass the committed test rule. The configuration was made the `for_open_vocab` default in `deeaecc` and that was reverted after review (`a51a716`), for the reasons above.

> **Disclosure.** The frozen selection rule required "existing unit and integration tests pass unmodified". That held while the change was behind a flag, but the default flip in `deeaecc` passed only after editing an existing test (`test_tracking_upgrades.py`) to pin recovery off, so the criterion was bypassed at that point. With the profile opt-in, that file is back to its original content and passes unmodified.

**False tracks for classes that are not in the video.** Matching above is class-agnostic, so a track on a real object under the wrong label counts as correct. Held-out `28` videos, `1962` frames, prompted only with 10 classes that are not in them, so every emitted box is false (`d215e6b`, synchronous, [artifact](./docs/benchmarks/recall_absent_prompts_test.json)):

| Configuration | False boxes / frame | False tracks | Videos with a false track |
|---|---|---|---|
| Default profile | `0.009` | `1` | `1` |
| Search profile | **`0.049`** | **`6`** | **`6`** |
| Search profile with recovery off | `0.007` | `1` | `1` |

The increase comes from objectness recovery, not from the keyframe interval or the confirmation length. On the 15 dev videos of §2.9 the same check gave `0.063 -> 0.195` false boxes per frame and `1 -> 4` tracks (`e25fdbe`, [artifact](./docs/benchmarks/recall_absent_prompts_dev.json)).

**Dev** (`50` videos, used for selection; `585144c`). Rows below the first two are ablations or rejected arms; artifacts `docs/benchmarks/recall_tracking_dev_*.json`, [paired CIs for the selected arm](./docs/benchmarks/recall_tracking_dev_selected_vs_baseline.json).

| Configuration | `L=0` recall | `L=0` precision | `L=0` F1 | `L=3` recall | `L=3` precision | Outcome |
|---|---|---|---|---|---|---|
| Default profile | `0.291` | `0.632` | `0.398` | `0.212` | `0.504` | baseline |
| Recovery (`0.97`), interval `3`, `4` hits | **`0.427`** | `0.667` | `0.520` | `0.290` | `0.510` | **selected** |
| Recovery (`0.95`), interval `3`, `4` hits | `0.429` | `0.660` | `0.520` | `0.294` | `0.508` | eligible, tied, lower F1 |
| Recovery (`0.97`), interval `5`, `3` hits | `0.399` | `0.657` | `0.497` | `0.279` | `0.508` | eligible, lower recall |
| Recovery (`0.90`), interval `3`, `4` hits | `0.440` | `0.624` | `0.516` | `0.299` | `0.477` | rejected: precision |
| Recovery (`0.95`), interval `2`, `4` hits | `0.454` | `0.654` | `0.536` | `0.275` | `0.475` | rejected: precision at `L=3` |
| No recovery, interval `3`, `4` hits | `0.296` | `0.668` | `0.411` | `0.212` | `0.536` | ablation: stride alone gains nothing |
| No recovery, `conf_low` `0.12`, spawn `0.22` | `0.358` | `0.450` | `0.399` | `0.252` | `0.349` | ablation: lower thresholds alone cost precision |

On the 15-video dev half of §2.9 (the `0.402` reference) the selected arm is recall `0.450`, precision `0.542` (before `0.402` / `0.531`): the target of `0.60` recall on that set was **not** reached.

**Text -> moment retrieval, in-sample.** These numbers are not held-out evidence and are not part of the result above: all 30 indexed videos belong to the dev split the configuration was selected on, and retrieval on this same index (dev queries) was one of the selection gates. Only the 30 query strings in the first three rows were unused during selection. Artifacts `docs/benchmarks/recall_retrieval_*.json`, [paired CIs](./docs/benchmarks/recall_retrieval_test_selected_vs_baseline.json).

| Queries (same in-sample index) | Video R@1 | Video R@5 | Moment R@1 | Moment R@5 | Moment MRR |
|---|---|---|---|---|---|
| 30 test-half queries, default profile | `0.500` | `0.633` | `0.467` | `0.500` | `0.483` |
| 30 test-half queries, search profile | `0.800` | `0.900` | `0.733` | `0.767` | `0.755` |
| Delta [95% CI] | `+0.300` [`+0.067`, `+0.552`] | `+0.267` [`+0.042`, `+0.500`] | `+0.267` [`+0.043`, `+0.516`] | `+0.267` [`+0.039`, `+0.517`] | `+0.272` [`+0.061`, `+0.519`] |
| 32 dev-half queries (a selection gate), default -> search | `0.688 -> 0.844` | `0.938 -> 0.969` | `0.500 -> 0.500` | `0.563 -> 0.625` | `0.534 -> 0.558` |

**Cost of the search profile.** Grounding calls rise by `39%`. TensorRT FP16 path (OWLv2 + SigLIP 2 vision), one stream, synchronous grounding and embedding, `955` frames, median of `3` interleaved repeats, `7ede3bd` ([artifact](./docs/benchmarks/recall_latency_dev_selected.json); the old defaults measured alone before any change: [artifact](./docs/benchmarks/recall_latency_baseline.json)):

| | Grounding calls / frame | p50 | p95 | Mean | FPS |
|---|---|---|---|---|---|
| Default profile | `0.261` | `5.19 ms` | `34.45 ms` | `12.01 ms` | `83.3` |
| Search profile | `0.363` | `5.40 ms` | `36.47 ms` | `14.97 ms` | `66.8` |

These are unpaced single-stream numbers, measured before the raw-score fix. No paced or multi-stream run (§2.8) was done with the search profile, so they say nothing about live capacity.

> **How to read it.** DAVIS annotates foreground objects only, so precision is a lower bound, and the rule "only the most object-like low-score box may start a track" suits videos with a few salient objects; crowded test videos gained little (`schoolgirls` `+0.01` recall, `longboard` `0.00`). Accuracy was measured with OWLv2 in PyTorch BF16; the TensorRT engine was used for latency only. The test videos are harder than dev (baseline recall `0.084` vs `0.291`), so absolute levels do not transfer between the two. Twelve trainval videos whose main objects are outside the 15-prompt vocabulary are in neither split. The mechanism was found by exploring the dev videos; only the held-out numbers are unbiased for it.

Reproduce: `PYTHONPATH=src:. python -m eval.bench_davis_tracking --split test --split-file eval/davis_quality/split_recall.json --lags 0 3 --out <new.json>` runs the default profile; add `--profile search` for the search profile.

### 2.12. OWLv2 inference latency on TensorRT, and a detector bake-off

`RTX 5060` + `i7-10700`, WSL2, clean trees (every artifact records its Git SHA). Split: the `50` dev / `28` test videos of §2.11. [Selection rule](./eval/davis_quality/selection_rule_infer.json) committed before any candidate engine or detector was run on dev (`6371e60`); [selected arms](./eval/davis_quality/selected_infer.json) committed before the test run (`5947a2d`); each arm was run on test once.

**Where the time goes, before any change** (`0610b61`, [artifact](./docs/benchmarks/infer_profile_baseline.json); `300` frames, `15` prompts, FP16 engine, square `960x960`). Stage times come from a second pass that synchronises the device around each stage.

| Stage of `ground()` | p50 | p95 |
|---|---|---|
| Vision engine incl. box head | `20.05 ms` | `20.23 ms` |
| HuggingFace post-processor | `0.79 ms` | `0.95 ms` |
| Class head | `0.68 ms` | `0.84 ms` |
| H2D + resize + pad + normalise (GPU) | `0.60 ms` | `0.66 ms` |
| Objectness head | `0.50 ms` | `0.54 ms` |
| Device-to-host copy + detection objects | `0.22 ms` | `0.28 ms` |
| NMS | `0.12 ms` | `0.32 ms` |
| Text embeddings (cached) | `0.02 ms` | `0.03 ms` |
| Unattributed | `0.41 ms` | `0.57 ms` |
| **Total, synchronised / as called** | **`23.42` / `23.00 ms`** | `24.10` / `23.76 ms` |

The engine alone takes `20.45 ms` p50 by CUDA events, and one call contains `12` implicit torch synchronisation points. JPEG decoding happens before `ground()` (`6.92 ms` p50 in this run).

**What changed.**

1. The objectness head runs only if a pipeline with objectness recovery asked for it. `ground()` p50 `23.58 -> 23.01 ms` (600 frames, 5 interleaved repeats), boxes, scores and labels bitwise equal on all 600 frames (`fe11c3f`, [artifact](./docs/benchmarks/infer_latency_objectness.json)).
2. **New default on a TensorRT engine:** engine, class head and box decoding run back to back and come back in one device-to-host copy. Bitwise equal to the previous path on all `3362` dev frames. No engine, no CUDA or a failure in this path means the previous path is used.
3. **Opt-in `cuda_graph=True`:** the same work as a CUDA graph, also bitwise equal. Not a default: see the thread test below.
4. **Opt-in variable-height engine** (`python -m eval.build_owlv2_rect_engines`, then `engine=owlv2_vision_rect_fp16.engine`, `rect_margin_rows=8`): OWLv2 pads a landscape frame with gray to a square, which for `854x480` is `26` of `60` patch rows. This engine is given the image rows plus `8` rows of padding. **Outputs change.**
5. **Opt-in `box_precision="fp32"`:** boxes are otherwise decoded in BF16. No measurable effect on tracking accuracy.

**Latency on the shipped code**, interleaved frame by frame, all `3362` dev frames, median of `3` repeats (`866dc3f`, [square](./docs/benchmarks/infer_latency_final_square.json), [variable-height](./docs/benchmarks/infer_latency_final_rect8.json)). The two groups are separate runs.

| `ground()`, 15 prompts | p50 | p95 | Mean | Outputs |
|---|---|---|---|---|
| Square FP16, before | `23.96 ms` | `24.74 ms` | `24.01 ms` | reference |
| Square FP16, **default now** | **`22.29 ms`** | `22.82 ms` | `22.33 ms` | bitwise equal, `3362/3362` frames |
| Square FP16, `cuda_graph` | `21.85 ms` | `22.38 ms` | `21.89 ms` | bitwise equal, `3362/3362` frames |
| Variable-height, previous host path | `16.25 ms` | `17.83 ms` | `16.43 ms` | changed by the engine |
| Variable-height, default host path | **`14.52 ms`** | `15.72 ms` | `14.64 ms` | bitwise equal to the row above |
| Variable-height, `cuda_graph` | `14.06 ms` | `15.13 ms` | `14.17 ms` | bitwise equal to the row above |

The `< 15 ms` p50 target is reached only with the opt-in engine. On the square engine the vision engine alone is over `20 ms`.

**Hot path**, `HotPathPipeline`, default profile, the `955`-frame protocol of §2.11, synchronous grounding and embedding, median of `3` repeats (`866dc3f`, [artifact](./docs/benchmarks/infer_latency_hot_path_final.json)):

| Grounder | `ground()` p50 in the pipeline | ms/frame p50 | ms/frame p95 | ms/frame mean | FPS |
|---|---|---|---|---|---|
| Square, before | `23.78` | `5.56` | `32.98` | `11.94` | `83.8` |
| Square, default now | `22.00` | `5.53` | `31.18` | `11.46` | `87.2` |
| Variable-height | `14.42` | `5.55` | `23.23` | `9.47` | `105.6` |
| Variable-height, `cuda_graph` | `13.88` | `5.53` | `22.65` | `9.30` | `107.6` |

Grounding runs on `26%` of frames, so the p50 frame does not move.

**Why CUDA graphs are opt-in.** A graph is captured lazily on the first frame of a new shape or prompt count. With a second thread running PyTorch SigLIP 2 and calling `torch.cuda.synchronize()`, that thread raised `cudaErrorStreamCaptureUnsupported` within `8 s`. The default path ran `60 s` next to the same thread (`1172` calls, `293` per-shape setups) and `60 s` next to SigLIP 2 on TensorRT with no error in either thread and no differing output (`9d5be92`, [artifact](./docs/benchmarks/infer_fast_path_threads.json)).

**OWLv2 variants on dev** (`50` videos, default profile, synchronous; deltas against the square FP16 engine at recall `0.280`, precision `0.628`, `0.028` false boxes/frame under absent-class prompts; paired bootstrap over videos). Latency is from the selection runs, which used the CUDA-graph path ([run 1](./docs/benchmarks/infer_latency_dev_variants.json), [run 2 for margin 8](./docs/benchmarks/infer_latency_dev_rect8.json)); accuracy artifacts `docs/benchmarks/infer_tracking_dev_*.json`, `infer_absent_dev_*.json`.

| Variant | p50 | Recall delta [95% CI] | Precision delta [95% CI] | Absent false boxes/frame | Rule |
|---|---|---|---|---|---|
| Square, FP32 boxes | `21.65` | `+0.001` [`-0.002`, `+0.003`] | `+0.001` [`-0.003`, `+0.008`] | `0.028` | **selected** |
| Margin 0 | `10.82` | `+0.003` [`-0.006`, `+0.014`] | `-0.005` [`-0.0305`, `+0.013`] | not run | fails: precision interval below `-0.030` |
| Margin 0, FP32 boxes | `10.75` | `+0.003` [`-0.007`, `+0.014`] | `-0.004` [`-0.0301`, `+0.013`] | not run | fails: precision interval below `-0.030` |
| Margin 4 | `12.56` | `-0.002` [`-0.005`, `+0.002`] | `-0.002` [`-0.028`, `+0.014`] | `0.037` | fails: absent limit `0.033` |
| Margin 8 | `13.80` | `+0.002` [`-0.001`, `+0.006`] | `+0.003` [`-0.010`, `+0.015`] | `0.035` | fails: absent limit `0.033` |
| Margin 0, INT8 MLP | `9.00` | **`-0.030`** [`-0.051`, `-0.013`] | `+0.087` [`+0.034`, `+0.151`] | not run | fails: recall |
| Margin 0, FP8 MLP | `9.83` | **`-0.026`** [`-0.043`, `-0.011`] | `+0.033` [`-0.027`, `+0.116`] | not run | fails: recall |

Margin 8 was added after the other margins had been scored on dev, under the unchanged rule. INT8 and FP8 were calibrated on 24 dev frames (in-sample). No variant under 15 ms passed the whole rule, so none is a selected configuration.

**Held-out test**, `28` videos, `1962` frames, once per arm (`5947a2d`; artifacts `docs/benchmarks/infer_tracking_test_*.json`, `infer_absent_test_*.json`). Margin 8 was declared before the run as a report-only arm that could not become selected or a default.

| | Square FP16 | Margin 8, `L=0` delta [95% CI] | FP32 boxes (selected), `L=0` delta [95% CI] |
|---|---|---|---|
| Recall, `L=0` | `0.078` | `+0.006` [`-0.001`, `+0.018`] | `-0.000` [`-0.001`, `+0.000`] |
| Precision, `L=0` | `0.400` | `+0.020` [`-0.010`, `+0.061`] | `-0.000` [`-0.005`, `+0.005`] |
| F1, `L=0` | `0.130` | `+0.010` [`-0.000`, `+0.027`] | `-0.001` [`-0.002`, `+0.000`] |
| Recall, `L=3` | `0.066` | `+0.004` [`-0.001`, `+0.015`] | `-0.000` [`-0.001`, `+0.001`] |
| Precision, `L=3` | `0.367` | `+0.017` [`-0.014`, `+0.055`] | `-0.010` [`-0.037`, `+0.002`] |
| F1, `L=3` | `0.111` | `+0.006` [`-0.001`, `+0.023`] | `-0.001` [`-0.003`, `+0.001`] |
| Absent-class false boxes/frame (tracks) | `0.0087` (`1`) | `0.0082` (`2`) | `0.0087` (`1`) |

On held-out videos margin 8 shows no accuracy loss that these intervals can see, and the absent-class increase seen on dev did not repeat in boxes (one more track). The selected FP32-box variant is a null result.

**Detector bake-off**, dev split, `3362` frames, same 15 prompts, same NMS, class-agnostic matching at IoU `0.5` without the tracker ([comparison](./docs/benchmarks/infer_bakeoff_dev.json), per-detector runs and operating curves in `docs/benchmarks/infer_bakeoff_dev_*.json`). `P0 = 0.397` is the precision of OWLv2-base at its pipeline threshold `0.18`. Prompts are formatted as each model card does: bare class names for OmDet-Turbo (`person`), phrases with articles for the others (`a person`). Every model is Apache-2.0 at the revision recorded in its artifact. Latency is one non-interleaved pass on the stated runtime; TensorRT and PyTorch rows are not like for like. Device memory is the increase in device-wide memory in use, including allocator caches.

| Detector | Runtime | Recall @ `P0` | Delta vs reference [95% CI] | Absent false boxes/frame at that threshold | `ground()` p50 / p95 ms | Device MiB | Rule |
|---|---|---|---|---|---|---|---|
| OWLv2-base (reference) | TRT FP16 | `0.519` | reference | `0.086` | `25.1` / `46.8` | `508` | reference |
| OWLv2-base | PyTorch BF16 | `0.502` | `-0.018` [`-0.025`, `+0.010`] | `0.084` | `41.0` / `63.1` | `480` | no gain |
| OWLv2-large-patch14 | PyTorch BF16 | `0.355` | `-0.164` [`-0.252`, `-0.026`] | `0.011` | `167.7` / `271.3` | `1110` | worse |
| **OmDet-Turbo Swin-T** | PyTorch BF16 autocast | **`0.708`** | **`+0.189`** [`+0.017`, `+0.443`] | `0.087` | `102.3` / `123.9` | `702` | **passes all four** |
| MM-Grounding-DINO tiny | PyTorch BF16 autocast | `0.656` | `+0.137` [`-0.082`, `+0.414`] | `0.711` | `263.5` / `407.1` | `5766` | fails: interval, absent |
| LLMDet tiny | PyTorch BF16 autocast | `0.609` | `+0.090` [`-0.157`, `+0.387`] | `1.394` | `243.8` / `270.5` | `2984` | fails: interval, absent |

> **History.** The first version of this section said no detector passed. That was a harness bug: OmDet-Turbo was sent `a person` where its model card uses `person`, and with the article it emitted `0.931` false boxes/frame under absent-class prompts and failed that criterion. An independent reviewer found it and showed that changing only the prompt format reverses the verdict. The wrong run is kept ([run](./docs/benchmarks/infer_bakeoff_dev_omdet_turbo_tiny_article_prompts.json), [comparison](./docs/benchmarks/infer_bakeoff_dev_article_prompts.json)). The rule was not changed. MM-Grounding-DINO and LLMDet were checked and already received token for token what their cards produce, so they were not re-run.

**OmDet-Turbo on the held-out test**, `28` videos, `1962` frames, once, frozen in `3eada84` before it saw a test video ([detector level](./docs/benchmarks/infer_bakeoff_test.json), [pipeline paired CIs](./docs/benchmarks/infer_tracking_test_omdet_vs_reference.json)). Thresholds from dev: OWLv2 `0.18`, OmDet-Turbo `0.361`. In the pipeline its scores are mapped onto OWLv2's scale with two anchors fixed from dev. The OWLv2 pipeline columns are the reference runs of the first test run above (`5947a2d`), not re-run.

| Held-out test | OWLv2-base | OmDet-Turbo | Delta [95% CI] |
|---|---|---|---|
| Detector recall | `0.297` | `0.673` | **`+0.376`** [`+0.258`, `+0.488`] |
| Detector precision | `0.312` | `0.464` | `+0.152` [`+0.016`, `+0.329`] |
| Detector absent false boxes/frame | `0.123` | `0.029` | `-0.094` [`-0.233`, `+0.008`] |
| Pipeline recall, `L=0` | `0.078` | `0.581` | `+0.504` [`+0.418`, `+0.595`] |
| Pipeline precision, `L=0` | `0.400` | `0.637` | `+0.237` [`+0.009`, `+0.527`] |
| Pipeline F1, `L=0` | `0.130` | `0.608` | `+0.478` [`+0.343`, `+0.615`] |
| Pipeline false positives/frame, `L=0` | `0.288` | `0.816` | `+0.529` [`-0.049`, `+1.410`] |
| Pipeline recall, `L=3` | `0.066` | `0.511` | `+0.445` [`+0.365`, `+0.528`] |
| Pipeline precision, `L=3` | `0.367` | `0.575` | `+0.207` [`-0.010`, `+0.496`] |
| Pipeline F1, `L=3` | `0.111` | `0.541` | `+0.430` [`+0.307`, `+0.551`] |
| Pipeline false positives/frame, `L=3` | `0.278` | `0.933` | `+0.655` [`+0.079`, `+1.510`] |
| Pipeline absent false boxes/frame | `0.009` | `0.000` | `-0.009` [`-0.027`, `0.000`] |

**Read the pipeline F1 `0.130 -> 0.608` as an operating-point effect.** The gap is largely produced by the default profile: its tracker activates tracks at `0.30`, where OWLv2's test detector recall is `0.086`, while OmDet-Turbo at the raw score that is mapped to `0.30` (`0.585`) has recall `0.590` (both from the per-video counts in the `3eada84` test artifacts [OWLv2](./docs/benchmarks/infer_bakeoff_test_owlv2_base_trt.json), [OmDet-Turbo](./docs/benchmarks/infer_bakeoff_test_omdet_turbo_tiny.json)). It must not be quoted as a general detector gain; the detector-level rows above compare the two at their dev-chosen thresholds. An independent reviewer re-ran all `28` test videos at lags `0` and `3` from empty caches and got identical per-sequence counts.

It holds on the criteria frozen for test (recall interval above zero, precision not lower beyond noise, absent-class boxes within `+0.02`). It is selectable as an **opt-in** grounder, `ov_analytics.adapters.create_open_vocab_grounder("omdet-turbo")`; the default is still OWLv2. What it costs, on the same test run: `ground()` p50 `102.5 ms` / p95 `126.4 ms` in PyTorch against `24.9` / `44.1 ms` for OWLv2 on TensorRT, `+702` against `+508 MiB` of device memory, and `timm`, which this project does not depend on. In the pipeline it also emits more false positives per frame (on dev at `L=0`, `+0.509` [`+0.166`, `+0.925`]). It reports no objectness, so the search profile's recovery does nothing with it. The `L=3` rows deliver detections 3 frames late for both detectors and do not model OmDet's higher latency.

**Fixes to the default path after independent review.** (1) Each prompt count had its own TensorRT execution context. Against `7328b69`, three alternated fresh processes per arm: device memory added after seeing 7 counts `446 -> 2 MiB` (base `0`), and p50 when cycling through 7 counts `122.6 -> 22.0 ms` (base `23.4`) ([before](./docs/benchmarks/infer_fix_prompt_counts_before.json), [after](./docs/benchmarks/infer_fix_prompt_counts_after.json)). (2) With a `thread_local` CUDA-graph capture open in another thread, a seventh prompt count, a seventh input shape and `close()` each invalidated that capture. Waiting on the executor's stream instead of the device fixed only the first ([intermediate](./docs/benchmarks/infer_fix_capture_stream_sync_only.json)); destroying a TensorRT context also invalidates it, so contexts are now recycled. All three pass ([before](./docs/benchmarks/infer_fix_capture_before.json), [after](./docs/benchmarks/infer_fix_capture_after.json)). `Owlv2Adapter.unload()` still calls `torch.cuda.empty_cache()`, as it did at `7328b69`, and was not part of this test. (3) After both fixes the default path is still bitwise equal to the `7328b69` adapter on all `3362` dev frames, p50 `24.55 -> 22.25 ms` interleaved, median of 3 ([artifact](./docs/benchmarks/infer_fix_equivalence_vs_7328b69.json)). (4) Recycled contexts at first kept their activation memory. Contexts now use a buffer owned by the input shape, freed by `unload()`, and the small spare contexts are destroyed by `runner.close()`; `unload()` and grounding still destroy none. Variable-height engine, two adapters on one runner, 10 input shapes each, memory held relative to the open runner: after `unload()` of both, `78 MiB` at `429fe28` (contexts destroyed), `860 MiB` at `9ef359b`, `92 MiB` at `010923c` (12 spares kept for reuse); after `runner.close()`, `-178`, `+796` and `-178 MiB` (negative because closing also frees the engine), with `0`, `12` and `0` spares left; one process per revision ([artifact](./docs/benchmarks/infer_fix_unload_memory.json)). `runner.close()` destroys TensorRT objects and should not be called while another thread has a capture open.

**Fix from the third review round.** The wrapper `_spare_contexts` puts on `runner.close` held the runner strongly, a reference cycle, so a runner dropped without `close()` kept its TensorRT engine until the cyclic collector ran; it now holds a `weakref`. With the collector disabled, a dropped runner's device memory after unloading ten shapes was `354 -> 92 MiB` (`fc2ae27` against the fix), outputs bitwise equal on `120` dev frames at two prompt counts on both engines, and a `thread_local` capture open in a second thread survived a new prompt count, input shape and `close()` ([artifact](./docs/benchmarks/infer_fix_runner_refcount.json)).

> **Not measured.** TensorRT builds of the non-OWLv2 detectors; input resolutions or prompt formats other than each model's published default; the variable-height engine on portrait video (it falls back to all 60 rows) or on aspect ratios other than those in DAVIS 480p (`48` of the `50` dev videos are `854x480`); batched (`ground_batch`) calls on the new paths; multi-stream or paced runs; the search profile on the new paths; any GPU other than the RTX 5060.

### 2.13. CPU edge detector: a text-conditioned student against the shipped OWL-ViT grounder

`i7-10700` (8 cores / 16 threads), WSL2, `RTX 5060` used only for teacher labelling, training and the SigLIP 2 embeddings of accuracy runs. Split: the `50` dev / `28` test videos of §2.11. [Selection rule](./eval/davis_quality/selection_rule_cpu_edge.json) committed before any CPU arm was run (`7ad8443`); [freeze](./eval/davis_quality/selected_cpu_edge.json) committed before any test video was read (`d93d1b1`); each test run was done once.

**What the baseline is.** The CPU grounder in `wave9a_ceiling.json` is `google/owlvit-base-patch32` (OWL-ViT v1 base/32, `768x768`, OpenVINO FP32), **not OWLv2**; OWLv2 only ever ran on the GPU in this repository. Every "OWLv2" in this section that sits next to a CPU number is a misnomer from the task description. Measured now, same IR: interleaved `ground()` p50 `335.46 ms` / p95 `385.34 ms` (8 inference threads, hyper-threading off, `3` repeats, `200` dev frames, nothing else running), **`2.37` detector results/s** on a `30 fps` paced stream through `HotPathPipeline` (`60 s`, median of `3`, async grounding and SigLIP 2 embedding on OpenVINO CPU; [latency](./docs/benchmarks/cpu_edge_latency.json), [paced](./docs/benchmarks/cpu_edge_paced.json)). Its prompts are passed as the pipeline gives them (`a person`); the model card writes `a photo of a person`, and both were measured on dev: Recall* `0.673` as shipped, `0.670` with the card format, so the shipped format is the comparison baseline B.

**The student.** `D-FINE-N` (Apache-2.0, COCO head, `4M` parameters) with every class head replaced by a projection into the text space of the OWL-ViT text encoder: class scores are dot products with prompt embeddings, so **prompts enter at run time as text** (the text encoder runs once per new prompt set; no torch at run time). It is open-vocabulary only as far as its training names reach: it was given `213` names (`80` COCO with at least `51` boxes each, `133` distilled with the coverage below), and **all `15` DAVIS prompts are among them** (`9` COCO, `6` distilled: camel, goat, pig, fish, box, gun), so the DAVIS numbers below say nothing about names it never saw. `24` names (deer, monkey, ..., wheel) were kept out of training on purpose, and **the student mostly does not detect them**: on LVIS v1 val (COCO val2017 images; `400` images with at least one box of the set; class-aware, federated AP50; one run; categories with `>= 10` boxes; [artifact](./docs/benchmarks/cpu_edge_open_vocab.json)) the `10` scored unseen names (`candle`, `deer`, `fan`, `guitar`, `ladder`, `lamp`, `necklace`, `pillow`, `ring`, `wheel`; `duck`, `owl`, `pigeon`, `parrot` and `polar bear` were dropped because their classes are COCO `bird`/`bear`) give mean AP50 **`0.060` for the student against `0.357` for OWL-ViT**, and the `24` trained distilled names with the most boxes give `0.313` against `0.381`. The sample is enriched for positives, so these are not LVIS APs. **The student is effectively closed-set for new words**: text-conditioned in its interface, a detector for its trained vocabulary in what it delivers, not open-vocabulary in the sense OWL-ViT is. `duck`, `owl`, `pigeon`, `parrot` and `polar bear` were kept out of the vocabulary but their classes are COCO `bird` and `bear`, so they were supervised indirectly (hypernym) and are not unseen. Training data: [manifest](./training/cpu_edge/manifest.json), `30784` COCO train2017 images with licence ids `4/5/7/8`, plus COCO 2017 and LVIS v1 annotations (CC BY 4.0), `52` images dropped as near-duplicates of DAVIS frames (`64-bit` dHash against all `90` DAVIS-2017 trainval sequences; enforced by `tests/unit/test_cpu_edge_training_manifest.py`; the hash catches re-encodes and resizes of a frame, not crops, re-framings or neighbouring frames of the same source video). **Licences of the fine-tuning images:** `63.1%` CC BY 2.0, **`35.4%` CC BY-SA 2.0** (`10901` of `30836`), `1.5%` no known restrictions; attribution data is in the COCO annotation file (`flickr_url`), the images are not redistributed, and whether trained weights count as an adaptation under ShareAlike is not settled. Targets: `222688` COCO human boxes, `57563` LVIS human boxes for `120` of the distilled names, `72015` OmDet-Turbo pseudo-label boxes, with per-image negative weights for LVIS's federated annotation. **Coverage of the `133` distilled names is uneven** (counted from `train_targets.npz`): `36` of them have fewer than `20` boxes in the targets and `hamster`, `race car`, `racket` and `pistol` have none, so for those the model is only taught to score low. `20` epochs, multi-scale `448-640`, `3 h`. **"No other image trains the student" holds for fine-tuning only**: the initial `dfine-nano-coco` weights were trained on all of COCO train2017, including images under non-commercial licences. A larger base, `dfine-small-obj2coco` (Objects365-pretrained, then COCO), is supported by `train.py --base small` but was **not trained or used**. Runtime class: `TextConditionedCpuGrounder`; pipeline profile `PipelineConfig.for_cpu_edge`; both opt-in, no default changed.

**Dev, `50` videos, detector level** (class-agnostic IoU `0.5`; Recall* = highest pooled recall with precision `>= 0.3967` and `<= 0.106` false boxes/frame under the `10` absent-class prompts; paired bootstrap over videos; [comparison](./docs/benchmarks/cpu_edge_dev_comparison.json)). p50 is the interleaved `ground()`; `-` = not timed in the interleaved protocol.

| Arm | Recall* | delta vs B [95% CI] | t* | p50 / p95 ms |
|---|---|---|---|---|
| **B** OWL-ViT `768` FP32 | `0.673` | reference | `0.144` | `335.5` / `385.3` |
| OWL-ViT `768`, card prompts | `0.670` | `-0.003` [`-0.029`, `+0.010`] | `0.148` | `-` (same IR as B) |
| OWL-ViT `768` INT8 | `0.669` | `-0.004` [`-0.032`, `+0.010`] | `0.145` | `-` |
| OWL-ViT `512` | `0.600` | `-0.074` [`-0.103`, `-0.032`] | `0.140` | `-` |
| OmDet-Turbo `640` FP32 | `0.712` | `+0.038` [`-0.071`, `+0.125`] | `0.355` | `-` |
| OmDet-Turbo `640` INT8 | `0.717` | `+0.044` [`-0.056`, `+0.130`] | `0.355` | `-` |
| Student `640` FP32 / INT8 | `0.634` / `0.643` | `-0.039` [`-0.124`, `+0.040`] / `-0.030` [`-0.092`, `+0.036`] | `0.545` / `0.347` | `34.7` / `31.3` (p95 `44.3` / `36.0`) |
| Student `512` FP32 / INT8 | `0.638` / `0.627` | `-0.036` [`-0.115`, `+0.042`] / `-0.046` [`-0.112`, `+0.021`] | `0.541` / `0.363` | `24.4` / `24.3` (p95 `33.9` / `29.9`) |
| Student `416` FP32 / INT8 | `0.621` / `0.616` | `-0.052` [`-0.136`, `+0.030`] / `-0.057` [`-0.124`, `+0.017`] | `0.486` / `0.320` | `18.6` / `19.0` (p95 `27.0` / `24.0`) |

**Selection: nothing is selected, on the evidence in the artifacts.** The rule needs, together: p50 `<= 100 ms`, paced `>= 10` results/s, Recall* `>= 0.30` and the paired lower bound of Recall* minus B `>= -0.050`. All six students have an interleaved p50 under `100 ms` (`18.6`-`34.7 ms`); a paced run exists only for the `512` FP32 student (`13.43`/s). All six fail the accuracy gate (best lower bound `-0.092`, `640` INT8). OmDet-Turbo and OWL-ViT `512` also fail it (`-0.071`, `-0.056`, `-0.103`). Only OWL-ViT with card prompts and INT8 pass the accuracy gate; **their latency was not measured in the interleaved protocol** (the card format runs the same IR as B, which is `335 ms`; the INT8 IR was never timed in the protocol), so for the INT8 arm eligibility is undetermined rather than refuted. *Erratum:* the freeze's `selected_reason` says these two take `302` and `333 ms` in a `20`-call slice; **no artifact for that slice was committed, treat those numbers as unverified.** The margin `-0.050` is tighter than the paired CI half-width (about `0.08`): a student that is `3` points behind fails, so only a clearly better arm could pass (LESSONS.md). Per the rule's own text, no profile is claimed to meet the target; the student below is a **report-only** arm declared in the freeze (it wins the rule's ordering among arms with a p50 under `100 ms`: three students within `0.010` of the best Recall*, tie to the lowest p50), and it cannot become selected or a default whatever the test shows.

**Report-only student (`512` FP32), `28` held-out test videos, thresholds frozen on dev.** Detector level ([artifact](./docs/benchmarks/cpu_edge_test_detector_vs_B.json)):

| | B | Student | Delta [95% CI] |
|---|---|---|---|
| Recall | `0.593` | `0.615` | `+0.022` [`-0.047`, `+0.118`] (not distinguishable) |
| Precision | `0.485` | `0.543` | `+0.058` [`+0.005`, `+0.143`] |
| Absent-class false boxes / frame | `0.128` | `0.004` | `-0.124` [`-0.246`, `-0.029`] |

Pipeline level (`HotPathPipeline`, `for_open_vocab` with keyframe interval `2`, tracker activation scores mapped so that t* is `0.18` and the precision point is `0.30`; `L` = frames of detector delay, B at its own `L=11` from `335 ms`, the student at `L=1`; [paired](./docs/benchmarks/cpu_edge_test_tracking_vs_B.json)):

| | B `L=0` | Student `L=0` | Delta | B `L=11` | Student `L=1` | Delta |
|---|---|---|---|---|---|---|
| Recall | `0.479` | `0.570` | `+0.090` [`+0.010`, `+0.194`] | `0.149` | `0.563` | `+0.415` [`+0.323`, `+0.517`] |
| Precision | `0.695` | `0.815` | `+0.120` [`-0.033`, `+0.256`] | `0.290` | `0.810` | `+0.520` [`+0.386`, `+0.676`] |
| F1 | `0.567` | `0.671` | `+0.103` [`+0.029`, `+0.195`] | `0.197` | `0.665` | `+0.468` [`+0.373`, `+0.578`] |
| FP / frame | `0.518` | `0.318` | `-0.200` [`-0.546`, `+0.137`] | `0.898` | `0.326` | `-0.572` [`-0.873`, `-0.229`] |

**The absent-prompt gain is largely structural.** Of the `10` absent prompts, `6` (elephant, giraffe, zebra, refrigerator, microwave oven, pizza) are COCO classes the student was trained on with full negatives; `4` (penguin, piano, violin, submarine) are unsupervised names. For those six the student had full negatives for exactly these classes; for the other four it never saw the word. Do not read `-0.124` as a general reduction of false alarms for new words; the unseen-name AP above says the opposite about its handling of new words.

Pipeline false boxes under the absent prompts: B `0.0229`/frame (`4` tracks in `3` videos), student `0.0000` (`0`). B as shipped, raw scores into the unchanged thresholds: `L=0` F1 `0.566`, `L=11` F1 `0.197` ([artifact](./docs/benchmarks/cpu_edge_test_tracking_owlvit768_shipped_raw.json)): the score map is not what moves these numbers. **Read the lag columns as the effect of latency**: the `L=0` rows compare the two detectors at equal delay, the `L_arm` rows add that B's detections are `11` frames old when they arrive. The fixed-lag harness gives each arm one result per `max(L, 2)` frames: up to `2.7`/s for B and `15`/s for the student, against `2.37` and `13.43` measured on the paced stream, so these rows flatter both arms a little, B slightly more in absolute terms. **They were run with synchronous embedding; `PipelineConfig.for_cpu_edge` (async embedding, `4` crops per keyframe, CMC at `320`) was never accuracy-evaluated**, and in the paced runs `150`-`163` embedding jobs per run were dropped.

**Throughput.** On the paced stream the student delivers **`13.43` detector results/s** (runs `13.38`, `13.43`, `13.62`; detection age p50 `2` frames) against `2.37` for B (age p50 `13` frames); `frame_compute` p95 `29 ms` vs `15 ms`. The cap is the profile (every second frame, `15/s` at most) and the SigLIP 2 embedding competing for the CPU: `150` to `163` embedding jobs per run were dropped by the drop-oldest queue (`283`-`284` indexed), against `0` dropped for B. INT8 did not help on this CPU (no VNNI): `24.31` vs `24.43 ms` at `512`.

**Run it.** `create_open_vocab_grounder("cpu-edge", model_dir="data/cpu-edge/export/dfine_n_text_512")` with `PipelineConfig.for_cpu_edge(cam_id)`; the model directory is not in git. Rebuild: `training/cpu_edge/prepare_data.py`, `teacher_labels.py` (`GPU`, `1 h`), `merge_labels.py`, `train.py --name dfine_n_text --epochs 20 --batch 24` (`GPU`, `3 h`), `export_student.py --name dfine_n_text --sizes 512`. Then `training/cpu_edge/apply_score_map.py --comparison docs/benchmarks/cpu_edge_dev_comparison.json <model_dir>`, which writes the dev-fixed score map into `profile.json` and its hash into `profile.json.sha256`; the six local profiles were done this way (`512` FP32: `08d92f42...`). `export_student.py` writes `score_map: null` and **a profile with a null map must not be used**: raw scores do not meet the pipeline thresholds (on one dev frame, `22` detections at `0.18` raw against `2` mapped), and `TextConditionedCpuGrounder` now refuses such a profile unless `raw_scores=True`. The `512` profile was first mapped by hand after the test run; the script replaces that.

> **Not measured / caveats.** All `15` DAVIS prompts are trained names, so every DAVIS number above is in-vocabulary, and no accuracy gate was passed, so nothing is "selected". Not measured: anything about unseen names beyond the AP50 above (only `10` of the `19` prompted unseen names had `>= 10` boxes in the sample); OWL-ViT at its shipped `4` threads (asked for by the rule, dropped when the timing run was narrowed); interleaved timings of OWL-ViT `512`, INT8 and OmDet-Turbo (no timing artifact for OWL-ViT card/INT8); paced runs of any arm but B and the `512` student; pipeline numbers on dev; the student at `15` fps keyframes or with the motion gate. A larger student (D-FINE-S) was not trained: the dev rule could not have been passed by an arm at OmDet-level accuracy either. The student was trained on COCO and LVIS images; DAVIS foreground annotation only, so precision is a lower bound. The test detector and pipeline artifacts record `dirty: true` because an uncommitted `LESSONS.md` edit was present when they were written; code and freeze were committed (`d93d1b1`, `3093198`). Accuracy checkpoints and the tracking cache are keyed on the `edge_grounder.py` source hash from `10bc323` on; the dev and test runs above used the earlier keys. Dev detector runs spanning commits record the SHA at write time; the code of the compared arms did not change between them. Test shards ran side by side with `4` OpenVINO threads each; **the equivalence of sharded and unsharded runs was checked ad hoc and no artifact was kept, so treat it as unverified.** **Fingerprint scope:** the frozen fingerprint hashes only the OpenVINO IR files; the profile (`text_template`, `text_max_length`, `input_size`), the tokenizer and `edge_grounder.py` were **not enforced at test time**. Their hashes at test time are recorded after the fact in [cpu_edge_test_provenance.json](./docs/benchmarks/cpu_edge_test_provenance.json) (the `512` profile is reconstructed there); a `strict_fingerprint` that includes them is enforced for any freeze that records it. The `10bc323` change to cache keys orphans the old dev and test accuracy checkpoints under `data/cpu-edge/eval-checkpoints/`; rerunning recomputes them.

### 2.14. High-accuracy folder ingest: OmDet-Turbo and a two-detector union against the OWLv2 search profile

`RTX 5060` + `i7-10700`, WSL2. Split: the `50` dev / `28` test videos of §2.11. [Selection rule](./eval/davis_quality/selection_rule_ingest.json) committed before any arm ran (`2795ff8`), with amendments recorded in the file: `b6014c3` (written after the OmDet-Turbo dev runs, before the union ran), `c38eca5` (after all dev and throughput runs, in the same command that started the test runs) and two written in review. `eval/davis_quality/selected_ingest.json`, which the rule names as the freeze file, was written only after the test runs (no arm was selected, so it froze nothing in advance). Operating point: grounding threshold `0.18` on the reported scale, exactly what folder ingest uses; OmDet-Turbo scores go through the §2.12 anchors `(0,0) (0.361,0.18) (0.585,0.30) (1,1)`, fixed from dev earlier and not re-fitted. Prompts are formatted per model card: OWLv2 adapter templates after stripping the article, OmDet-Turbo bare class names. Every artifact is `docs/benchmarks/ingest_*.json` and records its Git SHA.

**All `28` test videos had already been run once per arm in §2.11 and §2.12 (OWLv2 search profile in #27, OmDet-Turbo default profile in #28 with pipeline recall `0.581` against `0.078`), so they are seen data and the test table below is not an unbiased estimate.** Nothing was tuned on them. A fresh held-out set is not available locally (DAVIS test-dev has first-frame annotations only); the `12` excluded sequences were used as a report-only unseen set (below).

**Result: no arm replaces the OWLv2 search profile under the frozen rule, so nothing changes by default. The rule blocked the flip because of the dev precision floor `E1`; dev and test disagree on that precision (dev `-0.063` [`-0.172`, `+0.059`], test `+0.084` [`-0.133`, `+0.289`]), and the owner can still opt in or decide to flip the default knowing that.** Both OmDet-Turbo arms fail the precision floor `E1` (`>= -0.030` at `L=0`), the union also fails the throughput criterion. OmDet-Turbo ingest ships as an opt-in: `python ops/demo_server.py --videos <dir> --grounder omdet-turbo`.

**Dev** (`50` videos, `3362` frames, `7129` GT boxes; deltas against the reference, paired bootstrap over videos). Arms: `ref` = OWLv2 PyTorch BF16 + `for_open_vocab_search` (recovery, interval `3`, `4` hits); `omdet_default` = OmDet-Turbo + `for_open_vocab`; `omdet_search` = OmDet-Turbo + search interval and confirmation, recovery off (it has no objectness); `union` = both detectors' boxes through one NMS, recovery on.

| Arm | Recall `L=0` (delta [CI]) | Precision `L=0` (delta [CI]) | F1 `L=0` | Recall / precision `L=3` | FP/frame `L=0` | Absent false boxes/frame, tracks | Moment MRR (32 dev queries) | Ingest frames/s | Peak device MiB | Rule |
|---|---|---|---|---|---|---|---|---|---|---|
| `ref` | `0.427` | `0.667` | `0.520` | `0.290` / `0.510` | `0.452` | `0.101`, `9` | `0.558` | `50.2` | `3056` | reference |
| `omdet_default` | `0.559` (`+0.132` [`-0.004`, `+0.247`]) | `0.579` (`-0.087` [`-0.190`, `+0.026`]) | `0.569` | `0.390` / `0.422` | `0.860` | `0.000`, `0` | not run | `44.7` | `3290` | fails `E1` |
| `omdet_search` | `0.588` (`+0.162` [`+0.020`, `+0.279`]) | `0.604` (`-0.063` [`-0.172`, `+0.059`]) | `0.596` | `0.400` / `0.431` | `0.818` | `0.000`, `0` | `0.850` (`+0.292` [`+0.085`, `+0.500`]) | `34.3` | `3290` | fails `E1` |
| `union` | `0.659` (`+0.232` [`+0.163`, `+0.307`]) | `0.540` (`-0.126` [`-0.205`, `-0.048`]) | `0.594` | `0.462` / `0.401` | `1.188` | `0.077`, `8` | `0.837` | `21.7` | `3588` | fails `E1`, `E3` (`< 0.5 x` ref) |

Artifacts: `ingest_tracking_dev_*.json` (and `_vs_ref`), `ingest_absent_dev_*.json` ([paired absent-class deltas](./docs/benchmarks/ingest_absent_dev_vs_ref.json): OmDet-Turbo arms `-0.100` boxes/frame [`-0.193`, `-0.029`], union `-0.023` [`-0.055`, `0.000`]), `ingest_retrieval_dev_*.json`, `ingest_throughput_*.json`. **The union should not have been run under the rule as written:** its gate also required the summed ms/frame to imply at least the `E3` floor, and `1/53.37 + 1/36.58` s per frame (slice numbers) is `21.7` frames/s, below `0.5 x 53.37 = 26.7`. Amendment 1 wrongly said the gate held (complementarity `0.054` is a macro mean over videos, pooled `0.069`; both clear `0.03`); the outcome is unchanged because the union fails `E1` and `E3` anyway. `omdet_default` skipped retrieval because it failed `E1`; retrieval for `omdet_search` was run although it failed `E1`, because that gate needs it (amendment 1). **All `30` retrieval videos are dev videos, so retrieval is in-sample for every arm.** The reference reproduces §2.11 (`0.427` / `0.667`, MRR `0.558`).

**Throughput and memory**, the real `ops/folder_demo.ingest_folder` with SigLIP 2 (PyTorch, batch `8`) running, `722` frames of ten `854x480` videos (six DAVIS dev sequences re-encoded as mp4 plus the four demo videos), synchronous, thumbnails on, model loads and one warm-up pass excluded, median of `3` passes (range in the artifacts), nothing else on the machine, `42e100d`. Peak is device-wide memory in use during ingest including the CUDA context (`torch.cuda.mem_get_info`, sampled every `50 ms`); the limit is `6656` MiB. The first two arms' early slice (`180` frames, NVML sampling, [ref](./docs/benchmarks/ingest_slice_ref.json), [omdet_search](./docs/benchmarks/ingest_slice_omdet_search.json)) gave `53.4` and `36.6` frames/s and was used only to decide that no arm needed to be dropped early. Observations indexed per pass: `ref` `51`, `omdet_search` `105`, `union` `118`, i.e. the OmDet-Turbo index is about twice as large.

**Held-out test, report-only** (`28` seen videos, `1962` frames, `4841` GT boxes; `ref` and `omdet_search` once each, the union was not run because it already failed two frozen criteria on dev; none of this can change a default). Paired CIs: [tracking](./docs/benchmarks/ingest_tracking_test_omdet_search_vs_ref.json).

| Test | `ref` | `omdet_search` | Delta [95% CI] |
|---|---|---|---|
| Recall `L=0` | `0.266` | `0.600` | `+0.333` [`+0.221`, `+0.432`] |
| Precision `L=0` | `0.588` | `0.672` | `+0.084` [`-0.133`, `+0.289`] |
| F1 `L=0` | `0.367` | `0.634` | `+0.267` [`+0.130`, `+0.382`] |
| FP/frame `L=0` | `0.460` | `0.722` | `+0.262` [`-0.269`, `+1.051`] |
| Recall / F1 `L=3` | `0.206` / `0.290` | `0.537` / `0.573` | `+0.331` [`+0.224`, `+0.423`] / `+0.283` [`+0.161`, `+0.385`] |
| Absent false boxes/frame (tracks) | `0.049` (`6`) | `0.000` (`0`) | `-0.049` [`-0.107`, `-0.009`] |
| Moment MRR, `30` test-half queries (in-sample videos) | `0.755` | `0.800` | `+0.045` [`-0.184`, `+0.231`] |

On test the precision penalty seen on dev did not appear, and absent-class false tracks are `0` against `6` ([retrieval CIs](./docs/benchmarks/ingest_retrieval_test_omdet_search_vs_ref.json)).

**Unseen classes, report-only** (the `12` excluded sequences, `884` frames, `1586` GT boxes, never run before; bear and bus appeared in earlier demos; vocabulary declared in the rule: `bear, boat, bus, elephant, koala, airplane, rhino, sheep, ball, tractor, train, lizard, person, car, dog`; [paired CIs](./docs/benchmarks/ingest_unseen_tracking_omdet_search_vs_ref.json)):

| `L=0` | `ref` | `omdet_search` | Delta [95% CI] |
|---|---|---|---|
| Recall | `0.527` | `0.428` | `-0.099` [`-0.206`, `+0.008`] |
| Precision | `0.793` | `0.465` | `-0.328` [`-0.491`, `+0.122`] |
| F1 | `0.633` | `0.445` | `-0.188` [`-0.249`, `-0.018`] |

OmDet-Turbo was better than OWLv2 on the `15` benchmark classes and worse on these twelve, with the same score map and thresholds. `12` videos is small and the intervals are wide, but it argues against reading the dev and test gains as a general detector gain.

**What changed.** Nothing by default: folder ingest still uses OWLv2 with `for_open_vocab_search`, the manifest settings and the index version are unchanged (an OmDet-Turbo index records `"detector": "omdet-turbo"` in its settings, the default records nothing, so existing indexes stay valid). Added: `--grounder omdet-turbo` for `--videos` mode; `timm` as the optional `omdet` extra (`uv sync --extra gpu --extra omdet`); `create_open_vocab_grounder("omdet-turbo")` raises an error that names the extra; folder ingest falls back to OWLv2 with one warning line when `timm` is missing, the pinned weights are neither cached nor downloadable, or loading fails (including CUDA out of memory) (unit tests in `tests/unit/test_omdet_optional.py`).

**Disclosures.** (1) The dev tracking artifacts say `HotPathPipeline, PipelineConfig.for_open_vocab` in `protocol.pipeline`, a string written before profiles existed; the `profile` and `overrides` fields are the truth (`search`, recovery off for the OmDet arms). (2) The two slice artifacts were produced from a tree with uncommitted changes (`dirty: true`) and with NVML sampling; they were not re-run and only decided that no arm needed dropping early. The full throughput artifacts are from a clean tree. (3) Exclusivity during the throughput runs was by not starting anything else (GPU `0 MiB`, no benchmark processes beforehand); machine load was not recorded in the artifacts. (4) Switching detectors changes the manifest settings, so the folder is re-indexed in full; the fallback warning says so. (5) `DEFAULT_PROMPTS` of the folder demo (`15` labels including `truck`, `cat`, `bus`, `train`, `animal`) were never accuracy-evaluated here or in earlier sections: every number above uses the `15` DAVIS prompts. (6) The existing test `test_it_is_selectable_by_name_and_owlv2_stays_the_default` was edited to stub the new `timm` check, because the factory now fails early without `timm`; no default was flipped, so the frozen `tests unmodified` criterion did not apply. (7) The OmDet-Turbo load, including a CUDA out-of-memory at load, happens before indexing starts and falls back to OWLv2 with a one-line warning (`tests/unit/test_omdet_optional.py`); an out-of-memory or other failure *during* inference still aborts, as it does for OWLv2.

> **Not measured.** Paced or multi-stream ingest; a TensorRT build of OmDet-Turbo; videos other than `854x480` DAVIS content for throughput; retrieval that is not in-sample (all `30` indexed videos are dev); real user folders; a union with a different merge rule; thresholds or score-map re-fit for the search profile; `omdet_default` on retrieval; the union on test. Throughput is one machine, one folder, ten videos. The precision floor of the rule is a lower bound because DAVIS annotates foreground objects only; whether `-0.063` on dev matters for search users was not measured beyond the retrieval numbers above.


### 2.15. Vocabulary competition: objectness recovery becomes safe enough to be the default

`RTX 5060` + `i7-10700`, WSL2, OWLv2 base PyTorch BF16 for every accuracy number (the TensorRT FP16 path was used for latency and agrees with it, below). Split: the `50` dev / `28` test videos of §2.11 and the `12` unseen videos of §2.14. [Selection rule](./eval/davis_quality/selection_rule_vocab_competition.json) committed before any detection was computed (`0d556c0`) with eight amendments written afterwards, each dated and said to be before or after which results had been seen; [frozen choice](./eval/davis_quality/selected_vocab_competition.json) committed before the first test frame (`575eedf`). Every artifact is `docs/benchmarks/vocab_competition_*.json` and records its Git SHA; test runs are at `575eedf`, dev runs at `e30f1b6` and `575eedf` (no code under `src/` differs between them), latency at `f30a24f`.

**Result: `for_open_vocab` now has objectness recovery, vocabulary competition and three-hit confirmation; `for_open_vocab_search` has recovery and competition on top of its interval 3 and four hits. The previous behaviour is `PipelineConfig.for_open_vocab_classic`, which is also what `for_cpu_edge` and the OmDet-Turbo ingest build on.** The flip is one commit (`387e5b4`) that can be reverted alone.

**The idea.** OWLv2 scores a box against each prompt on its own, so a patch of wall can score `0.15` for "dog". Scoring the same patch against a pool of other names in the same class-head matmul tells the two apart: if some distractor (`wall`, `bulldog`) explains the patch better than the prompt, it is not a dog. `Owlv2Adapter.enable_vocab_competition()` adds `OpenVocabDetection.margin` (best prompt logit minus best distractor logit, `None` for every other detector); the pipeline (`PipelineConfig.vocab_competition`, `pipeline/vocab_competition.py`) drops a detection whose class score is under `scope = 0.30` (the tracker spawn threshold) and whose margin is under `0.0` (the prompt must be the argmax). Boxes at or above `0.30` are never touched, class scores are never changed (a test asserts that tracks keep the raw score), a grounder without margins is never filtered, the adapter reports margins on the TensorRT single-copy path, on the PyTorch path and on the batched path, and per-pipeline settings stay per pipeline (the adapter only reports; the pipeline decides).

**The pool and who may compete** (`src/ov_analytics/adapters/vocab_competition.py`, [`distractor_vocabulary.json`](./src/ov_analytics/adapters/distractor_vocabulary.json) built by `eval/build_distractor_vocabulary.py`): the `1203` LVIS v1 category names (CC BY 4.0) with their synonyms and WordNet hypernym names, plus `67` stuff words LVIS lacks (`wall`, `grass`, `road`, ...). For the prompts in use, a distractor is switched off by the mask of the matmul (the shape stays fixed, so a prompt change allocates nothing): (L1) its spellings equal a prompt, a prompt is one of its hypernyms, or it is a hypernym of an LVIS entry a prompt matches; (L2) it shares a whole word with a prompt; (L3) the cosine of its OWLv2 text embedding with any prompt is `>= 0.90`. The exclusion mask is recomputed only when the prompt tuple changes; the encoded pool is read from a per-text-encoder-weights cache (`$OV_ANALYTICS_CACHE_DIR` or `~/.cache/ov-analytics/vocab_competition`) or encoded on first use under the adapter lock. Off switch: `PipelineConfig.for_open_vocab(..., vocab_competition=VocabCompetitionConfig())`, or `for_open_vocab_classic`; `ops/demo_server.py --classic-profile`.

**Where the choice came from.** An offline replay of the real `HotPathPipeline` over a cache of the raw OWLv2 class-head output of every dev frame (`eval/vocab_competition_dump.py`, `_replay.py`; the real adapter reproduced the replay to the fourth decimal on every configuration that was run in both, [stage 1](./docs/benchmarks/vocab_competition_replay_stage1.json), [stage 2](./docs/benchmarks/vocab_competition_replay_stage2.json)). Dev, `L=0`, full pool, replay (default = `for_open_vocab_classic`):

| Arm | tau | Recall | Precision | F1 | Absent false tracks | Absent boxes/frame |
|---|---|---|---|---|---|---|
| default (classic) | | `0.291` | `0.632` | `0.398` | `3` | `0.0336` |
| recovery, 2 hits, no competition | | `0.418` | `0.591` | `0.490` | `15` | `0.1228` |
| recovery, 3 hits, no competition | | `0.399` | `0.657` | `0.497` | `11` | `0.0979` |
| `live_c2` (recovery + competition, 2 hits) | `0.70`-`0.90` | `0.405`-`0.407` | `0.593`-`0.597` | `0.482`-`0.483` | `4` | `0.0184` |
| **`live_c3`** (recovery + competition, 3 hits) | `0.70` | `0.386` | `0.667` | `0.489` | `3` | `0.0155` |
| **`live_c3`** | `0.75`, `0.80` | `0.381` | `0.660` | `0.483` | `3` | `0.0155` |
| **`live_c3`**, chosen | `0.85`, `0.90`, none | `0.380` | `0.665` | `0.484` | `3` | `0.0155` |

`live_c2` fails the precision floor and the absent-track ceiling of the rule at every `tau`; `live_c3` meets all of V1-V4 at every `tau`. The F1 of `tau = 0.70` is `0.004997` above the others, inside the `0.005` tie band the rule fixed, so the tie-breaks (fewer absent tracks, fewer hits, higher `tau`) chose `0.90`. **On the 15 benchmark prompts `tau` does nothing** (`0.85`, `0.90` and no similarity test give identical numbers): the name-based exclusion (L1, L2) carries the effect, and without it (`tau 0.90` only) recall falls to `0.345`.

**Stability of the pool** (dev, replay, `live_c3`, `tau 0.90`; the four subsets are `600` LVIS names sampled with `random.Random(seed)` plus the stuff words):

| Pool | Recall | Precision | F1 | Absent tracks | Absent boxes/frame | Synonym vocabulary recall / precision |
|---|---|---|---|---|---|---|
| full (`1270`) | `0.380` | `0.665` | `0.484` | `3` | `0.0155` | `0.264` / `0.672` |
| subset seed 0 | `0.396` | `0.673` | `0.498` | `3` | `0.0155` | `0.278` / `0.670` |
| subset seed 1 | `0.392` | `0.664` | `0.493` | `3` | `0.0155` | `0.291` / `0.681` |
| subset seed 2 | `0.396` | `0.673` | `0.499` | `3` | `0.0161` | `0.286` / `0.666` |
| subset seed 3 | `0.381` | `0.660` | `0.483` | **`4`** | `0.0300` | `0.266` / `0.667` |

Across the four subsets the range is `0.015` in recall, `0.013` in precision and `1` absent track (gate: `0.03`, `0.03`, `3`), and every subset has recall `>= +0.09` over the default. **One of four subsets has `4` absent tracks, one more than the default's `3`**; the full pool does not. The shipped pool is the full pool, the pre-registered preference.

**Dev, real adapter** (`50` videos, `3362` frames, `7129` GT boxes; paired bootstrap over videos, `10000` resamples; [verdict](./docs/benchmarks/vocab_competition_dev_verdict.json)). Reference = `for_open_vocab_classic`, candidate = `live_c3` = the new `for_open_vocab`:

| Metric | Before | After | Delta [95% CI] | Rule |
|---|---|---|---|---|
| Recall `L=0` | `0.2908` | `0.3803` | `+0.0895` [`+0.0441`, `+0.1405`] | `>= +0.08`, lower bound `> 0`: holds |
| Recall `L=3` | `0.2122` | `0.2716` | `+0.0593` [`+0.0251`, `+0.0967`] | `>= 0`: holds |
| Precision `L=0` | `0.6318` | `0.6646` | `+0.0328` [`-0.0428`, `+0.1003`] | `>= -0.01`, lower bound `>= -0.06`: holds |
| F1 `L=0` | `0.3983` | `0.4838` | `+0.0855` [`+0.0389`, `+0.1410`] | `>= +0.05`: holds |
| FP / frame `L=0` | `0.3593` | `0.4069` | `+0.0476` [`-0.0563`, `+0.1527`] | report |
| ID switches / 1k GT `L=0` | `0.70` | `1.82` | `+1.12` [`0.00`, `+2.48`] | report |
| MOTA `L=0` | `0.1206` | `0.1866` | `+0.0659` [`+0.0095`, `+0.1295`] | report |
| Absent false tracks (10 absent prompts) | `3` | `3` | `0` | `<=` default: holds |
| Absent false boxes / frame | `0.0336` | `0.0155` | `-0.0181` [`-0.0487`, `0.0000`] | upper bound `<= +0.02`: holds |
| Synonym vocabulary, recall / precision `L=0` | `0.2142` / `0.6799` | `0.2643` / `0.6724` | `+0.0501` [`-0.0028`, `+0.1059`] / `-0.0075` [`-0.0860`, `+0.0701`] | `>= 0` / `>= -0.03`: holds |

The synonym vocabulary is `a man, an automobile, a pushbike, a motorbike, a puppy, a pony, a bull, a dromedary, a billy goat, a hog, a trout, a sparrow, a carton, a rucksack, a rifle`, run against the same videos to see whether the exclusion logic copes with prompts that are synonyms or hyponyms of LVIS names. It does, but `tau = 0.70` would have done better there (recall `0.303` against `0.264`, replay): the tie-break on the 15 benchmark prompts chose `0.90`, and the rule was not changed after seeing that.

**Held-out test, once** (`28` videos, `1962` frames, `4841` GT boxes, `575eedf`; **seen data**, run in §2.11, §2.12 and §2.14 for other arms and never tuned on; [verdict](./docs/benchmarks/vocab_competition_test_verdict.json)):

| Test | Before | After | Delta [95% CI] | Rule |
|---|---|---|---|---|
| Recall `L=0` | `0.0835` | `0.2923` | `+0.2088` [`+0.1392`, `+0.2911`] | `>= +0.05`, lower bound `> 0`: holds |
| Precision `L=0` | `0.3866` | `0.6584` | `+0.2718` [`+0.1483`, `+0.5069`] | `>= -0.03`: holds |
| F1 `L=0` / `L=3` | `0.1373` / `0.1092` | `0.4049` / `0.3298` | `+0.2676` [`+0.1709`, `+0.3817`] / `+0.2206` [`+0.1356`, `+0.3228`] | `>= 0`: holds |
| Recall / precision `L=3` | `0.0655` / `0.3285` | `0.2361` / `0.5469` | `+0.1706` [`+0.1104`, `+0.2425`] / `+0.2184` [`+0.0944`, `+0.4636`] | report |
| FP / frame `L=0` | `0.3267` | `0.3741` | `+0.0474` [`-0.0161`, `+0.1262`] | report |
| FP / frame `L=3` | `0.3303` | `0.4827` | `+0.1524` [`+0.0641`, `+0.2517`] | report: **more false-positive boxes per frame at `L=3`** |
| ID switches / 1k GT `L=0` / `L=3` | `0.00` / `0.00` | `0.62` / `1.03` | `+0.62` [`0.00`, `+1.28`] / `+1.03` [`+0.21`, `+2.11`] | report |
| MOTA `L=0` / `L=3` | `-0.049` / `-0.068` | `0.140` / `0.040` | `+0.189` [`+0.126`, `+0.270`] / `+0.108` [`+0.049`, `+0.181`] | report |
| Absent false tracks / boxes per frame | `1` / `0.0087` | `1` / `0.0087` | `0` / `0.0000` [`0.0000`, `0.0000`] | `<=` default: holds |

The absent-prompt check on test cannot show an improvement: the default already has one false track. The baseline reproduces §2.11 (`0.084` / `0.387`).

**Unseen classes** (the `12` sequences of §2.14, vocabulary declared in the rule: `bear, boat, bus, elephant, koala, airplane, rhino, sheep, ball, tractor, train, lizard, person, car, dog`; `884` frames, `1586` GT boxes; [verdict](./docs/benchmarks/vocab_competition_unseen_verdict.json)): recall `0.5120 -> 0.5082` (`-0.0038` [`-0.0139`, `0.0000`]), precision `0.7770 -> 0.7810`, F1 `0.6173 -> 0.6157` (`-0.0015` [`-0.0068`, `+0.0023`]); the guard is `>= -0.05`: holds. Nothing is gained or lost here: objects of these classes already score above `0.30`.

**The search profile** (`for_open_vocab_search`, recall `0.4266` and `9` absent tracks before): with competition, dev recall `0.4114` (`-0.0151` [`-0.0475`, `+0.0160`]), precision `0.6859` (`+0.0193`), absent false tracks `9 -> 2`, false boxes per frame `0.1005 -> 0.0098` (`-0.0907` [`-0.1786`, `-0.0228`]); test (report only) recall `0.2663 -> 0.2842`, precision `0.588 -> 0.640`, absent false tracks `6 -> 1` (`-5` [`-9`, `-1`]). This reverses the finding of §2.11 that recovery makes false tracks for absent classes rise from `1` to `6` on test: with competition they are at `1`.

**Cost** (TensorRT FP16 OWLv2 + SigLIP 2 vision, one stream, synchronous grounding and embedding, `955` frames of the 15 earlier dev sequences, `5` interleaved repeats, median; GPU `0 %` / `0 MiB` by `nvidia-smi` before the run; `f30a24f`; [latency](./docs/benchmarks/vocab_competition_latency.json), memory [off](./docs/benchmarks/vocab_competition_memory_off.json) / [on](./docs/benchmarks/vocab_competition_memory_on.json)):

| | `process_frame` mean | `ground()` p50 | Added per frame (paired, median of repeats) |
|---|---|---|---|
| recovery, 3 hits, competition off | `11.32 ms` | `22.21 ms` | |
| recovery, 3 hits, competition on | `11.31 ms` | `22.64 ms` | `+0.03 ms` (repeats `-0.08` to `+0.11`) |
| classic, competition off | `11.15 ms` | `21.92 ms` | |
| classic, competition on | `11.26 ms` | `22.39 ms` | `+0.04 ms` (repeats `+0.02` to `+0.35`) |

One call to the detector costs `+0.44 ms` (`1270` extra queries in the class-head matmul); recovery and `live_c3` do not change how often the detector runs (`0.26` calls per frame, as the default), so the mean per frame moves by under `0.1 ms`. Device memory in use (`nvidia-smi`, includes the CUDA context and both engines): `1234 MiB` without, `1268 MiB` with (`+34 MiB`); torch peak in `ground()` `258 -> 282 MiB`. The bank is `2.6 MB` of text embeddings; encoding it costs about `0.2-0.3 s` once per process without the cache (first `ground()` call `838 ms` against `580-660 ms` with it, PyTorch path, ad hoc runs without an artifact). The TensorRT path and the PyTorch path agree on the margin: `130` matched boxes, sign agreement `0.992`, median absolute difference `0.012` logits, p95 `0.086` ([artifact](./docs/benchmarks/vocab_competition_trt_margin_check.json)); a process that reads the encoded pool from the cache and one that encodes it produce bitwise equal boxes, scores, objectness and margins ([artifact](./docs/benchmarks/vocab_competition_cache_check.json)).

**What changed.** `PipelineConfig.for_open_vocab`: objectness recovery on, `vocab_competition` on, `min_consecutive_frames 3` (keyframe interval `5`, adaptive stride and everything else as before). `for_open_vocab_classic`: the old `for_open_vocab`. `for_open_vocab_search`: interval `3`, four hits, recovery and competition. `for_cpu_edge` and the OmDet-Turbo ingest use `classic`/disabled settings, so detectors without objectness or margins see no change, and the historical benchmark scripts of the earlier sections call `for_open_vocab_classic` so they keep measuring what their sections say. Folder indexes are rebuilt (`manifest` version `3`). `OpenVocabDetection.margin` is new and optional; stored scores are unchanged (raw class scores, the `recovered` marker as before).

**Disclosures.**

1. All `28` test videos had been run for other arms; nothing was tuned on them. `margin 0.0` and `scope 0.30` come from the dev replay of the earlier experiment (`exp/tubelet-replay`), where they were tuned on the dev videos; the pool, `tau` and the arm were chosen here by the rule, and the dev numbers of the experiment (`0.404` / `0.675` / `2` absent tracks) are not reproduced (`0.380` / `0.665` / `3`): the experiment removed the families of the `25` prompts offline and gave the competition the other vocabulary's prompts as extra competitors, this one must work for any prompts and only has the prompts in use; the share of each reason was not isolated.
2. The rule has amendments: a pool count (`67` stuff words, not `61`), and four about the existing tests. As written the rule demanded that no existing test change, but four tests pin exactly the values the flip changes: `test_open_vocab_defaults_do_not_include_any_part_of_the_search_profile` (replaced by tests that pin the new default and the classic profile), `test_harness_tracker_overrides_apply_on_top_of_the_profile_tracker[default-2]` (now `default` `3` hits and a `classic` row), `test_wave1_remaining_contracts` (its spy grounder is built on the classic profile, assertion unchanged) and `test_cpu_edge_profile_is_opt_in` (compared with the classic profile, assertion unchanged). The first was named before any full-dev result was viewed (after the four-video smoke replay); the other three were found by applying the flip after the dev replay results were known (two of them) and after the test results (the fourth). The extension is in the rule file and the flip is its own commit. A four-video smoke replay was run before the first amendment and is disclosed there.
3. One of four sampled `600`-name pools gives `4` absent false tracks. Without the L1/L2 name exclusion the competition loses `0.035` recall; `tau` made no difference on the 15 benchmark prompts and a clear one on the synonym vocabulary. The L1/L2 tables are built from LVIS and WordNet, which cover the 15 benchmark prompts by name, so those prompts are a favourable case; the synonym and unseen vocabularies are the checks of generality, and on the unseen videos the change does nothing (F1 `-0.0015`).
4. Competition costs recall relative to recovery alone (`0.399 -> 0.380` replay) and recall on the synonym vocabulary (`0.342 -> 0.264`); it was chosen for what it removes (`11 -> 3` absent false tracks).
5. At `L=3` the test false-positive boxes per frame rise by `+0.152` [`+0.064`, `+0.252`] and ID switches from `0` to `1.03` per 1k GT; MOTA still rises.
6. The dev tracking artifacts say `profile: default`; before the flip that was the profile now called `classic` (the replay arms and the absent-prompt configs are spelled out on `classic`; a unit test pins that `for_open_vocab` equals the measured configuration).

> **Not measured.** A paced or multi-stream run with the new default, so nothing here says whether the live capacity of §2.8 changes; real RTSP cameras or any video that is not DAVIS `854x480` content; prompts that are not LVIS names beyond the synonym vocabulary (short phrases, attributes, colours); retrieval with the new index (all indexed videos would be dev videos); a different distractor pool than LVIS, or a different `scope` / `margin` per profile; the effect on SAM 2 verification or Re-ID separately (the real runs include Re-ID with SigLIP 2 embeddings, the replay does not); the CPU edge and OmDet-Turbo grounders with this change (unchanged by construction, checked by tests only).

Reproduce: dev, `PYTHONPATH=src:. python -m eval.bench_davis_tracking --split dev --split-file eval/davis_quality/split_recall.json --profile classic --lags 0 --out <new.json>` for the reference, and the same with `--profile default --lags 0` for the new default (identical to `--profile classic --pipeline-json '{"objectness_recovery":{"enabled":true},"vocab_competition":{"enabled":true}}' --tracker-json '{"min_consecutive_frames":3}'`, which is what was run); test the same with `--split test`; absent prompts `eval.bench_davis_absent_prompts --configs classic live_c3 search search_c`; unseen `--split-file eval/davis_quality/split_unseen.json --vocabulary-json '["bear", ...]'`; latency `eval.bench_vocab_competition_latency` (refuses to run unless `nvidia-smi` shows the GPU idle); verdicts `eval.vocab_competition_verdict {dev,test,unseen}`; replay `eval.vocab_competition_dump` then `eval.vocab_competition_replay`.
