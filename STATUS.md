# STATUS — Trạng thái Triển khai & Benchmark Ledger (`open-vocab-video-analytics`)

> **Quy tắc bất biến:** Mọi ô trong **Benchmark Ledger** dưới đây **tuyệt đối không được điền số ước lượng**. Toàn bộ chỉ số khởi tạo là **`TBD`** và chỉ được cập nhật sau khi chạy script kiểm chứng thực tế trên phần cứng thật (`RTX 5060 8151 MiB sm_120` / `i7-10700`), kèm **Git SHA**, **Hardware Profile** và đường dẫn artifact JSON/Log tái lập.

- **Issue Triage Gate (M0):** `0` open issues tại thời điểm khởi tạo repository (`nkthienai-lucky/open-vocab-video-analytics`).
- **Base SDK Pin:** `cv-edge-sdk v0.2.1` (`a9a130eb16626375cec02a296781d4e774372668`).

---

## 1. Trạng thái Milestone (`M0–M6`)

| Milestone | Phạm vi chính | Trạng thái | Điều kiện hoàn thành (Exit Gate) |
|---|---|---|---|
| **M0** | Khởi tạo repo, `LICENSE`, `.gitignore`, PR template, `README`, `STATUS` (`TBD`), `LESSONS`, `docs/01..03`, `ADR-001..004`, và **M1 Design Spec** qua Adversarial Spec Audit | **Done** | Toàn bộ docs & M1 Spec sạch finding Critical/Major; push `origin/main` Public repo + bật Branch Protection |
| **M1** | **Guardrails First (`L6+L2+L7`) + `cv-edge-sdk` Bridge & Core Contracts:** `pyproject.toml`, `./ops/verify.sh`, CI, `TID251`, `mypy --strict`, `OV_ERROR_REGISTRY`, strict Pydantic schemas, `VramBudgetGovernor`, `SemanticVideoIndex` (`VectorGallery dim=768` + `SQLiteWalConnection`), `HotPathPipeline`, `MaskRLE` + `J&F` + `BoundedMemoryBankPolicy`, `hypothesis` & real-fixture MP4 tests | **Done** (`157fa9c`) | `./ops/verify.sh` PASS (`4.06s`, `38` formatted, `mypy --strict` 15 files, `26 passed`), `cv_edge_sdk_rs` `dim=768` parity `<= 2.65e-08`, `HotPath` & `hypothesis` suites PASS |
| **M2** | **Open-Vocab Grounding & SigLIP 2 Semantic Index:** `Grounding-DINO-Tiny` / `OWLv2` keyframe-gated + `SigLIP 2 ViT-B/16` (`dim=768` + sigmoid calibration) | **Done** (`7ca2413`) | `./ops/verify.sh` PASS (`3.30s`, `47` formatted, `mypy --strict` 21 files, `32 passed`), `LVIS v1.0` minival `100` imgs (`OWLv2 AP=0.5410`, `DINO AP=0.4823`), `SigLIP 2` `R@1=0.7500 / R@5=0.8889` (`2.237 ms/crop`), Rust `10.26×` speedup |
| **M3** | **Video Mask Tracking (`SAM 2.1 Hiera-Tiny`):** Streaming mask tracking với `BoundedMemoryBankPolicy` | **Done (`DAVIS-2017` + 1.8k Soak; Gated `SA-V`/`Ref-YT-VOS`/`LVOS v2` Pending Archive)** | Benchmark thật `DAVIS-2017 val` (`30` seqs, `61` objs, $\mathcal{J}\&\mathcal{F}=0.8333$, `5.64 FPS`, `533.3 MiB` Torch / `1079 MiB` NVML) + `1,800`-frame soak phẳng VRAM (`432.3 MiB` Torch, `7` memory slots); `SA-V`, `Ref-YouTube-VOS`, `LVOS v2` giữ `TBD` do chưa có archive trên đĩa |
| **M4** | **Async Small VLM & Student Distillation:** `SmolVLM2-2.2B-Instruct` (`4-bit NF4`) event verification + distilling sang classifier nhẹ | **Done** (`7c9fd38`) | Ablation thật `DAVIS-2017 val` (`15` train / `15` held-out eval seqs, `45` clips): Baseline `F1=0.6957` -> Async `SmolVLM2` `4-bit NF4` `F1=0.8889` (`1588.5 MiB` Torch / `2290 MiB` NVML) -> Distilled Student CPU `F1=0.9286` (`FAR=0.0000`, `0.0879 ms/clip`, `0 MiB` VRAM); governor shed `"mask"` cleanly |
| **M5** | **RTX 5060 `sm_120` Edge Optimization:** `ONNX CUDA` / `TRT 10.16 FP16`, `CV_MODEL_004` Precision Gate, Multi-Tensor Runner | **Done** (`e4f0c42`) | Matched parity `ONNX CUDA FP32` vs `TRT FP16` PASS (`min_cos=0.999916`), `TRT FP16` `1073.01 FPS` (`2.16x` vs PyTorch `tensor-only`) / `380.49 FPS` (`1.67x` `E2E 854×480`), `1254 MiB` NVML; 5-cycle 3-tier soak `2840 MiB` peak (`<= 6656 MiB`), `5/5` mask shed, `0` `CV_VRAM_001/002`; [benchmark JSON](./docs/benchmarks/m5_edge_optimization_benchmark.json) |
| **M6** | **Service & VMS E2E:** FastAPI Query/Stream API + `LiveFrameHub` + `MediaMTX` RTSP/WebRTC E2E + Final Audit | **Done** (`4097243`) | `bluenviron/mediamtx:1.12.2` RTSP TCP `300` frames (`854×480`): **`69.55 FPS`** compute (`14.379 ms/frame`, `28.41 FPS` stream), `2899 MiB` peak NVML (`<= 6656 MiB`), FastAPI MJPEG + Query (`73.707 ms`, top-1 `"cow"`) + 3-Tier `SAM2` shed by `SmolVLM2` PASS, `0` `CV_VRAM_001/002`; [benchmark JSON](./docs/benchmarks/m6_mediamtx_e2e_soak.json) |
| **Waves 1–3 & Release** | **Edge Precision, Tracking, Reliability & Observability:** Wave 1 GPU optimizations (`d009035`), Wave 2 `SmolVLM2` NF4/BF16-vision & `SAM 2.1` occlusion guard (`cf2c213`), Wave 3 `OWLv2 TRT FP16` + SQLite retention + `/readyz` (`43ba1b5`), Prometheus `/metrics` + `ops/docker-compose.yml` + `ops/demo_server.py` + `900`-frame MediaMTX soak | **Done** (`85` CPU tests + `900`-frame RTX 5060 soak) | `./ops/verify.sh` PASS (`75` formatted, `mypy --strict` `32` files, `85 passed`); `OWLv2 TRT FP16` `42.17 ms/frame` (**`23.7 FPS`**, `1.20×` vs BF16, `top1_mean_IoU=0.9832`); `900`-frame MediaMTX RTSP soak **`53.16 FPS`** compute (`29.12 FPS` stream, `3226 MiB` peak NVML, `drift=222.0 MiB`, `0` `CV_VRAM_001/002`); [soak JSON](./docs/benchmarks/wave3_mediamtx_soak.json) |
| **Wave 4 (P0 Optimization + SDK `v0.2.1`)** | Retrofit `cv-edge-sdk v0.2.1` (`a9a130eb`, xóa `vram_governor`/`nvml_probe`/`multi_tensor_runner`, dùng `PrometheusMetricsBuilder` & `LiveFrameHub.subscribe()`), `OWLv2` GPU tensor zero-copy + CLIP ensembling + pruning, `SigLIP 2` LRU cache + `graph_l2_normalized`, `SmolVLM2` SDPA + cached tokens + `max_new_tokens=2` + motion-diverse frames, `HotPath` calibration sync + context margin + subscriber-gated JPEG + coasting Re-ID/quality-weighted EMA + SQLite indexes/counters/p95-p99 | **Done** (`93` CPU tests + `900`-frame RTX 5060 soak) | `./ops/verify.sh` PASS (`75` formatted, `mypy --strict` `29` files, **`93 passed`**); `900`-frame MediaMTX RTSP soak **`75.46 FPS`** compute (**`+42.0%`** vs Wave 3 `53.16 FPS`; `13.252 ms` mean / `47.498 ms` p95 / `52.075 ms` p99, `dedup_query=82.335 ms`, `drift=40.0 MiB`, peak `3268 MiB <= 6656 MiB`, `0` `CV_VRAM_001/002`); [Wave 4 JSON](./docs/benchmarks/wave4_p0_soak.json) |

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

### 2.3. M2 `SigLIP 2` + `VectorGallery` Rust SIMD Text-to-Video Retrieval (`250` LVIS GT crops, `108` unique queries, `logit_scale=112.6689`, `logit_bias=-16.7717`)

| Model / Backend | Dim | Dataset / Query Set | `Recall@1` | `Recall@5` | Encode Latency (ms) | Gallery Query (ms) | Rust vs Python Speedup | Git SHA / Artifact |
|---|---|---|---|---|---|---|---|---|
| `google/siglip2-base-patch16-224` (`PythonVectorGallery`) | `768` | `LVIS minival` (`250` crops / `108` queries) | `0.7500` | `0.8889` | `2.237 ms/crop` (`70.36 ms` text) | `346.013 ms` total | `1.00×` | `7ca2413` / [m2_grounding_siglip2_benchmark.json](./docs/benchmarks/m2_grounding_siglip2_benchmark.json) |
| `google/siglip2-base-patch16-224` (`cv_edge_sdk_rs`) | `768` | `LVIS minival` (`250` crops / `108` queries) | `0.7500` | `0.8889` | `1489.5` MiB Torch (`2153` NVML) | `33.725 ms` (`0.3123 ms/query`) | **`10.26×`** (`diff=2.86e-08`) | `7ca2413` / [m2_grounding_siglip2_benchmark.json](./docs/benchmarks/m2_grounding_siglip2_benchmark.json) |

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
