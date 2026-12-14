# STATUS — Trạng thái Triển khai & Benchmark Ledger (`open-vocab-video-analytics`)

> **Quy tắc bất biến:** Mọi ô trong **Benchmark Ledger** dưới đây **tuyệt đối không được điền số ước lượng**. Toàn bộ chỉ số khởi tạo là **`TBD`** và chỉ được cập nhật sau khi chạy script kiểm chứng thực tế trên phần cứng thật (`RTX 5060 8151 MiB sm_120` / `i7-10700`), kèm **Git SHA**, **Hardware Profile** và đường dẫn artifact JSON/Log tái lập.

- **Issue Triage Gate (M0):** `0` open issues tại thời điểm khởi tạo repository (`nkthienai-lucky/open-vocab-video-analytics`).
- **Base SDK Pin:** `cv-edge-sdk v0.1.0` (`ba592bca457641d4506b2970bba999a5e4f8d105`).

---

## 1. Trạng thái Milestone (`M0–M6`)

| Milestone | Phạm vi chính | Trạng thái | Điều kiện hoàn thành (Exit Gate) |
|---|---|---|---|
| **M0** | Khởi tạo repo, `LICENSE`, `.gitignore`, PR template, `README`, `STATUS` (`TBD`), `LESSONS`, `docs/01..03`, `ADR-001..004`, và **M1 Design Spec** qua Adversarial Spec Audit | **Done** | Toàn bộ docs & M1 Spec sạch finding Critical/Major; push `origin/main` Public repo + bật Branch Protection |
| **M1** | **Guardrails First (`L6+L2+L7`) + `cv-edge-sdk` Bridge & Core Contracts:** `pyproject.toml`, `./ops/verify.sh`, CI, `TID251`, `mypy --strict`, `OV_ERROR_REGISTRY`, strict Pydantic schemas, `VramBudgetGovernor`, `SemanticVideoIndex` (`VectorGallery dim=768` + `SQLiteWalConnection`), `HotPathPipeline`, `MaskRLE` + `J&F` + `BoundedMemoryBankPolicy`, `hypothesis` & real-fixture MP4 tests | **Pending** | `./ops/verify.sh` PASS (`ruff`, `TID251`, `mypy --strict`, `pytest`), CI xanh với `cv_edge_sdk_rs`, Rust↔Python `VectorGallery` `dim=768` parity `<= 1e-6`, `MaskRLE` & `VramBudgetGovernor` property tests PASS |
| **M2** | **Open-Vocab Grounding & SigLIP 2 Semantic Index:** `Grounding-DINO-Tiny` / `OWLv2` keyframe-gated + `SigLIP 2 ViT-B/16` (`dim=768` + sigmoid calibration) | **Pending** | Benchmark thật trên `LVIS v1.0` minival & Text-to-Video Retrieval trên `VectorGallery` Rust SIMD; ghi số đo thật vào Ledger |
| **M3** | **Video Mask Tracking (`SAM 2.1 Hiera-Tiny`):** Streaming mask tracking với `BoundedMemoryBankPolicy` | **Pending** | Benchmark thật `J`, `F`, `J&F` trên `SA-V`, `Ref-YouTube-VOS`, `LVOS v2` + kiểm chứng không OOM trên chuỗi dài `>= 1,800` frames; ghi số đo thật vào Ledger |
| **M4** | **Async Small VLM & Student Distillation:** `SmolVLM2-2.2B-Instruct` (`4-bit NF4`) event verification + distilling sang classifier nhẹ | **Pending** | Ablation thật (Baseline rule vs VLM-verified vs Distilled student) + VRAM soak dưới `6656 MiB`; ghi số đo thật vào Ledger |
| **M5** | **RTX 5060 `sm_120` Edge Optimization:** `ONNX CUDA` / `TRT 10.16 FP16`, `CV_MODEL_004` Precision Gate, Multi-Tensor Runner | **Pending** | Parity `PyTorch` vs `ONNX/TRT FP16` PASS, 3-Tier `VramBudgetGovernor` stress soak `<= 6656 MiB` peak VRAM; ghi số đo thật vào Ledger |
| **M6** | **Service & VMS E2E:** FastAPI Query/Stream API + `LiveFrameHub` + `MediaMTX` RTSP/WebRTC E2E + Final Audit | **Pending** | E2E soak test qua `MediaMTX` PASS, Post-Milestone Adversarial Audit clean, `0` open issues |

---

## 2. Benchmark Ledger (Verified Real Measurements Only)

### 2.1. M1 Static Verification, Import Hygiene & Core Contract Parity

| Hạng mục kiểm chứng | Kết quả thực đo | Hardware / Env | Git SHA / Artifact |
|---|---|---|---|
| `./ops/verify.sh` (`ruff format`, `ruff check + TID251`, `mypy --strict`, `pytest tests/unit tests/integration`) | `TBD` | `TBD` | `TBD` |
| AST Import Boundary (`zero ultralytics`, `zero cv2.imshow`, isolated `torch`/`trt`/`transformers`/`sam2`/`bitsandbytes`/`pynvml`) | `TBD` | `TBD` | `TBD` |
| `VectorGallery` Rust↔Python Parity (`dim=768`, `part_vis=(1.0, 1.0)`, exact cosine) | `TBD` | `TBD` | `TBD` |
| `HotPathPipeline` Real-Fixture Synthetic MP4 + `SQLiteWalConnection` Concurrency | `TBD` | `TBD` | `TBD` |
| `MaskRLE` / `J&F` / `VramBudgetGovernor` / `BoundedMemoryBankPolicy` `hypothesis` Property Suite | `TBD` | `TBD` | `TBD` |

### 2.2. M2 Open-Vocab Grounding (`LVIS v1.0` minival)

| Model / Profile | Precision | `AP` | `APr` (Rare) | `APc` (Common) | `APf` (Freq) | Latency (ms/frame) | Peak VRAM (MiB) | Git SHA / Artifact |
|---|---|---|---|---|---|---|---|---|
| `IDEA-Research/grounding-dino-tiny` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| `google/owlv2-base-patch16-ensemble` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

### 2.3. M2 `SigLIP 2` + `VectorGallery` Rust SIMD Text-to-Video Retrieval

| Model / Backend | Dim | Dataset / Query Set | `Recall@1` | `Recall@5` | Encode Latency (ms) | Gallery Query (ms) | Rust vs Python Speedup | Git SHA / Artifact |
|---|---|---|---|---|---|---|---|---|
| `google/siglip2-base-patch16-224` (`PythonVectorGallery`) | `768` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `1.00×` | `TBD` |
| `google/siglip2-base-patch16-224` (`cv_edge_sdk_rs`) | `768` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

### 2.4. M3 Video Mask Tracking (`SAM 2.1 Hiera-Tiny` + `BoundedMemoryBankPolicy`)

| Dataset | Memory Policy (`max_total_entries`) | $\mathcal{J}$ | $\mathcal{F}$ | $\mathcal{J}\&\mathcal{F}$ | FPS | Peak VRAM (MiB) | Git SHA / Artifact |
|---|---|---|---|---|---|---|---|
| `SA-V` (val) | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| `Ref-YouTube-VOS` (val) | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| `LVOS v2` (long-term val) | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

### 2.5. M4 Async `SmolVLM2-2.2B` Event Verification & Distillation Ablation

| Cấu hình | Quantization / Runtime | Event `F1` | False Alarm Rate | Mean Verify Latency (ms) | Peak VRAM (MiB) | Git SHA / Artifact |
|---|---|---|---|---|---|---|
| Heuristic / SigLIP2 Threshold Only (Baseline) | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| Async `SmolVLM2-2.2B-Instruct` | `4-bit NF4` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| Distilled Student Classifier (Teacher: `SmolVLM2`) | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

### 2.6. M5/M6 RTX 5060 `sm_120` Edge Runtime & MediaMTX E2E Soak

| Pipeline / Backend | Resolution | Sustained FPS | Mean Latency (ms) | Peak VRAM (MiB / `8151 MiB`) | `CV_VRAM_001/002` Events | Git SHA / Artifact |
|---|---|---|---|---|---|---|
| `SigLIP 2` Vision Encoder (`PyTorch` vs `ONNX CUDA` vs `TRT FP16`) | `224×224` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| Full 3-Tier Cascade (`MediaMTX` RTSP E2E Soak) | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
