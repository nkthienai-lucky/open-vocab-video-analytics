# open-vocab-video-analytics

**Project 3 (`AI-Engineer-CV`) — Multimodal Open-Vocabulary Video Analytics, Video Mask Tracking & Small VLM Distillation trên RTX 5060 8GB VRAM**

> **Trạng thái hiện tại:** `M0–M6 + Edge Optimization Waves 1–3 & Production Release` (`43ba1b5` + `Wave 3 Soak/Observability`: **87 CPU unit/integration tests** + **`bluenviron/mediamtx:1.12.2` RTSP TCP `900` frames** `854×480` trên `RTX 5060`: **`53.16 FPS`** pipeline compute / `18.811 ms`, **`29.12 FPS`** stream wall, **`3226 MiB`** peak NVML `<= 6656 MiB`, `OWLv2 TRT FP16` `23.7 FPS`, `/readyz` + `/metrics` Prometheus + `ops/demo_server.py` + `ops/docker-compose.yml`, `0` `CV_VRAM_001/002`).  
> **Nền tảng tái sử dụng:** Xây dựng trực tiếp trên [**`cv-edge-sdk v0.1.0`**](https://github.com/nkthienai-lucky/cv-edge-sdk) (`ba592bca457641d4506b2970bba999a5e4f8d105`) và tuân thủ [`AI-Engineer-CV-Roadmap/CONVENTIONS.md`](https://github.com/nkthienai-lucky/AI-Engineer-CV-Roadmap/blob/main/CONVENTIONS.md).

---

## Quick Start: search your own videos

You need Linux (or WSL2), an NVIDIA GPU with a driver that supports CUDA 12.8, `git` and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/nkthienai-lucky/open-vocab-video-analytics
cd open-vocab-video-analytics
uv run --extra gpu python ops/demo_server.py --videos /path/to/your/videos
```

When it prints `open http://127.0.0.1:8088`, open that page and type an English query. Each result shows the crop that was matched, the file, the time range in which the object was indexed and the time of the best match.

- **First run downloads:** Python 3.12 if missing, the packages in the `gpu` extra (PyTorch cu128 and others, several GB), and two Apache-2.0 models from Hugging Face into `~/.cache/huggingface`: [`google/owlv2-base-patch16-ensemble`](https://huggingface.co/google/owlv2-base-patch16-ensemble) (~620 MB) and [`google/siglip2-base-patch16-224`](https://huggingface.co/google/siglip2-base-patch16-224) (~1.5 GB). No TensorRT engines or datasets are needed.
- **The index is persistent.** It lives in `data/demo-index/<folder>-<hash>/` inside this repo (gitignored), never in your folder, and includes small JPEG crops of the indexed objects. Running the same command again only indexes new or changed files; delete that directory to start over.
- **What is searchable:** the detector looks for `person, car, bus, truck, motorcycle, bicycle, dog, cat, horse, cow, bird, boat, airplane, train, animal` and search ranks the objects it found. For other objects pass `--prompts "forklift, helmet, person"` (changing the prompts re-indexes the folder).
- **Limits:** search always returns the nearest objects, even when nothing in the videos matches. Time ranges span the first to the last indexed sighting of a track; a track is sampled, and one object can be split into several tracks. Indexing runs before the page opens, so start with a few short clips.

`--port` changes the port. `--grounder omdet-turbo` (needs `uv sync --extra gpu --extra omdet`; falls back to OWLv2 with a warning if `timm` or the weights are missing) indexes with OmDet-Turbo, which gave more recall and better text-to-moment retrieval on DAVIS but lower precision and weaker results on classes outside the benchmark vocabulary; the default is unchanged, see STATUS section 2.14. Without `--videos` the same script starts the older live scenario demo (section 3).

**Grounding profile.** `PipelineConfig.for_open_vocab` (what the live demo and your own pipelines use) admits low-score OWLv2 boxes by objectness, drops low-score boxes that a pool of ~1270 other names explains better than your prompt, and confirms a track after three hits (STATUS section 2.15). On DAVIS it raises recall (dev `0.291 -> 0.380`) without a measurable precision change and without more false tracks for prompts of absent classes. It was measured with 15 prompts that are LVIS names, plus a 15-synonym and a 15-name unseen vocabulary; STATUS section 2.17 later measured hypernyms, colour attributes, a 64-label vocabulary, Vietnamese prompts, retrieval and four-stream live capacity on the dev videos: the new default found more of the annotated objects in four of the five prompt sets where either profile emits anything, but with hypernym or short English prompts it emits more false boxes per frame (`+0.19` / `+0.14`), with colour phrases recall was `0.018` lower (not distinguishable) and false boxes fell, Vietnamese prompts return nothing in either profile, and live capacity is unchanged. **Use `PipelineConfig.for_open_vocab_classic` (or `python ops/demo_server.py --classic-profile`) if your prompts are hypernyms or short generic English nouns (`vehicle`, `a dog`) and the false-box rate matters more than recall (those are the only sets where the new default emitted measurably more false boxes), if ID-switch stability on a vocabulary of dozens of labels matters (`+1.12` per 1k GT, CI `0.00` to `+2.48`), or if you need the earliest possible alert on low-score objects (three-hit confirmation delays them). For colour phrases (`white van`, `person wearing a red jacket`) the dev recall difference was not distinguishable from zero and the new default had fewer false boxes and higher precision; with `64` labels it had higher recall and precision; Vietnamese prompts return nothing with either profile.** Detectors that report no objectness or margin (OmDet-Turbo, the CPU edge grounder) are already built on the classic profile.

**CPU edge student (opt-in, not a default).** `create_open_vocab_grounder("cpu-edge", model_dir=...)` loads a `D-FINE-N` student that takes prompts as text and runs on OpenVINO CPU in about `21 ms` per frame (OWL-ViT base/32 on the same CPU, `287 ms`; `14.6` against `2.6` detector results per second on a paced `30 fps` stream), with no torch at run time. It is **not** at B's accuracy on the DAVIS dev videos (Recall* `0.583` vs `0.673`, paired interval `-0.271` to `+0.003`, pre-registered gate `-0.050`), so nothing selects it; on LVIS names that were held out of its training (no box, name or pseudo-label of them; near neighbours such as gull or pigeon were trained) it keeps about two thirds of OWL-ViT's AP50 (`0.266` vs `0.404`; the earlier student kept `0.175`). The weights are not in git; build them with `training/cpu_edge/` and read STATUS section 2.18 (scope, disclosures, where it loses) before using it.

---

## 1. Tổng quan Kiến trúc (3-Tier Fast-Slow Cascade + VRAM Budget Governor)

`open-vocab-video-analytics` giải quyết bài toán truy vấn video bằng ngôn ngữ tự nhiên (natural-language retrieval), phát hiện/theo dõi mặt nạ vật thể từ vựng mở (open-vocab grounding & referring mask tracking) và xác minh sự kiện ngữ nghĩa bằng Small VLM trên phần cứng edge **1 GPU RTX 5060 (`8151 MiB` VRAM, Blackwell `sm_120`)**, với kiến trúc **3-Tier Fast-Slow Cascade** điều phối bởi **`VramBudgetGovernor`**:

```mermaid
flowchart LR
    VMS["MediaMTX (RTSP / WebRTC VMS)"] -->|"cv_edge_sdk.ingest (NVDEC / OpenCV)"| MG["cv_edge_sdk.ingest.MotionGate"]

    subgraph T1["Tier 1 — Hot Path (~1.8–2.2 GB VRAM)"]
        GR["Keyframe-Gated Open-Vocab Grounder (Grounding-DINO-Tiny / OWLv2, Apache-2.0)"]
        TRK["cv_edge_sdk.tracking.UnifiedTracker (Rust PyO3)"]
        EMB["SigLIP 2 ViT-B/16 (dim=768, Apache-2.0)"]
        GR --> TRK --> EMB
    end

    MG -->|"motion / keyframe"| GR
    MG -->|"static_skip"| TRK

    subgraph IDX["Semantic Video Index (CPU + Rust SIMD)"]
        VG["cv_edge_sdk.reid.VectorGallery (dim=768, Rust SIMD)"]
        DB["cv_edge_sdk.runtime.SQLiteWalConnection"]
        HUB["cv_edge_sdk.runtime.LiveFrameHub"]
    end

    EMB --> VG
    TRK --> DB
    TRK --> HUB

    subgraph T2["Tier 2 — On-Demand Mask (~1.4–1.8 GB VRAM)"]
        SAM["SAM 2.1 Hiera-Tiny (Apache-2.0) + BoundedMemoryBankPolicy"]
    end

    subgraph T3["Tier 3 — Async Slow VLM & Distillation (~3.0–3.5 GB 4-bit)"]
        VLM["SmolVLM2-2.2B-Instruct (NF4, Apache-2.0)"]
        DIST["Distilled Event Student (Light Classifier)"]
        VLM -.->|"offline distill"| DIST
    end

    GOV["VramBudgetGovernor (Hard Ceiling 6656 MiB / 8151 MiB)"]
    GOV <--> T1
    GOV <--> T2
    GOV <--> T3

    Q["Natural-Language Query API"] --> VG
    VG -->|"candidate windows / boxes"| T2
    T2 -->|"masklets (J&F)"| DB
    DB -->|"ambiguous events"| T3
```

### Quy hoạch Ngân sách VRAM cho RTX 5060 (`8151 MiB` vật lý, Trần cứng `6656 MiB`)

| Chế độ vận hành (`GovernorState`) | Thành phần thường trú trên GPU | Dự toán VRAM | Cơ chế bảo vệ |
|---|---|---|---|
| **`HOT_ONLY`** (Trạng thái nền) | CUDA/cuBLAS context + `Grounding-DINO-Tiny` (FP16) + `SigLIP 2 ViT-B/16` (FP16) | ~`1.8–2.2 GB` | `UnifiedTracker` & `VectorGallery` chạy trên CPU/Rust SIMD (`0` VRAM) |
| **`MASK_ACTIVE`** (Burst phân đoạn) | `HOT_ONLY` + `SAM 2.1 Hiera-Tiny` (BF16/FP16) với **Bounded Memory Bank** (`<= 8` frame slots) | ~`3.5–4.0 GB` | Evict memory slot FIFO ngoài seed frame + cửa sổ trượt `6` frame |
| **`VLM_BURST`** (Xác minh bất đồng bộ) | `SigLIP 2` + `SmolVLM2-2.2B` (`4-bit NF4` `bitsandbytes`), tạm offload Tier 1a/Tier 2 nếu cần | `<= 6.5 GB` (`6656 MiB`) | Từ chối / xếp hàng (`CV_VRAM_001`) nếu `active + request > 6656 MiB` |
| **`SHEDDING`** (Phòng thủ khẩn) | Hạ tải Tier 2 & Tier 3 khi bắt được `CUDA OOM` (`CV_VRAM_002`), giữ sống Hot Path | ~`1.8 GB` | Tự phục hồi có kiểm soát qua hysteresis cooldown |

---

## 2. Lộ trình Milestone (`M0–M6`)

| Milestone | Phạm vi chính | Trạng thái |
|---|---|---|
| **M0** | Khởi tạo repo, `LICENSE` (MIT), `.gitignore`, `STATUS.md` (`TBD`), `LESSONS.md`, `docs/01..03`, `ADR-001..004`, và **M1 Design Spec** qua Adversarial Spec Audit | **Done** |
| **M1** | **Layer 6+2 first** (`pyproject.toml`, `./ops/verify.sh`, CI + `cv_edge_sdk_rs`, `TID251`, `mypy --strict`, `AGENTS.md`), `OV_ERROR_REGISTRY`, Pydantic schemas, `VramBudgetGovernor`, `SemanticVideoIndex` (`VectorGallery` + `SQLiteWalConnection`), `HotPathPipeline`, `MaskRLE` + `J&F` + `BoundedMemoryBankPolicy` + `hypothesis` & real-fixture tests | **Done** (`157fa9c`) |
| **M2** | Open-Vocab Grounding (`Grounding-DINO-Tiny` / `OWLv2`) & `SigLIP 2` (`dim=768` + sigmoid calibration) — Benchmark `LVIS v1.0` (`OWLv2 AP=0.5410`: **oracle-candidate vocabulary, 100-image subset, not comparable to standard LVIS AP**; prompt cả `1203` lớp trên cùng 100 ảnh: **`AP=0.5652`**, so với `0.5971` khi dùng prompt oracle với cùng hậu xử lý — `e425584`, [artifact](./docs/benchmarks/m2_lvis_owlv2_full_vocab.json), [control](./docs/benchmarks/m2_lvis_owlv2_oracle_matched.json)) & Retrieval trên `VectorGallery` Rust SIMD (`R@1=0.7500` trên **`250` GT crops từ `37` ảnh**, `108` queries) — caveats trong [STATUS.md §2.2–2.3](./STATUS.md) | **Done** (`7ca2413`) |
| **M3** | Video Mask Tracking với `SAM 2.1 Hiera-Tiny` + `BoundedMemoryBankPolicy` — Benchmark `DAVIS-2017 val` ($\mathcal{J}\&\mathcal{F}=0.8333$) + `1,800`-frame soak (`432.3 MiB`); `SA-V`, `Ref-YouTube-VOS`, `LVOS v2` chờ archive | **Done** (`b6942a0`, core + `DAVIS-2017` + soak) |
| **M4** | Async `SmolVLM2-2.2B-Instruct` (`4-bit NF4`) Event Verification + Student Distillation & Ablation (`Baseline F1=0.6957` -> `SmolVLM2 F1=0.8889` -> `Student CPU F1=0.9286`, `0 MiB` extra VRAM; **n = `15` eval videos / `45` video-query pairs, một split; `0.9286` vs `0.8889` chênh đúng 1 true positive; `37/45` cặp eval dùng lại query có trong train** — [STATUS.md §2.5](./STATUS.md)) | **Done** (`7c9fd38`) |
| **M5** | RTX 5060 `sm_120` Optimization (`ONNX CUDA` / `TRT 10.16 FP16`, `CV_MODEL_004` Precision Gate, Soak Test `VramBudgetGovernor` 3-Tier) | **Done** (`e4f0c42`) |
| **M6** | FastAPI Query/Ingest Service + `LiveFrameHub` + `MediaMTX` RTSP/WebRTC Integration + Final E2E Audit | **Done** (`4097243`) |
| **Waves 1–3 & Release** | Edge Inference (`OWLv2 TRT FP16`, `NV12`/adaptive frame pacing, `SmolVLM2` NF4+BF16 vision, `SAM 2.1` occlusion skip, dedup query + SQLite WAL retention, `/readyz`, `/metrics` Prometheus, `ops/docker-compose.yml`, `ops/demo_server.py`, `900`-frame MediaMTX soak) | **Done** (`d009035` → `43ba1b5` + Soak/Ops) |

### Đa luồng 4 camera: throughput và chất lượng đọc cùng nhau

`539.38 FPS` (Wave 9B) là throughput **unpaced**, detector chỉ cập nhật trên `28/800` frame. Đo lại theo thời gian thực (4 camera DAVIS × `30 FPS`, `RTX 5060`, commit `0b1daa1`, lần chạy 1; [artifact](./docs/benchmarks/wave9b_multistream_paced.json), [lần chạy 2](./docs/benchmarks/wave9b_multistream_paced_run2.json), chi tiết ở [STATUS.md §2.8](./STATUS.md)):

| Cấu hình | FPS xử lý (trên `120` đưa vào) | Fresh-detection Hz (4 cam) | Detection age p95 | Box recall@0.5 |
|---|---|---|---|---|
| Sync, `B=1` | `116.4` | `24.85` | `137.7 ms` | `0.573` |
| Async, dynamic `B=4` (cấu hình `539 FPS`) | `119.7` | `25.55` | `236.1 ms` | `0.541` |

Async giữ được gần như mọi frame nhưng detection cũ hơn và recall thấp hơn sync.

### Chất lượng: text -> moment retrieval và tracking trên DAVIS-2017 val

15 video dev để chọn cấu hình, 15 video test chạy một lần cho mỗi cấu hình, cộng thêm một lần chạy lại sau khi sửa bug zoom ở bù chuyển động (không tune lại). Trước = `b17c484` (hành vi của `499cc44`), sau = `7deeea4` cho tracking và `dfd66fd` cho retrieval, `RTX 5060`. CI 95% bootstrap theo video với tracking, theo nhóm query cùng tập video đích với retrieval. Chi tiết và caveats ở [STATUS.md §2.9](./STATUS.md).

| Tập test (15 video) | Trước | Sau | Delta [95% CI] | Artifact |
|---|---|---|---|---|
| Tracking F1, detection trễ 3 frame | `0.343` | `0.385` | `+0.042` [`+0.001`, `+0.096`] | [paired](./docs/benchmarks/quality_tracking_test_final_zoomfix_vs_baseline.json) |
| Tracking F1, detection trễ 6 frame | `0.289` | `0.307` | `+0.018` [`-0.008`, `+0.062`], chưa kết luận được | [paired](./docs/benchmarks/quality_tracking_test_final_zoomfix_vs_baseline.json) |
| MOTA, detection trễ 3 frame | `0.017` | `0.079` | `+0.062` [`+0.001`, `+0.138`] | [paired](./docs/benchmarks/quality_tracking_test_final_zoomfix_vs_baseline.json) |
| Tracking F1, sync | `0.469` | `0.469` | không đổi | [paired](./docs/benchmarks/quality_tracking_test_final_zoomfix_vs_baseline.json) |
| Text -> moment R@5 (30 queries; sync only; async retrieval not measured) | `0.500` | `0.500` | không đổi | [paired](./docs/benchmarks/quality_retrieval_test_final_vs_baseline.json) |
| Text -> moment MRR (30 queries; sync only; async retrieval not measured) | `0.483` | `0.483` | không đổi | [paired](./docs/benchmarks/quality_retrieval_test_final_vs_baseline.json) |

Phần cải thiện đến từ bù chuyển động vật thể cho detection async (`async_object_motion`). Bỏ mạo từ trong prompt OWLv2, text templates, top-3 mean và lexical boost không cải thiện dev nên tắt. Ngưỡng "no confident match" chọn trên dev không chuyển sang test (nhận nhầm `5/10` query không tồn tại). Query do Claude viết, chưa được người kiểm tra.

---

## 3. Vận hành Production & Demo (`ops/`)

- **Kiểm chứng CI/CPU (`./ops/verify.sh`):** chạy `ruff format`, `ruff check` (`TID251`), `mypy --strict` (`32` source files), và `pytest tests/unit tests/integration` (`87 passed`).
- **Hạ tầng Docker (`MediaMTX` + `Prometheus` + `Grafana`):**
  ```bash
  docker compose -f ops/docker-compose.yml up -d
  ```
  - `ops/prometheus.yml` scrape `/metrics` tại `host.docker.internal:8088` mỗi `5s` và nạp 5 alert rules từ `ops/alert_rules.yml` (`OvStreamDown`, `OvStreamReconnecting`, `OvVramNearCeiling`, `OvVlmQueueDrops`, `OvHighConsecutiveErrors`); `/readyz` trả `200` khi stream + VRAM governor khỏe hoặc `503` khi degraded. (Nếu Prometheus chạy trong container Docker trên Linux, khởi chạy server với `--host 0.0.0.0` để gateway Docker kết nối được tới cổng `8088`.)
  - Grafana OSS (`http://127.0.0.1:3000`, anonymous viewer) tự động provision datasource `Prometheus` và dashboard `ops/grafana/dashboards/ov_analytics_overview.json`.
- **Extended VOS Benchmark Harness (`SA-V`, `LVOS v2`, `Ref-YouTube-VOS`):**
  ```bash
  PYTHONPATH=. .venv/bin/python eval/bench_m3_extended_vos.py --dataset sav --data-dir /path/to/sav_val
  ```
- **Interactive 3-Tier Demo UI (`ops/demo_server.py`):**
  ```bash
  PYTHONPATH=. .venv/bin/python ops/demo_server.py --host 127.0.0.1 --port 8088
  ```
  `--detector omdet-turbo-trt` (opt-in, default `owlv2`) runs OmDet-Turbo on a TensorRT FP16 engine. It needs `timm` (`--extra omdet`), the cached weights and `data/models/omdet_turbo_dyn_fp16.engine` (`python -m eval.build_omdet_trt_engine`) and falls back to OWLv2 with a one-line warning if any is missing or the engine does not load. On an idle RTX 5060 its `ground()` p50 is `8.24 ms` against `21.73 ms` for the OWLv2 engine, with `15` labels and the same frames (STATUS section 2.16). It did not meet the pre-registered rule for becoming the default (dev precision lower bound and unseen-vocabulary F1), so it stays opt-in. All of its comparisons are against the classic profile (`for_open_vocab_classic`, the live default before STATUS section 2.15), not against the new default; the TensorRT grounder always runs on the classic profile because OmDet-Turbo reports neither objectness nor margins. OmDet-Turbo code and weights are Apache-2.0 (its model card); the terms of its training data were not verified.

- **Thay đổi API ở `/api/v1/query` (`run_id`, định dạng `uid`):** mỗi phần tử `matches[]` có thêm trường `run_id` (int, `>= 0`). Một track được định danh bằng bộ ba `(run_id, cam_id, track_id)`; `track_id` một mình có thể lặp lại sau khi restart. `uid` nên được coi là chuỗi opaque: run `0` giữ dạng cũ `cam:track:frame`, các run sau có dạng `cam:track~run:frame`. Một *run* là phiên ghi của **một instance `SemanticVideoIndex`**: hai instance không trộn track với nhau, nhưng nhiều pipeline dùng chung một instance thì chung run và `track_id` cùng camera vẫn có thể trùng. Embedding chỉ được trả về cho đúng encoder đã tạo ra nó (model id + revision).
- **Moment trong kết quả query:** `matches[]` có thêm `frame_idx`, `bbox_xyxy` (của observation được chấm điểm) và `track_t_start_ms` / `track_t_end_ms` (lần index đầu và cuối của track); `t_start_ms` / `t_end_ms` giữ nguyên nghĩa là timestamp của observation đó. Với `PipelineConfig.store_thumbnails=True` (mặc định tắt), `GET /api/v1/observations/thumbnail?uid=...` trả JPEG của đúng crop đã được embed, hoặc `404`; không thay bằng crop khác của track.

---

## 4. Mục lục Tài liệu & ADRs

| Tài liệu | Nội dung chính |
|---|---|
| **[STATUS.md](./STATUS.md)** | Bảng trạng thái Milestone `M0–M6` & **Benchmark Ledger** (khởi tạo `TBD` 100%, chỉ ghi số đo thật) |
| **[LESSONS.md](./LESSONS.md)** | Tách bạch **Pre-Code Research** (RTX 5060, SAM 2.1, VLM license, `cv-edge-sdk v0.1.0`) và **Post-Execution Incidents** |
| **[01 — PRD & Scope](./docs/01-PRD-AND-SCOPE.md)** | Bài toán, 3 luồng người dùng, Goals/Non-Goals/Anti-Goals, KPI Target Gates, Dataset Matrix & `M0–M6` |
| **[02 — System Architecture](./docs/02-ARCHITECTURE.md)** | Luồng 3-Tier Fast-Slow Cascade, Ma trận tái sử dụng `cv-edge-sdk v0.1.0`, `VramBudgetGovernor`, Multi-input ONNX/TRT boundary |
| **[03 — Datasets, Benchmarks & Conventions](./docs/03-DATASETS-BENCHMARKS-AND-CONVENTIONS.md)** | Chuẩn dataset/metric (`AP`, `J&F`, `Recall@K`), chính sách bản quyền & `OV_ERROR_REGISTRY` (14 mã `CV_*`) |
| **[M1 Design Spec](./docs/superpowers/specs/2026-12-14-m1-guardrails-sdk-bridge-and-core-contracts-design.md)** | Đặc tả triển khai chi tiết **M1** (đã qua Adversarial Spec Audit) |

### Architecture Decision Records (ADRs)

- **[ADR-001](./docs/adr/ADR-001-three-tier-fast-slow-cascade-and-vram-governor.md):** Kiến trúc 3-Tier Fast-Slow Cascade & `VramBudgetGovernor` cho RTX 5060 `8151 MiB` VRAM
- **[ADR-002](./docs/adr/ADR-002-apache2-model-stack-and-license-boundary.md):** Bộ model mặc định `Apache-2.0` (`Grounding-DINO-Tiny`, `SigLIP 2`, `SAM 2.1 Hiera-Tiny`, `SmolVLM2-2.2B`), loại trừ `Qwen2.5-VL-3B` khỏi runtime thương mại mặc định & cấm `ultralytics` (`AGPL-3.0`)
- **[ADR-003](./docs/adr/ADR-003-cv-edge-sdk-v010-reuse-and-multi-tensor-boundary.md):** Tái sử dụng `cv-edge-sdk v0.1.0` & Ranh giới `MultiTensorRunner` bên cạnh `TensorRunner` đơn đầu vào
- **[ADR-004](./docs/adr/ADR-004-bounded-streaming-memory-bank-for-long-videos.md):** `BoundedMemoryBankPolicy` chống OOM cho `SAM 2.1` trên video dài (`LVOS v2` / RTSP liên tục)
