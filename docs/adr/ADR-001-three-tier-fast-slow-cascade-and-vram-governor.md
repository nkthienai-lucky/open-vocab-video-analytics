# ADR-001: Kiến trúc 3-Tier Fast-Slow Cascade & `VramBudgetGovernor` cho RTX 5060 `8151 MiB` VRAM

- **Trạng thái:** `Accepted`
- **Ngày:** `2026-12-14`

## Bối cảnh
Hệ thống phân tích video từ vựng mở cần đồng thời 4 năng lực nặng:
1. Open-vocab grounding (`Grounding-DINO-Tiny` / `OWLv2`, ~`0.8–1.0 GB` FP16)
2. Semantic embedding (`SigLIP 2 ViT-B/16`, ~`0.5–0.7 GB` FP16)
3. Referring video mask tracking (`SAM 2.1 Hiera-Tiny`, ~`1.5–1.8 GB` BF16)
4. Event reasoning VLM (`SmolVLM2-2.2B-Instruct`, ~`3.0–3.5 GB` 4-bit NF4)

Trên GPU đích `NVIDIA GeForce RTX 5060` (`8151 MiB` VRAM, `sm_120`), tổng bộ nhớ khi giữ thường trú + activation spikes cả 4 thành phần cùng lúc sẽ tiệm cận hoặc vượt `8151 MiB`, gây `CUDA OOM` và sập pipeline.

## Các phương án đã cân nhắc
1. **Phương án A (Chọn): Decoupled 3-Tier Fast-Slow Cascade điều phối bởi `VramBudgetGovernor`**
   - Tier 1 (`HOT_ONLY`, ~`1.8–2.2 GB`): `MotionGate` + keyframe-gated Grounder + `UnifiedTracker` (CPU/Rust) + `SigLIP 2` -> `VectorGallery` (CPU/Rust SIMD).
   - Tier 2 (`MASK_ACTIVE`, ~`3.5–4.0 GB`): Kích hoạt `SAM 2.1` theo nhu cầu/truy vấn với `BoundedMemoryBankPolicy`.
   - Tier 3 (`VLM_BURST`, `<= 6656 MiB`): Chạy bất đồng bộ `SmolVLM2` 4-bit; `VramBudgetGovernor` tự động shed/suspend Tier 2 hoặc offload Tier 1a khi tổng dự toán vượt trần cứng `6656 MiB`.
2. **Phương án B (Loại): Track-First không dùng Grounding Detector** — nhẹ VRAM hơn nhưng yếu ở long-tail (`LVIS` rare classes).
3. **Phương án C (Loại): VLM-First End-to-End** — FPS rất thấp (`1–3 FPS`) và bỏ phí `UnifiedTracker` / `VectorGallery` từ `cv-edge-sdk`.

## Quyết định & Hệ quả
- Chọn **Phương án A** với hai ngưỡng tách biệt (tránh double-counting WDDM/CUDA context): ngân sách model quản lý `hard_ceiling_mb = 6656 MiB` và ngưỡng phần cứng toàn thiết bị `physical_vram_mb - driver_safety_margin_mb = 7639 MiB` (`8151 - 512`).
- Tách bạch `active_leases` (đang thực thi — cấm shed giữa chừng) với `resident_mb` (weights đang cache) và nhả lock trước khi chạy callback `shed_fn` để loại trừ ABBA deadlock.
- **Hệ quả tích cực:** Hot Path chạy liên tục tốc độ cao, zero OOM trên RTX 5060 8GB, khai thác tối đa Rust `UnifiedTracker` & `VectorGallery` trên CPU.
- **Đánh đổi:** Cần thiết kế `VramBudgetGovernor` deterministic và kiểm thử bằng `hypothesis` ngay từ `M1`.
