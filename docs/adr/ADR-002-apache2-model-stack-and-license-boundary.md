# ADR-002: Bộ Model Mặc định `Apache-2.0` & Ranh giới Bản quyền Nghiêm ngặt

- **Trạng thái:** `Accepted`
- **Ngày:** `2026-12-14`

## Bối cảnh
Trong hệ sinh thái Open-Vocab VLM/CV có nhiều model phổ biến nhưng mang giấy phép không tương thích thương mại hóa sạch:
- `ultralytics` (`YOLO-World` / `YOLOE` trong gói `ultralytics`) mang giấy phép **`AGPL-3.0`**.
- `Qwen/Qwen2.5-VL-3B-Instruct` phát hành dưới **`Qwen Research License Agreement`** (phi thương mại / hạn chế nghiên cứu).

## Quyết định
1. **Giữ repo dưới giấy phép `MIT`** và chọn bộ model mặc định **100% `Apache-2.0`**:
   - Open-Vocab Grounder: `IDEA-Research/grounding-dino-tiny` (`Apache-2.0`) và/hoặc `google/owlv2-base-patch16-ensemble` (`Apache-2.0`).
   - Vision-Language Embedding: `google/siglip2-base-patch16-224` (`Apache-2.0`).
   - Video Mask Tracker: `facebook/sam2.1-hiera-tiny` (`Apache-2.0`).
   - Small VLM & Distillation Teacher mặc định: `HuggingFaceTB/SmolVLM2-2.2B-Instruct` (`Apache-2.0`).
2. **Cấm tuyệt đối `ultralytics`** bằng `ruff TID251` và test AST `test_import_boundaries.py` trên toàn repo (`src/`, `tests/`, `eval/`, `ops/`), không mở ngoại lệ.
3. **Cách ly Non-Commercial Research Teacher:** Nếu cần chạy ablation so sánh với `Qwen/Qwen2.5-VL-3B-Instruct` ở offline research, bắt buộc cấu hình `allow_non_commercial_teacher=True`; mặc định runtime (`False`) ném `AppError("CV_VLM_001")`.
4. **Bảo mật dữ liệu biên:** Bật `PRIVACY_MODE=strict` làm mặc định, chặn mọi kết nối VLM ra ngoài local host bằng `AppError("CV_VLM_004")`.

## Hệ quả
- Đảm bảo 100% đường dẫn production có thể đóng gói thương mại sạch mà không phụ thuộc `AGPL-3.0` hay giấy phép nghiên cứu hạn chế.
