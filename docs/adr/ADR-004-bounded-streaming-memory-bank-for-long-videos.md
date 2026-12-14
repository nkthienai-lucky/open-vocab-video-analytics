# ADR-004: `BoundedMemoryBankPolicy` cho `SAM 2.1` trên Video Dài (`LVOS v2` / RTSP)

- **Trạng thái:** `Accepted`
- **Ngày:** `2026-12-14`

## Bối cảnh
`facebook/sam2.1-hiera-tiny` lưu trữ feature map và object pointer vào memory bank để duy trì nhất quán mặt nạ qua các frame. Ở cài đặt mặc định trên clip ngắn (`SA-V`), bộ đệm lịch sử có thể giữ nhiều frame; nhưng trên benchmark dài hạn **`LVOS v2`** (trung bình `> 1` phút, có chuỗi hàng nghìn frame) hoặc luồng camera RTSP liên tục, việc giữ không giới hạn `non_cond_frame_outputs` làm bộ nhớ tăng tuyến tính O(T) và gây OOM trên RTX 5060 `8151 MiB`.

## Quyết định
1. Tách chính sách quản lý bộ đệm thành lớp thuần logic có thể kiểm chứng độc lập **`BoundedMemoryBankPolicy`** ngay từ **`M1`**:
   - **Seed / Conditioning Frames (`max_pinned_seed_frames=1` mặc định, `pin_first_seed=True`):** Ghim cố định frame khởi tạo prompt (anchor đối tượng), không bị evict trong suốt vòng đời tracklet (kể cả khi `record_frame(seed_idx, is_seed=False)` được gọi lại). Nếu xuất hiện thêm `is_seed=True` vượt quá `max_pinned_seed_frames` khi `pin_first_seed=True`, frame mới được hạ cấp vào cửa sổ trượt `recent` thay vì đẩy seed gốc ra.
   - **Sliding Window Frames (`max_recent_frames=6` mặc định) & Hard Cap (`max_total_entries=8` mặc định):** Trên mọi lần chèn (cả seed lẫn non-seed), tổng slot thường được cắt FIFO về `min(max_recent_frames, max_total_entries - len(seeds))` để bất biến `len(seeds) + len(recent) <= max_total_entries` luôn đúng tuyệt đối.
2. Mỗi bước `record_frame(frame_idx, is_seed=False)` trả về `evicted_frames` để tầng adapter GPU ở `M3` xóa ngay tensor khỏi `inference_state` và phát log/cảnh báo `CV_MASK_003` (mức tần suất được rate-limit).
3. Kiểm chứng bất biến bằng `hypothesis` (`len(bank) <= max_total_entries`, `frame_idx >= 0`, seed frame không bao giờ bị evict qua `10,000` frame giả lập).

## Hệ quả
- Dung lượng VRAM của Tier 2 (`SAM 2.1`) bị chặn trên **O(1)** theo thời lượng video, bảo vệ an toàn `LVOS v2` và RTSP 24/7 trong trần `6656 MiB`.
