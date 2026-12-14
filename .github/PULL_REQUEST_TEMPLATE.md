## Summary
- <!-- Mô tả ngắn gọn thay đổi này làm gì và tại sao cần -->

## Scope & Key Files
- <!-- Liệt kê các file/module chính bị tác động -->

## Verification Evidence
<!-- Chỉ ghi lệnh đã chạy thực tế và kết quả/SHA/artifact thực đo; tuyệt đối không điền số ước lượng -->
- Local gate: `<!-- e.g. ./ops/verify.sh — PASS (ruff, mypy --strict, pytest, cargo test) -->`
- Additional checks: `<!-- e.g. integration/E2E/benchmark command + output if applicable -->`

## Review & Merge Checklist
- [ ] Tách nhánh từ `origin/main` mới nhất (`feat/`, `fix/`, `docs/`, `refactor/`, `chore/`), không code trực tiếp trên `main`.
- [ ] `./ops/verify.sh` (và test hồi quy/parity liên quan) PASS 100% ở local.
- [ ] Toàn bộ Required Status Checks trên GitHub Actions CI xanh 100%.
- [ ] Đã qua 1 lượt review đối kháng trên diff và xử lý hết finding (nếu có).
- [ ] Đã đồng bộ `STATUS.md` / `LESSONS.md` / `README.md` nếu đổi trạng thái milestone hoặc số đo thực nghiệm.
- [ ] Không lọt secrets, credential, license cấm (`ultralytics` sau `BaseDetector`, `openssl-sys` trong `Cargo.lock`).
