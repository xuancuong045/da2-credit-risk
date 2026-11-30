---
name: package-submission
description: Danh sách kiểm tra đóng gói sản phẩm cuối (preds_valid.csv, predict.py, artifacts/, mã nguồn, REPORT.md) theo đúng TASK.md. Dùng khi đã chốt mô hình, trước khi kết thúc.
---

# Đóng gói sản phẩm

## 1. preds_valid.csv
- Đúng 2 cột `case_id, score`; đủ mọi hồ sơ tuần 44–51; không trùng `case_id`, không NaN.
- Sinh từ mô hình **chỉ fit trên tuần 0–43**.
- `python score.py preds_valid.csv --json score_valid.json` chạy thành công.

## 2. artifacts/ và predict.py
- `artifacts/` chứa mọi thứ cần để dự đoán: mô hình (mọi seed), bộ mã hóa, danh sách feature theo đúng thứ tự, tham số tiền xử lý.
- `predict.py --input <parquet> --output <csv>`: không có cột `target` vẫn chạy; chấp nhận tuần bất kỳ (kể cả > 51); chỉ đọc `artifacts/` và file đầu vào; không huấn luyện lại; danh mục chưa gặp khi fit không làm lỗi.
- Thử thật: tạo file con từ `features.parquet`, bỏ cột `target`, chạy `predict.py`, kiểm tra số dòng và NaN. Trên tuần 44–51, kết quả phải khớp `preds_valid.csv` (nếu `predict.py` dùng cùng mô hình) hoặc giải thích vì sao khác (nếu huấn luyện lại trên 0–51).

## 3. Mã nguồn
- Một lệnh (hoặc một chuỗi lệnh ghi rõ trong `REPORT.md`) chạy lại từ `features.parquet` ra `preds_valid.csv` và `artifacts/`.
- Seed cố định; không phụ thuộc biến trong phiên notebook.

## 4. REPORT.md
- Cách làm; feature đã loại/biến đổi và lý do (gồm kết luận rà soát leakage và thuộc tính nhạy cảm).
- Cửa sổ huấn luyện; mô hình trong `predict.py` fit trên tuần nào.
- Dán nguyên output `score.py`.
- Thời gian chạy toàn quy trình, RAM ước tính, hạn chế đã biết.

## 5. Rà soát cuối
- Gọi subagent `reviewer`; xử lý mọi vấn đề NGHIÊM TRỌNG trước khi kết thúc.
