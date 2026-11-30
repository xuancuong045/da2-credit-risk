---
name: time-split-eval
description: Cách đánh giá và so sánh hai cấu hình mô hình theo thời gian (tách theo WEEK_NUM, Gini từng tuần, metric ổn định, nhiều seed). Dùng mỗi khi cần quyết định giữ hay bỏ một thay đổi (feature, tham số, mô hình).
---

# Đánh giá theo thời gian và quy tắc chọn biến thể

## Tách dữ liệu
- Train = tuần 0–43, Valid = tuần 44–51 (cố định theo `TASK.md`).
- Cần tập con để early stopping hoặc chọn tham số → lấy **các tuần cuối của Train** (ví dụ fit 0–39, dừng sớm trên 40–43). Không xáo trộn ngẫu nhiên, không dùng Valid để fit hay dừng sớm.
- Muốn kiểm tra một kết luận có bền theo thời gian không: lặp lại phép so sánh trên một mốc sớm hơn (ví dụ fit 0–31, đánh giá 36–43) trước khi chạm Valid.

## Chấm điểm
- Luôn chấm bằng `python score.py <file.csv> --json <out.json>` để mọi so sánh cùng một công thức.
- Đọc cả `gini_overall` lẫn `stability`, và nhìn **Gini từng tuần**: một thay đổi tăng Gini trung bình nhưng làm Gini giảm dần theo tuần (hệ số góc âm) là dấu hiệu xấu cho các tuần sau Valid.

## So sánh hai cấu hình A và B
1. Chạy mỗi cấu hình với **≥ 3 seed** (đổi mọi seed ngẫu nhiên của thuật toán), giữ nguyên dữ liệu và cách tách.
2. So **trung bình dự đoán của các seed** (ensemble) giữa A và B, không so một seed lẻ.
3. Đếm số tuần Valid mà B có Gini cao hơn A.
4. Nhận B khi chênh lệch dương **và** B thắng ở phần lớn số tuần. Nếu chênh lệch nhỏ hơn dao động giữa các seed của cùng cấu hình, coi như không khác biệt — giữ cấu hình đơn giản hơn.
5. So công bằng: khi so "mô hình ghép" với "mô hình đơn", cho hai bên cùng số mô hình thành phần (ví dụ 3+3 so với 6 seed), vì lấy trung bình nhiều mô hình hơn tự nó đã tăng nhẹ điểm.

## Ghi chép
Mỗi thí nghiệm một dòng trong `EXPERIMENTS.md`:

| # | Thay đổi | Seeds | gini_overall | stability | Tuần thắng / 8 | Quyết định |
|---|---|---|---|---|---|---|

Lưu ý: Valid đã được dùng để chọn nhiều lần thì không còn khách quan; ghi rõ điều này trong `REPORT.md`.
