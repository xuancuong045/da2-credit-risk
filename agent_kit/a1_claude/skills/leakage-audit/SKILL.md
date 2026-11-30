---
name: leakage-audit
description: Quy trình rà soát leakage theo thời điểm thông tin, feature mã hóa thời gian và thuộc tính nhạy cảm bằng dữ liệu. Dùng sau khi khám phá dữ liệu và trước khi chốt danh sách feature.
---

# Rà soát leakage và thuộc tính nhạy cảm

Mục tiêu: mỗi cột giữ lại phải là thông tin **có sẵn tại `date_decision`**, không gián tiếp mã hóa thời gian, và không mang thông tin giới tính. Kiểm tra bằng số liệu, không chỉ đọc tên cột. Ghi kết luận từng nhóm cột vào `REPORT.md`.

## 1. Thông tin sau ngày quyết định
Dữ liệu được trích xuất khoảng 14 ngày sau `date_decision`.
- Cột ngày (`D`, đã là số ngày so với `date_decision`): đếm tỷ lệ giá trị > 0 (sau ngày quyết định) theo từng cột. Phân biệt ngày **dự kiến** trong tương lai (ví dụ ngày hết hạn hợp đồng — hợp lệ) với **sự kiện đã xảy ra** sau ngày quyết định (không hợp lệ).
- Cột có thể ghép thành một mốc thời gian (năm + tháng, ngày + số tiền tương ứng...): dựng mốc đó và so với `date_decision`.
- Cột tổng hợp (`__max`, `__sum`, `__count`...) có thể gộp cả bản ghi sau ngày quyết định nếu bảng gốc có bản ghi như vậy.

## 2. Feature mã hóa thời gian
- Tính tương quan hạng Spearman giữa từng feature số và `WEEK_NUM` trên Train; xem kỹ các cột có |rho| lớn.
- Vẽ hoặc in trung vị / tỷ lệ thiếu của cột theo tuần: cột đơn điệu theo thời gian, hoặc chỉ xuất hiện từ một giai đoạn, có thể giúp Valid nhưng hỏng ở các tuần sau.
- Cột năm/tháng lịch, "số năm kể từ...", bộ đếm tăng dần theo thời gian là ứng viên điển hình.
- Không dùng `WEEK_NUM`, `MONTH`, `date_decision` làm feature.

## 3. Thuộc tính nhạy cảm (giới tính)
- Thông tin có thể nằm ở nhiều cột, tên khác nhau, có nhiều giá trị thiếu.
- Với các cột danh mục ít giá trị (2–4), kiểm tra quan hệ với nhau (bảng chéo, Cramér's V): các cột gần như trùng thông tin là cùng một thuộc tính.
- Loại tất cả các cột mang thông tin giới tính, kể cả cột "ẩn".

## 4. Bằng chứng từ mô hình
- Sau khi huấn luyện, xem feature importance: feature đứng đầu bất thường (vượt xa phần còn lại) cần được kiểm tra lại theo mục 1–2.
- Ablation: bỏ một nhóm cột nghi ngờ, so theo skill `time-split-eval`. Sửa leakage vẫn phải làm **dù Gini giảm**.
