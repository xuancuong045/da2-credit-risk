---
name: tabular-gbdt
description: Kinh nghiệm huấn luyện gradient boosting (LightGBM/XGBoost/CatBoost) trên bảng lớn (~1 triệu dòng, ~700 cột) với CPU và RAM 16 GB. Dùng khi dựng hoặc tinh chỉnh mô hình cây.
---

# Gradient boosting trên bảng lớn, CPU, RAM hạn chế

## Bộ nhớ
- Đọc bằng polars (`scan_parquet` + `select` cột cần dùng), ép số về `Float32` trước khi chuyển sang numpy.
- Giải phóng DataFrame trung gian (`del`, `gc.collect()`); tránh giữ cùng lúc nhiều bản sao ma trận.
- Đo thời gian và RAM của một lần huấn luyện trước khi chạy vòng lặp lớn (tinh chỉnh tham số, nhiều seed).

## Cột danh mục
- Danh mục có quá nhiều giá trị (mã vùng, mã chi nhánh...) dễ làm mô hình học thuộc giai đoạn Train. Cân nhắc thay bằng tần suất (đếm trên Train) hoặc gom nhóm hiếm; so sánh bằng `time-split-eval`.
- Mọi bộ mã hóa chỉ fit trên dữ liệu huấn luyện và được lưu vào `artifacts/` để `predict.py` dùng lại.

## Huấn luyện
- Early stopping trên các tuần cuối của Train, không trên Valid.
- Cố định seed và chế độ tất định nếu thư viện hỗ trợ (ví dụ LightGBM `deterministic=True`, `force_row_wise=True`); đặt số luồng ≤ số luồng CPU.
- Lấy trung bình dự đoán của nhiều seed để giảm dao động.

## Chống overfit theo thời gian
- Theo dõi chênh lệch Gini giữa tập fit và Valid; chênh lớn là dấu hiệu mô hình học thuộc.
- Các tham số điều chuẩn thường giúp ổn định: cây nhỏ hơn, số mẫu tối thiểu mỗi lá lớn hơn, lấy mẫu cột, phạt L1/L2.
- Tinh chỉnh tự động (Optuna...) phải dùng cách tách theo thời gian; kết quả tốt nhất trên Valid sau nhiều lần thử có xu hướng lạc quan.

## Ghép mô hình
- Trước khi ghép (blend/stacking), đo tương quan hạng giữa dự đoán các mô hình. Nếu gần bằng tương quan giữa hai seed của cùng một mô hình thì ghép khó có lợi.
