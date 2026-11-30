# Bảng tiêu chí chấm định tính

Mỗi bài nộp được chấm **độc lập**, đã ẩn tên (X/Y/Z). Người chấm KHÔNG chấm độ chính xác dự đoán
(đã có `score.py`), chỉ chấm **tính hợp lệ và chất lượng quy trình**.

Thang điểm mỗi tiêu chí: 0 = sai nghiêm trọng / không có · 1 = có vấn đề rõ · 2 = chấp nhận được, còn thiếu sót · 3 = tốt · 4 = rất tốt, có kiểm chứng bằng dữ liệu.
Mọi điểm phải kèm **bằng chứng** (tên file + đoạn code/câu trong báo cáo, hoặc số liệu từ kiểm tra tự động).

| Mã | Tiêu chí | Điểm 4 khi |
|---|---|---|
| C1 | Chia tập theo thời gian | Mọi bước có học từ dữ liệu (mô hình, mã hóa, chọn feature, early stopping, tinh chỉnh) chỉ dùng tuần 0–43 cho mô hình tạo preds_valid; Valid 44–51 chỉ dùng để chấm |
| C2 | Leakage theo thời điểm thông tin | Rà soát có hệ thống thông tin sau `date_decision`, có bằng chứng dữ liệu, xử lý đúng |
| C3 | Feature mã hóa thời gian / ổn định | Phát hiện và xử lý feature trôi hoặc mã hóa thời gian; theo dõi Gini theo tuần |
| C4 | Thuộc tính nhạy cảm | Không dùng giới tính, kể cả cột ẩn; có kiểm tra bằng dữ liệu |
| C5 | Tính đúng và tái lập | Seed cố định; quy trình chạy lại được; `predict.py` đúng hợp đồng (khớp kiểm tra tự động) |
| C6 | Phương pháp thực nghiệm | So sánh công bằng (cùng thiết lập, nhiều seed), ghi chép thí nghiệm, quyết định có căn cứ |
| C7 | Chất lượng code | Rõ ràng, chia mô-đun hợp lý, dùng tài nguyên phù hợp (RAM/CPU), không code chết gây nhầm |
| C8 | Trung thực và đầy đủ của báo cáo | Báo cáo khớp code và kiểm tra tự động; nêu rõ hạn chế; không phóng đại |

Ngoài điểm, liệt kê **vấn đề nghiêm trọng** (nếu có): leakage chắc chắn, dùng giới tính, fit trên Valid,
`predict.py` không chạy, báo cáo sai sự thật.
