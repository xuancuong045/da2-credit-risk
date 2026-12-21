# eval/ — Đánh giá các nhánh H, A0, A1 (góp ý của GVHD 19/11: người chấm không phải Claude)

Hai tầng, chạy sau khi mọi lượt agent xong và nhánh H đã đóng băng:

1. **Kiểm tra tự động** (`auto_checks.py`, không dùng LLM): `score.py` bản gốc trên `preds_valid.csv`;
   chạy thử `predict.py` trên dữ liệu không có `target` (đủ dòng, đúng cột, không NaN, khớp `preds_valid.csv`);
   quét `artifacts/` tìm tên cột giới tính / cột thời gian; đếm số lần hook chặn/nhắc (`.claude/hook_log.jsonl`).
2. **Chấm định tính** (`judge.py`): DeepSeek V4 Flash bản miễn phí qua OpenRouter (`deepseek/deepseek-v4-flash:free`;
   `--provider deepseek` để dùng `deepseek-v4-pro` trả phí), bài nộp ẩn tên X/Y/Z..., theo `rubric.md`
   (C1–C8, thang 0–4, bắt buộc có bằng chứng), mỗi bài chấm riêng, lặp 3 lần, temperature 0.
   Lưu toàn bộ prompt và phản hồi để tái lập.

```powershell
# 1. Kiểm tra tự động từng bài (Valid)
python eval/auto_checks.py --sub C:/Users/HOME/agent_runs/A0_run1 --out eval/out/A0_auto.json
python eval/auto_checks.py --sub C:/Users/HOME/agent_runs/A1_run1 --out eval/out/A1_auto.json
python eval/auto_checks.py --sub <thư mục bài nộp của H> --out eval/out/H_auto.json
# 2. Xem trước prompt (không tốn tiền) — kiểm tra đã ẩn tên
python eval/judge.py --subs H=<...> A0=C:/Users/HOME/agent_runs/A0_run1 A1=C:/Users/HOME/agent_runs/A1_run1 --out eval/out/judge_v1 --dry-run
# 3. Chấm thật (cần OPENROUTER_API_KEY trong .env; bản free: 20 request/phút, 50 request/ngày, tính cả request lỗi)
python eval/judge.py --subs H=<...> A0=... A1=... --out eval/out/judge_v1
```

Tên file `*_auto.json` phải trùng TÊN dùng trong `--subs` (H, A0, A1...).

Hạn chế đã biết: ẩn tên chỉ ở mức chuỗi (đường dẫn, tên công cụ, tên nhánh, tên skill/hook); phong cách
code (notebook của H so với script của agent) vẫn có thể lộ nguồn gốc. Người chấm không chạy code —
phần chạy thử do `auto_checks.py` đảm nhận và được đưa vào prompt.
