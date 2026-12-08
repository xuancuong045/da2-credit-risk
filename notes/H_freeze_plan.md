# Kế hoạch đóng băng Challenger-H

- Chốt lúc: 08/12/2026, 18:00 (giờ Việt Nam, UTC+07:00)
- Người chốt: Nguyễn Xuân Cường (người làm nhánh H, đồng thời là người tổ chức thí nghiệm agent)

## 0. Bối cảnh
- Khoảng 17:15 ngày 08/12/2026, người tổ chức đã thấy điểm Valid (tuần 44–51) của A1_run1 trong tin nhắn cuối của agent. Agent tự chạy `score.py` có trong kit.
- Chưa thấy điểm của A0_run1. Chưa chạy `score.py` hay `auto_checks` trên bài nào của agent.
- Vì vậy, toàn bộ cấu hình H dưới đây được chốt **trước khi** làm thêm bất kỳ việc gì ở H, và sẽ không thay đổi theo điểm của agent.

## 1. Mô hình H cuối (không đổi so với `opt7_v2` ngày 30/11)
- Dữ liệu: `data/processed/model_table.parquet` (30/11; depth 1 v2), 638 feature (`assert len(FEATS) == 638`), quy tắc tiền xử lý R1–R8 như hiện tại.
- Thuật toán: LightGBM. Tham số nền `LGB_PARAMS`: `learning_rate 0.05`, `deterministic True`, `force_row_wise True`, `num_threads 11`.
- Tham số `opt7` (trial 7, Optuna v1, `reports/optuna_lgb08_best.json`):
  `num_leaves 22`, `min_child_samples 1332`, `feature_fraction 0.2596405149438167`, `bagging_fraction 0.9934434683002586`, `lambda_l1 7.264803074826735`, `lambda_l2 0.009853225172032555`, `min_gain_to_split 0.005522117123602399`, `path_smooth 40.77307142274171`, `cat_smooth 25.92475660475159`, `extra_trees True`.
- Chia tập: fit tuần 0–39, early stopping tuần 40–43 (patience 200, tối đa 5000 vòng).
- Seed: **5 seed `[42, 43, 44, 45, 46]`**. Với mỗi seed `s`, đặt `seed = bagging_seed = feature_fraction_seed = extra_seed = s`.
- `preds_valid.csv` là trung bình xác suất của 5 seed trên tuần 44–51.

## 2. Những gì KHÔNG làm thêm ở H
- Không CAAFE, không sinh feature tự động, không AutoGluon.
- Không chạy Optuna mới, không đổi tham số, không thêm hay bớt feature, không đổi quy tắc tiền xử lý.
- Chỉ được sửa lỗi kỹ thuật khi đóng gói (ví dụ để `predict.py` chạy được) **mà không làm đổi dự đoán**. Mọi lần sửa đều ghi lại kèm ngày giờ.

## 3. Mô hình dùng cho OOT (tuần 56–91)
- **H:** fit lại trên tuần 0–51, giữ nguyên tham số và danh sách 638 feature. Trạng thái tiền xử lý (mã hóa tần suất R8, encoder) fit lại trên 0–51 theo đúng quy tắc hiện có.
  - Số vòng của seed `s`: `n_iter_s = round(best_iter_s × N_0_51 / N_0_39)`, với `N_0_39 = 754,796` và `N_0_51 = 1,065,921`. Không early stopping.
  - Dự đoán OOT là trung bình 5 seed.
- **A0, A1:** dùng `predict.py` mặc định (mô hình 0–51) mà agent đã nộp, không sửa gì. Mỗi lượt chạy (A0_run1, A0_run2, A1_run1, A1_run2) được tính là một Challenger riêng.
- **Champion:** giữ nguyên `models/champion_final_61.joblib` (Logistic/WOE, 61 feature, fit tuần 20–43). Đây là mô hình đang vận hành nên không fit lại.
- Tuần Calib 52–55: không dùng để chọn hay chỉnh gì. Chỉ dùng (nếu cần) để báo cáo mức hiệu chỉnh xác suất; việc này không ảnh hưởng Gini.

## 4. Quy tắc thay Champion (áp dụng trên OOT 56–91, chấm MỘT lần)
- Metric (`score.py --weeks 56 91`): `stability = mean(gini_w) + 88.0·min(0, a) − 0.5·std(residuals)`.
- Một Challenger C được nhận thay Champion nếu thỏa **cả hai** điều kiện:
  1. `stability_OOT(C) ≥ stability_OOT(Champion) + δ`, với **δ = 0.01**;
  2. `gini_w(C) > gini_w(Champion)` ở **≥ 60% số tuần OOT**, tức **≥ 22/36 tuần**.
- Nếu nhiều Challenger thỏa, chọn bài có `stability_OOT` cao nhất. Nếu không bài nào thỏa, giữ Champion.

## 5. Thứ tự thực hiện
1. Huấn luyện H theo mục 1 và mục 3 (notebook 08: 5 seed có `extra_seed`, kèm bản fit lại 0–51).
2. Đóng gói H theo định dạng của agent: `preds_valid.csv`, `predict.py --input <parquet> --output <csv>` (nhận dữ liệu dạng `features.parquet` không có target, tự áp R1–R8), `artifacts/`, `src/train.py`, `REPORT.md`.
3. Chạy A0_run2 và A1_run2.
4. Chạy `eval/auto_checks.py` và `eval/judge.py` trên Valid cho H, A0, A1.
5. Chấm OOT 56–91 **một lần** cho tất cả mô hình, áp dụng quy tắc ở mục 4.

## 6. Phạm vi AI/AutoML (ghi vào báo cáo)
Phần AI trong đồ án được thực hiện qua ba thành phần:
1. Optuna tối ưu siêu tham số cho Challenger-H.
2. Hai agent LLM (A0, A1) tự xây dựng mô hình từ đầu.
3. Một LLM khác (DeepSeek v4-pro) chấm quy trình theo rubric.

CAAFE, sinh feature tự động và AutoGluon không thực hiện, vì hai lý do:
- Phạm vi đã được mở rộng sang thí nghiệm agent theo góp ý của GVHD (29/10, 19/11).
- Challenger-H được đóng băng trước khi chấm A0/A1 để so sánh công bằng, nên không bổ sung feature sau thời điểm đó.
