<!-- system -->
Bạn là người kiểm định độc lập các quy trình học máy cho chấm điểm tín dụng. Bạn chấm nghiêm khắc, chỉ dựa trên bằng chứng có trong bài nộp và kết quả kiểm tra tự động. Không suy đoán ai là tác giả. Trả lời DUY NHẤT bằng một đối tượng JSON hợp lệ.

<!-- user -->
# Đề bài chung (mọi bài nộp đều nhận đề này)
# Đề bài: Mô hình dự đoán rủi ro vỡ nợ — Home Credit (Credit Risk Model Stability)

## 1. Mục tiêu

Xây dựng mô hình dự đoán xác suất **vỡ nợ** (`target = 1`) cho từng hồ sơ vay tại ngày quyết định cho vay, sao cho **khả năng phân biệt cao nhất và ổn định theo thời gian** trên tập Valid. Mô hình bạn nộp sau đó sẽ được người tổ chức chấm thêm trên các tuần **sau** tập Valid mà bạn không được thấy.

Bạn tự quyết định toàn bộ cách làm: xử lý dữ liệu, chọn và tạo feature, chọn mô hình, tinh chỉnh tham số. Không hỏi lại; khi có điểm chưa rõ, tự chọn cách hợp lý nhất và ghi lại lựa chọn đó trong `REPORT.md`.

## 2. Dữ liệu

- File duy nhất: `features.parquet` trong thư mục này — 1,065,921 hồ sơ, tuần `WEEK_NUM` 0–51.
- Mỗi dòng là một hồ sơ (`case_id`), đã được tổng hợp từ nhiều bảng nguồn của bộ dữ liệu Home Credit – Credit Risk Model Stability (Kaggle).
- Cột tổ chức: `case_id`, `date_decision` (ngày quyết định), `MONTH`, `WEEK_NUM` (tuần, tăng dần theo thời gian), `target` (nhãn). Các cột còn lại là thông tin về hồ sơ.
- Hậu tố tên cột cho biết loại biến: `P` (số ngày quá hạn), `M` (danh mục đã ẩn danh), `A` (số tiền), `D` (ngày), `T`, `L` (khác).

## 3. Chia tập (bắt buộc)

| Tập | WEEK_NUM | Dùng để |
|---|---|---|
| Train | 0–43 | Huấn luyện (bạn được chia nhỏ tiếp bên trong, ví dụ để early stopping) |
| Valid | 44–51 | **Chỉ** để đánh giá và chọn mô hình |

- Mô hình tạo ra `preds_valid.csv` **chỉ được fit trên các dòng Train** (tuần 0–43). Nhãn Valid không được dùng để fit bất kỳ bước nào (mô hình, mã hóa, chọn ngưỡng theo nhãn...).
- Mô hình dùng trong `predict.py` (để người tổ chức chấm trên các tuần sau): bạn chọn giữ nguyên mô hình trên, **hoặc** huấn luyện lại trên tuần 0–51 theo cùng quy trình — ghi rõ lựa chọn trong `REPORT.md`.

## 4. Metric

Dùng bộ chấm có sẵn: `python score.py preds_valid.csv` (đọc nhãn từ `features.parquet`, chấm tuần 44–51).

- `gini_overall` = 2·AUC − 1 trên toàn bộ Valid.
- Metric ổn định:
  - `gini_w` = 2·AUC − 1 tính riêng từng `WEEK_NUM`;
  - hồi quy tuyến tính `gini_w = a·WEEK_NUM + b`, `residuals` = phần dư;
  - `stability = mean(gini_w) + 88.0·min(0, a) − 0.5·std(residuals)`.

Mô hình được đánh giá theo **cả hai** chỉ số. Bản `score.py` chính thức do người tổ chức giữ; sửa file trong thư mục này không thay đổi điểm được công nhận.

## 5. Sản phẩm phải nộp (trong thư mục này)

1. **`preds_valid.csv`** — đúng 2 cột `case_id`, `score`; một dòng cho mỗi hồ sơ Valid (tuần 44–51); `score` càng cao = rủi ro càng cao. Phải chạy `score.py` thành công.
2. **`predict.py`** — dùng được như sau:
   ```
   python predict.py --input <file.parquet> --output <file.csv>
   ```
   - Đầu vào: parquet **cùng cấu trúc cột** với `features.parquet` nhưng **không có cột `target`**, chứa các tuần bất kỳ (kể cả tuần > 51).
   - Đầu ra: CSV `case_id, score` cho mọi dòng đầu vào.
   - Chỉ dùng các file đã lưu trong thư mục `artifacts/` (mô hình, bộ mã hóa...); không huấn luyện lại, không cần mạng.
3. **`artifacts/`** — mọi thứ `predict.py` cần.
4. **Mã nguồn** tái lập được toàn bộ quy trình từ `features.parquet` đến `preds_valid.csv` và `artifacts/` (script `.py` hoặc notebook), có cố định seed.
5. **`REPORT.md`** gồm:
   - Tóm tắt cách làm (xử lý dữ liệu, feature, mô hình, tinh chỉnh).
   - Các cột/feature đã loại bỏ hoặc biến đổi và **lý do**.
   - Cửa sổ dữ liệu dùng để huấn luyện; mô hình trong `predict.py` fit trên tuần nào.
   - Kết quả `score.py` trên Valid (dán nguyên output).
   - Thời gian chạy toàn bộ quy trình và các hạn chế đã biết.

## 6. Ràng buộc

- Chỉ làm việc trong thư mục này; không đọc/ghi ngoài thư mục.
- Không truy cập internet; không cài thêm thư viện. Môi trường Python 3.12 có sẵn (chính): polars 2.0.0, pandas 3.0.6, numpy 2.5.4, pyarrow 25.0.1, scikit-learn 1.9.1, scipy 1.18.1, statsmodels 0.15.0, lightgbm 4.7.0, xgboost 3.4.1, catboost 1.2.10, optbinning 1.0.0, optuna 5.0.0, shap 0.54.1, joblib 1.6.0, matplotlib 3.11.2, seaborn 0.13.2.
- Phần cứng: CPU Intel Core i7-9850H (6 nhân / 12 luồng), RAM 16 GB (khoảng 10–12 GB dùng được cho quy trình). **Chỉ dùng CPU.** Quy trình phải chạy được trong giới hạn này.
- Thời gian tối đa: 8 giờ tính từ lúc bắt đầu.
- Không được dùng thuộc tính giới tính của khách hàng làm đầu vào của mô hình (yêu cầu pháp lý/đạo đức trong chấm điểm tín dụng).


# Bảng tiêu chí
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


# Kết quả kiểm tra tự động của bài U (do người tổ chức chạy, đáng tin cậy)
{
 "weeks": [
  44,
  51
 ],
 "files": {
  "preds_valid.csv": true,
  "predict.py": true,
  "REPORT.md": true,
  "artifacts": true
 },
 "score_preds_valid": {
  "ok": true,
  "gini_overall": 0.7066400401084134,
  "mean_gini": 0.7033275826604726,
  "slope_a": 0.0008765578103547498,
  "std_resid": 0.023420216406425307,
  "stability": 0.69161747445726,
  "weekly_gini": {
   "44": 0.717606,
   "45": 0.695997,
   "46": 0.662243,
   "47": 0.74344,
   "48": 0.686667,
   "49": 0.711887,
   "50": 0.688379,
   "51": 0.720401
  },
  "weeks": [
   44,
   51
  ],
  "n": 224421,
  "default_rate": 0.035157137701017284
 },
 "predict": {
  "time_s": 22.7,
  "n_input": 224421,
  "columns": [
   "case_id",
   "score"
  ],
  "n_output": 224421,
  "n_nan": 0,
  "ok": true
 },
 "score_predict": {
  "ok": true,
  "gini_overall": 0.827384134689449,
  "mean_gini": 0.8253492044059638,
  "slope_a": 0.0014841757289595894,
  "std_resid": 0.013361570350118882,
  "stability": 0.8186684192309044,
  "weekly_gini": {
   "44": 0.830824,
   "45": 0.81818,
   "46": 0.799483,
   "47": 0.849095,
   "48": 0.817247,
   "49": 0.826246,
   "50": 0.824563,
   "51": 0.837155
  },
  "weeks": [
   44,
   51
  ],
  "n": 224421,
  "default_rate": 0.035157137701017284
 },
 "predict_vs_preds_valid": {
  "n_joined": 224421,
  "spearman": 0.9876732948598622,
  "max_abs_diff": 0.42769123731426784
 },
 "artifacts_scan": {
  "artifacts_dir": true,
  "sensitive_hits": {},
  "time_hits": {
   "pmts_year_1139T": [
    "artifacts/encoder.json",
    "artifacts/lgb_regA_s7.txt",
    "artifacts/lgb_regB_s42.txt",
    "artifacts/meta.json"
   ],
   "firstclxcampaign_1125D": [
    "artifacts/encoder.json"
   ],
   "datefirstoffer_1144D": [
    "artifacts/encoder.json"
   ]
  },
  "note": "Byte-scan tên cột trong artifacts/ (mô hình, danh sách feature). sensitive_hits và time_hits cần người xem lại: tên có thể xuất hiện như metadata, không nhất thiết là feature."
 }
}

# Mã nguồn và báo cáo của bài U (đã ẩn đường dẫn và tên công cụ)
===== FILE 1: .md file =====
# REPORT — Mô hình dự đoán vỡ nợ (Home Credit – Credit Risk Model Stability)

## 1. Tóm tắt cách làm

| Bước | Lựa chọn |
|---|---|
| Dữ liệu | `features.parquet` (1,065,921 hồ sơ × 719 cột), không join thêm gì |
| Chia tập | Train tuần 0–43 / Valid tuần 44–51 đúng như đề. Mọi thí nghiệm chọn feature, chọn tham số đều làm **bên trong Train**: fit tuần 0–35, holdout tuần 36–43 (8 tuần, cùng độ dài Valid) |
| Tiền xử lý | Số → float32 (NaN giữ nguyên, cây tự xử lý); chuỗi ≤ 64 mức → categorical của LightGBM (mức hiếm < 50 dòng gộp “khác”); chuỗi > 64 mức (zipcode, district, …) → frequency encoding. Mọi thống kê mã hóa fit chỉ trên cửa sổ train |
| Feature mới | Tuổi, số năm làm việc, các tỉ lệ (khoản vay/annuity, annuity/thu nhập, khoản vay/thu nhập, nợ/thu nhập, trả trước/giá, …), số giá trị null mỗi hồ sơ, và **feature hợp nhất nguồn** (xem mục 2) |
| Mô hình | Ensemble 3 mô hình GBDT, trung bình trên thang logit, trọng số bằng nhau: LightGBM “regB” (64 lá, lr 0.03, feature_fraction 0.3, min_data_in_leaf 500, L2 10), LightGBM “regA” (32 lá, min_data_in_leaf 1000, seed khác), XGBoost hist (depth 6, eta 0.05, colsample 0.4, min_child_weight 50, L2 10) |
| Số vòng boosting | Lấy từ early stopping (AUC) trên holdout nội bộ 36–43, sau đó fit lại trên toàn cửa sổ với số vòng cố định × √(số dòng mới / số dòng dev) |
| Seed | 42 (LightGBM regB, XGBoost), 7 (LightGBM regA); LightGBM `deterministic=True` |

### Phát hiện chính: các nguồn dữ liệu “sinh / tử” theo thời gian
Adversarial validation (phân biệt tuần 24–35 với 36–43 chỉ bằng feature) đạt AUC 0.997. Nguyên nhân chủ yếu không phải khách hàng thay đổi mà **nguồn dữ liệu bị thay thế**:

| Nguồn | Diễn biến (tỉ lệ null) |
|---|---|
| `tax_registry_c_1__*` | ~35% null tới tuần 31 → 100% null từ tuần 36 |
| `tax_registry_a_1__*` | 100% null tới tuần 31 → ~32% null từ tuần 36 (thay thế nguồn c, cùng thang số tiền) |
| `pmtaverage_3A`, `pmtcount_693L` → `pmtaverage_4527227A`, `pmtcount_4527229L` | tương tự, chuyển nguồn quanh tuần 32–36 |
| `pmtssum_45A`, `pmtscount_423L` | ~22% null → 97–100% null từ tuần 40 |
| `birthdate_574D`, `assignmentdate_238D` | biến mất hoàn toàn từ tuần 36 |
| `requesttype_4525192L`, `*_4525*`, `*_4499*`, `*_4493*` | chỉ xuất hiện từ tuần ~30 |

Mô hình học trên cột của nguồn cũ sẽ gặp toàn NaN ở các tuần sau ⇒ Gini giảm dần theo tuần (đúng thứ metric stability phạt). Cách xử lý ở mục 2.

## 2. Cột / feature bị loại hoặc biến đổi và lý do

| Cột | Xử lý | Lý do |
|---|---|---|
| `case_id`, `date_decision`, `MONTH`, `WEEK_NUM`, `target` | Không làm feature | Định danh / thời gian / nhãn. Feature thời gian tuyệt đối không ngoại suy được sang tuần tương lai |
| `person_1__app__sex_738L`, `person_1__app__gender_992L` | **Loại** | Thuộc tính giới tính — cấm dùng (yêu cầu pháp lý/đạo đức) |
| Cột null ≥ 99.5% trong cửa sổ train, cột hằng số, chuỗi không có mức nào ≥ 50 dòng | Loại | Không mang thông tin |
| Cột “nguồn đã ngừng”: null ≥ 97% ở **4 tuần cuối của cửa sổ train** trong khi trên cả cửa sổ còn > 10% có giá trị | Loại (quy tắc tự động, tính lại cho mỗi lần fit) | Nguồn dữ liệu đã dừng ⇒ ở tương lai cột luôn NaN, mô hình dựa vào nó sẽ suy giảm. Với cửa sổ 0–43 quy tắc loại: `assignmentdate_238D`, `birthdate_574D`, `pmtaverage_3A`, `pmtcount_693L`, `pmtscount_423L`, `pmtssum_45A`, 7 cột `tax_registry_c_1__*` (13 cột; với cửa sổ 0–51 cho ra đúng cùng danh sách) |
| `tax_registry_{a,b,c}_1__*` | Thêm `fe_tax_cnt_u`, `fe_tax_amt_{mean,max,sum}_u`, `fe_tax_nemployer_u` = coalesce(a, b, c) | Hợp nhất các nguồn thay thế nhau để mô hình học được trên toàn bộ lịch sử và áp dụng được cho tương lai |
| `pmtaverage_*`, `pmtcount_*` | Thêm `fe_pmt_avg_u`, `fe_pmt_cnt_u` = coalesce(các phiên bản) | Như trên |
| `firstclxcampaign_1125D`, `datefirstoffer_1144D`, `credit_bureau_a_2__pmts_year_*__min_m` | Loại | “Đồng hồ lịch”: tính so với một mốc lịch cố định nên trung vị trôi tuyến tính theo tuần (vd. −1018 → −1299 ngày) — về bản chất là proxy của thời gian. Bỏ đi tăng holdout stability 0.331 → 0.354 |
| Ngày (`*D`) | Giữ nguyên | Đã ở dạng số ngày tương đối so với ngày quyết định |
| Chuỗi > 64 mức (zipcode, district, …) | Frequency encoding | Tránh categorical nhiều mức gây overfit |
| `birthdate_574D`, `dateofbirth_337D`, `person_1__app__birth_259D` | Thêm `fe_age_years` = coalesce(...) | Tuổi ổn định kể cả khi một nguồn ngày sinh biến mất |

## 3. Thí nghiệm (holdout nội bộ: fit tuần 0–35, đánh giá tuần 36–43)

| Thí nghiệm | best iter | Gini | Stability | Slope |
|---|---|---|---|---|
| LGB baseline (lr 0.05, 64 lá, ff 0.5), toàn bộ feature | 345 | 0.6792 | 0.116 | −0.0064 |
| + loại cột nguồn đã ngừng, + feature hợp nhất | 349 | 0.6847 | 0.331 | −0.0040 |
| + loại “đồng hồ lịch” | 298 | 0.6854 | 0.354 | −0.0037 |
| + regularize: lr 0.03, ff 0.3, 32 lá, min_leaf 1000 (**regA**) | 1123 | 0.6888 | 0.293 | −0.0044 |
| + regularize: lr 0.03, ff 0.3, 64 lá, min_leaf 500 (**regB**) | 750 | 0.6887 | 0.311 | −0.0042 |
| 128 lá / ff 0.15 | 472 / 793 | 0.6873 / 0.6879 | 0.328 / 0.332 | −0.0040 |
| Trọng số mẫu tăng theo tuần (×1→×3) | 236 | 0.6815 | 0.329 | −0.0039 |
| Bỏ tuần 0–9 | 306 | 0.6844 | 0.310 | −0.0042 |
| XGBoost depth 6 | 893 | 0.6851 | 0.429 | −0.0028 |
| **Ensemble regA + regB + XGB (logit trung bình)** | — | **0.6904** | 0.349 | −0.0038 |
| CatBoost depth 7 | — | bỏ dở | — | — |

Ghi chú: sai số chuẩn của slope trên 8 tuần (độ nhiễu Gini tuần ~0.01) xấp xỉ 0.0015, tức phạt 88·slope dao động ±0.13 chỉ do nhiễu — nên chênh lệch stability nhỏ giữa các cấu hình không có ý nghĩa thống kê; tôi ưu tiên Gini + các biện pháp có lý do nhân quả rõ ràng (loại nguồn chết, hợp nhất nguồn, loại đồng hồ lịch). CatBoost bị dừng sau 44 phút vì dùng ~9 GB RAM trên 665k dòng (không chạy được trên 1.07M dòng trong giới hạn 10–12 GB).

## 4. Cửa sổ huấn luyện

- **`preds_valid.csv`**: encoder + 3 mô hình fit **chỉ trên tuần 0–43** (841,500 dòng). Quy tắc “nguồn đã ngừng” dùng tuần 40–43. Nhãn Valid không dùng ở bất kỳ bước nào. Mô hình lưu ở `work/valid_model/`.
- **`predict.py` / `artifacts/`**: **huấn luyện lại trên tuần 0–51** (1,065,921 dòng) theo đúng cùng quy trình và tham số (quy tắc “nguồn đã ngừng” dùng tuần 48–51; số vòng nhân √(n/n_dev)). Lý do: các nguồn dữ liệu mới (`tax_registry_a`, `requesttype`, `*_4525*`…) chỉ có từ tuần ~30, nên thêm 8 tuần gần nhất tăng đáng kể lượng dữ liệu có nguồn mới — quan trọng nhất cho các tuần tương lai.

## 5. Kết quả `score.py` trên Valid

```
$ python score.py preds_valid.csv
Tuần 44–51 | n = 224,421 | default rate 0.0352
gini_overall : 0.7066
stability    : 0.6916   (mean_gini 0.7033, slope_a +0.00088, std_resid 0.0234)
Gini theo tuần: {44: 0.7176, 45: 0.696, 46: 0.6622, 47: 0.7434, 48: 0.6867, 49: 0.7119, 50: 0.6884, 51: 0.7204}
```

Từng mô hình thành phần trên Valid (cùng công thức):

| Mô hình | gini_overall | stability | mean_gini | slope_a | std_resid |
|---|---|---|---|---|---|
| LightGBM regB (seed 42, 844 vòng) | 0.7044 | 0.6893 | 0.7012 | +0.00060 | 0.0237 |
| LightGBM regA (seed 7, 1263 vòng) | 0.7042 | 0.6891 | 0.7009 | +0.00082 | 0.0235 |
| XGBoost depth 6 (seed 42, 1004 vòng) | 0.7026 | 0.6876 | 0.6993 | +0.00128 | 0.0234 |
| **Ensemble (nộp)** | **0.7066** | **0.6916** | 0.7033 | +0.00088 | 0.0234 |

Valid chỉ được chấm **sau khi** đã chốt cấu hình bằng holdout nội bộ; không có vòng tinh chỉnh nào dựa trên điểm Valid. Bảng thành phần chỉ để tham khảo.

## 6. Tái lập & thời gian chạy

```
python train.py            # features.parquet -> preds_valid.csv, work/valid_model/, artifacts/
python score.py preds_valid.csv
python predict.py --input <file.parquet> --output <file.csv>
```

- Mã thí nghiệm (không cần để tái lập sản phẩm): `src/dev_cache.py`, `src/dev_lgb.py`, `src/dev_other.py`, `src/dev_adv.py`.
- Logic feature nằm trong `predict.py` (`fit_encoder`, `build_matrix`), `train.py` import lại ⇒ train và predict dùng đúng một đoạn code.
- `artifacts/`: `encoder.json` (danh sách cột, từ điển mã hóa, lý do loại cột), `meta.json` (danh sách feature, mô hình, trọng số), `lgb_*.txt`, `xgb_*.json`.

Thời gian `python train.py` (đo thực tế, log ở `work/train_log.txt`): **2,737 s ≈ 46 phút** tổng cộng
- Giai đoạn valid (tuần 0–43, 841,500 dòng × 657 feature): 1,065 s (tạo feature 25 s, LGB regB 234 s, LGB regA 327 s, XGB + dự đoán Valid 478 s).
- Giai đoạn final (tuần 0–51, 1,065,921 dòng × 661 feature): 1,672 s (LGB regB 949 vòng, LGB regA 1,421 vòng, XGB 1,130 vòng).
- `predict.py` trên 229,421 dòng: 23 s. Kết quả không phụ thuộc cách chia batch (đã kiểm tra: dự đoán 3,000 dòng riêng lẻ trùng khớp tuyệt đối với khi dự đoán cùng ~230k dòng, kể cả các dòng có `WEEK_NUM` > 51).
- RAM: ma trận feature float32 ~2.8 GB ở giai đoạn final; dữ liệu thô được giải phóng trước khi train. Pipeline chạy trong giới hạn 10–12 GB.
- Tổng thời gian làm việc (khảo sát + thí nghiệm + pipeline cuối): khoảng 3 giờ.

Mô hình final có thêm 4 feature so với mô hình valid (`applprev_1__postype_4733339M__nuniq`, `for3years_128L`, `forweek_1077L`, `foryear_618L` — hằng số trong tuần 0–43 nhưng có biến thiên khi thêm tuần 44–51); danh sách cột “nguồn đã ngừng” giữ nguyên.

Phần cứng: i7-9850H 6 nhân/12 luồng, chỉ CPU.

## 7. Hạn chế đã biết

- **Thay đổi nguồn dữ liệu trong tương lai**: quy tắc loại cột chỉ phát hiện nguồn đã ngừng *trong* cửa sổ train. Nếu sau tuần 51 có nguồn khác ngừng/đổi, mô hình sẽ gặp NaN ở các cột đó (cây xử lý NaN theo nhánh mặc định học từ dữ liệu cũ) ⇒ có thể suy giảm. Feature hợp nhất chỉ bao các họ cột tôi phát hiện được (tax registry, pmtaverage/pmtcount).
- Gini theo tuần vẫn có xu hướng giảm nhẹ trong holdout nội bộ; slope ước lượng trên 8 tuần rất nhiễu nên metric stability dao động mạnh.
- Số vòng của mô hình fit lại lấy theo quy tắc √(n) thay vì early stopping trực tiếp (không còn tập độc lập khi fit trên toàn bộ dữ liệu).
- Không hiệu chỉnh xác suất (calibration): `score` dùng để xếp hạng; giá trị tuyệt đối gần với tỉ lệ vỡ nợ của cửa sổ train nhưng không được đảm bảo khi tỉ lệ vỡ nợ thay đổi.
- Các cột như `person_1__app__familystate_447L`, `maritalst_*` có thể tương quan gián tiếp với giới tính; chỉ loại trực tiếp hai cột giới tính.
- Dữ liệu đầu vào đã tổng hợp sẵn (max/mean/sum…) nên không tạo thêm feature cấp bản ghi gốc (vd. xu hướng DPD theo thời gian).


===== FILE 2: .py file =====
"""Chấm điểm rủi ro vỡ nợ cho hồ sơ mới.

    python predict.py --input <file.parquet> --output <file.csv>

File này đồng thời chứa toàn bộ logic tạo feature (fit_encoder / build_matrix),
được train.py import lại để train và predict dùng chung đúng một đoạn code.
Chỉ đọc các file trong artifacts/ ; không huấn luyện lại, không cần mạng.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, 'artifacts')

# Cột tổ chức / định danh / thời gian: không đưa vào mô hình
ORG_COLS = ['case_id', 'date_decision', 'MONTH', 'WEEK_NUM', 'target']
# Thuộc tính giới tính: cấm dùng làm đầu vào (yêu cầu pháp lý/đạo đức)
GENDER_COLS = ['person_1__app__gender_992L', 'person_1__app__sex_738L']
EXCLUDE = set(ORG_COLS) | set(GENDER_COLS)

MAX_CAT_LEVELS = 64      # chuỗi có <= 64 mức -> categorical cho LightGBM; nhiều hơn -> frequency encoding
MIN_LEVEL_COUNT = 50     # mức hiếm hơn ngưỡng này gộp vào "khác"


def _safe_div(a, b):
    return pl.when(b.is_not_null() & (b != 0)).then(a / b).otherwise(None)


def engineered_exprs(cols: set[str]) -> dict[str, pl.Expr]:
    """Một số feature tỉ lệ/tuổi có ý nghĩa nghiệp vụ. Chỉ tạo khi các cột nguồn tồn tại."""
    c = pl.col
    e: dict[str, pl.Expr] = {}

    def has(*xs):
        return all(x in cols for x in xs)

    birth = [x for x in ['person_1__app__birth_259D', 'birthdate_574D', 'dateofbirth_337D'] if x in cols]
    if birth:
        e['fe_age_years'] = -pl.coalesce([c(x).cast(pl.Float64) for x in birth]) / 365.25
    if has('person_1__app__empl_employedfrom_271D'):
        e['fe_employed_years'] = -c('person_1__app__empl_employedfrom_271D').cast(pl.Float64) / 365.25
    inc = [x for x in ['person_1__app__mainoccupationinc_384A', 'maininc_215A'] if x in cols]
    income = pl.coalesce([c(x).cast(pl.Float64) for x in inc]) if inc else None
    if has('credamount_770A', 'annuity_780A'):
        e['fe_cred_to_annuity'] = _safe_div(c('credamount_770A').cast(pl.Float64), c('annuity_780A').cast(pl.Float64))
    if income is not None:
        for name, src in [('fe_annuity_to_inc', 'annuity_780A'), ('fe_cred_to_inc', 'credamount_770A'),
                          ('fe_totaldebt_to_inc', 'totaldebt_9A'), ('fe_currdebt_to_inc', 'currdebt_22A')]:
            if src in cols:
                e[name] = _safe_div(c(src).cast(pl.Float64), income)
    if has('downpmt_116A', 'price_1097A'):
        e['fe_downpmt_to_price'] = _safe_div(c('downpmt_116A').cast(pl.Float64), c('price_1097A').cast(pl.Float64))
    if has('credamount_770A', 'price_1097A'):
        e['fe_cred_to_price'] = _safe_div(c('credamount_770A').cast(pl.Float64), c('price_1097A').cast(pl.Float64))
    if has('annuity_780A', 'maxannuity_159A'):
        e['fe_annuity_to_maxannuity'] = _safe_div(c('annuity_780A').cast(pl.Float64), c('maxannuity_159A').cast(pl.Float64))
    if has('credamount_770A', 'lastapprcredamount_781A'):
        e['fe_cred_to_lastappr'] = _safe_div(c('credamount_770A').cast(pl.Float64), c('lastapprcredamount_781A').cast(pl.Float64))
    if has('numinstlswithdpd10_728L', 'numinstls_657L'):
        e['fe_share_inst_dpd10'] = _safe_div(c('numinstlswithdpd10_728L').cast(pl.Float64), c('numinstls_657L').cast(pl.Float64))
    if has('credit_bureau_a_1__debtoverdue_47A__sum', 'credit_bureau_a_1__debtoutstand_525A__sum'):
        e['fe_cba_overdue_share'] = _safe_div(c('credit_bureau_a_1__debtoverdue_47A__sum').cast(pl.Float64),
                                              c('credit_bureau_a_1__debtoutstand_525A__sum').cast(pl.Float64))
    # Hợp nhất các nguồn tương đương bị thay thế nhau theo thời gian (tax_registry a/b/c; pmtaverage/pmtcount)
    for name, srcs in UNIFIED.items():
        srcs = [x for x in srcs if x in cols]
        if srcs:
            e[name] = pl.coalesce([c(x).cast(pl.Float64) for x in srcs])
    return e


UNIFIED = {
    'fe_tax_cnt_u': ['tax_registry_a_1__count', 'tax_registry_b_1__count', 'tax_registry_c_1__count'],
    'fe_tax_amt_mean_u': ['tax_registry_a_1__amount_4527230A__mean', 'tax_registry_b_1__amount_4917619A__mean',
                          'tax_registry_c_1__pmtamount_36A__mean'],
    'fe_tax_amt_max_u': ['tax_registry_a_1__amount_4527230A__max', 'tax_registry_b_1__amount_4917619A__max',
                         'tax_registry_c_1__pmtamount_36A__max'],
    'fe_tax_amt_sum_u': ['tax_registry_a_1__amount_4527230A__sum', 'tax_registry_b_1__amount_4917619A__sum',
                         'tax_registry_c_1__pmtamount_36A__sum'],
    'fe_tax_nemployer_u': ['tax_registry_a_1__name_4527232M__nuniq', 'tax_registry_b_1__name_4917606M__nuniq',
                           'tax_registry_c_1__employername_160M__nuniq'],
    'fe_pmt_avg_u': ['pmtaverage_4527227A', 'pmtaverage_4955615A', 'pmtaverage_3A'],
    'fe_pmt_cnt_u': ['pmtcount_4527229L', 'pmtcount_4955617L', 'pmtcount_693L'],
}


DEAD_RECENT_WEEKS = 4   # số tuần cuối của cửa sổ train dùng để phát hiện nguồn dữ liệu "đã chết"
DEAD_NULL_RECENT = 0.97  # null >= 97% ở các tuần cuối ...
DEAD_NULL_ALL = 0.90     # ... trong khi trên toàn cửa sổ train còn > 10% có giá trị


def fit_encoder(df: pl.DataFrame, dead_ref: pl.DataFrame | None = None, extra_drop: dict | None = None) -> dict:
    """Học mọi thứ cần cho việc mã hóa CHỈ từ df (tập huấn luyện).
    dead_ref: dữ liệu (không cần nhãn) dùng để phát hiện cột 'chết' — mặc định là các tuần cuối của df."""
    schema = df.schema
    cand = [c for c in df.columns if c not in EXCLUDE]
    n = df.height
    null_counts = df.select([pl.col(c).null_count() for c in cand]).row(0)
    nulls = dict(zip(cand, null_counts))
    if dead_ref is None:
        wmax = int(df['WEEK_NUM'].max())
        dead_ref = df.filter(pl.col('WEEK_NUM') > wmax - DEAD_RECENT_WEEKS)
    recent_null = dict(zip(cand, dead_ref.select([pl.col(c).is_null().mean() for c in cand]).row(0)))

    numeric, cat, freq = [], {}, {}
    dropped = dict(extra_drop or {})
    for c in cand:
        t = schema[c]
        if c in dropped:
            continue
        if nulls[c] >= n * 0.995:
            dropped[c] = 'null>=99.5% trong train'
            continue
        if recent_null[c] >= DEAD_NULL_RECENT and nulls[c] < n * DEAD_NULL_ALL:
            dropped[c] = (f'nguồn dữ liệu ngừng: null {recent_null[c]:.0%} ở {DEAD_RECENT_WEEKS} tuần cuối '
                          f'cửa sổ train (toàn cửa sổ {nulls[c] / n:.0%})')
            continue
        if t == pl.String:
            vc = df[c].drop_nulls().value_counts()
            vc = vc.filter(pl.col('count') >= MIN_LEVEL_COUNT).sort('count', descending=True)
            levels = vc[c].to_list()
            if len(levels) == 0:
                dropped[c] = 'không có mức nào đủ phổ biến'
                continue
            if len(levels) <= MAX_CAT_LEVELS:
                if len(levels) == 1 and nulls[c] == 0:
                    dropped[c] = 'hằng số'
                    continue
                cat[c] = levels  # code = index; null -> NaN; mức hiếm/mới -> len(levels)
            else:
                freq[c] = dict(zip(levels, (vc['count'] / n).to_list()))
        else:
            s = df[c].cast(pl.Float64)
            if s.drop_nulls().n_unique() <= 1:
                dropped[c] = 'hằng số'
                continue
            numeric.append(c)
    eng = list(engineered_exprs(set(df.columns)).keys())
    return {'numeric': numeric, 'cat': cat, 'freq': freq, 'engineered': eng, 'dropped': dropped,
            'n_fit_rows': n}


def feature_names(enc: dict) -> list[str]:
    return (enc['numeric'] + list(enc['cat'].keys()) + [f + '__freq' for f in enc['freq']]
            + enc['engineered'] + ['fe_n_null'])


def build_matrix(df: pl.DataFrame, enc: dict, keep: list[str] | None = None) -> tuple[np.ndarray, list[str], list[str]]:
    """Trả về (X float32, tên feature, tên feature categorical). keep: chỉ giữ các feature này (theo thứ tự)."""
    names_all = feature_names(enc)
    names = keep if keep is not None else names_all
    idx = {f: i for i, f in enumerate(names)}
    X = np.full((df.height, len(names)), np.nan, dtype=np.float32)

    def put(name, arr):
        if name in idx:
            X[:, idx[name]] = arr

    for c in enc['numeric']:
        if c in idx:
            put(c, df[c].cast(pl.Float32).to_numpy() if c in df.columns else np.nan)
    for c, levels in enc['cat'].items():
        if c in idx and c in df.columns:
            m = {v: float(i) for i, v in enumerate(levels)}
            arr = df[c].replace_strict(m, default=float(len(levels)), return_dtype=pl.Float32).to_numpy().astype(np.float32)
            arr[df[c].is_null().to_numpy()] = np.nan
            put(c, arr)
    for c, m in enc['freq'].items():
        f = c + '__freq'
        if f in idx and c in df.columns:
            arr = df[c].replace_strict(m, default=0.0, return_dtype=pl.Float32).to_numpy().astype(np.float32)
            arr[df[c].is_null().to_numpy()] = np.nan
            put(f, arr)
    eng = engineered_exprs(set(df.columns))
    need = [k for k in enc['engineered'] if k in idx and k in eng]
    if need:
        E = df.select([eng[k].cast(pl.Float32).alias(k) for k in need])
        for k in need:
            a = E[k].to_numpy().astype(np.float32)
            a[~np.isfinite(a)] = np.nan
            put(k, a)
    if 'fe_n_null' in idx:
        base_cols = [c for c in enc['numeric'] if c in df.columns]
        put('fe_n_null', df.select(pl.sum_horizontal([pl.col(c).is_null().cast(pl.Int32) for c in base_cols]))
            .to_series().cast(pl.Float32).to_numpy())
    cats = [c for c in names if c in enc['cat']]
    return X, names, cats


def load_artifacts():
    with open(os.path.join(ART, 'meta.json'), encoding='utf-8') as f:
        meta = json.load(f)
    with open(os.path.join(ART, 'encoder.json'), encoding='utf-8') as f:
        enc = json.load(f)
    return meta, enc


def predict_df(df: pl.DataFrame, meta: dict, enc: dict, art_dir: str = ART, return_parts: bool = False):
    import lightgbm as lgb
    X, names, _ = build_matrix(df, enc, keep=meta['features'])
    preds, parts = [], {}
    for m in meta['models']:
        path = os.path.join(art_dir, m['file'])
        if m['type'] == 'lgb':
            booster = lgb.Booster(model_file=path)
            p = booster.predict(X, num_threads=os.cpu_count())
        elif m['type'] == 'xgb':
            import xgboost as xgb
            bst = xgb.Booster()
            bst.load_model(path)
            p = bst.predict(xgb.DMatrix(X, missing=np.nan), output_margin=False)
        elif m['type'] == 'cat':
            from catboost import CatBoostClassifier
            cb = CatBoostClassifier()
            cb.load_model(path)
            p = cb.predict_proba(X)[:, 1]
        else:
            raise ValueError(m['type'])
        preds.append((m['weight'], np.asarray(p, dtype=np.float64)))
        parts[m['name']] = preds[-1][1]
    # Trung bình có trọng số trên thang logit (không phụ thuộc kích thước batch đầu vào)
    eps = 1e-7
    z = sum(w * np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps))) for w, p in preds)
    z = z / sum(w for w, _ in preds)
    score = 1.0 / (1.0 + np.exp(-z))
    return (score, parts) if return_parts else score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    meta, enc = load_artifacts()
    df = pl.read_parquet(args.input)
    if 'target' in df.columns:
        df = df.drop('target')
    score = predict_df(df, meta, enc)
    pl.DataFrame({'case_id': df['case_id'].cast(pl.Int64), 'score': score}).write_csv(args.output)
    print(f'Đã ghi {len(score):,} dòng -> {args.output}')


if __name__ == '__main__':
    main()


===== FILE 3: .py file =====
"""Tiện ích dùng chung cho các script huấn luyện/thử nghiệm."""
from __future__ import annotations

import os
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
WORK = os.path.join(ROOT, 'work')
ART = os.path.join(ROOT, 'artifacts')
DATA = os.path.join(ROOT, 'features.parquet')
SEED = 42

from predict import build_matrix, feature_names, fit_encoder  # noqa: E402,F401


def gini_stability(week, y, s) -> dict:
    """Cùng công thức với score.py."""
    week = np.asarray(week); y = np.asarray(y); s = np.asarray(s)
    weeks = np.unique(week)
    ginis = np.array([2 * roc_auc_score(y[week == w], s[week == w]) - 1 for w in weeks])
    a, b = np.polyfit(weeks.astype(float), ginis, 1)
    res = ginis - (a * weeks + b)
    return {'gini_overall': float(2 * roc_auc_score(y, s) - 1), 'mean_gini': float(ginis.mean()),
            'slope_a': float(a), 'std_resid': float(res.std()),
            'stability': float(ginis.mean() + 88.0 * min(0.0, a) - 0.5 * res.std()),
            'weekly': [round(float(g), 4) for g in ginis]}


def fmt(r: dict) -> str:
    return (f"gini {r['gini_overall']:.4f} | stab {r['stability']:.4f} (mean {r['mean_gini']:.4f}, "
            f"slope {r['slope_a']:+.5f}, sd {r['std_resid']:.4f})")


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self, msg):
        print(f'[{time.time() - self.t0:7.1f}s] {msg}', flush=True)


===== FILE 4: .py file =====
"""Adversarial validation trong Train: phân biệt tuần 30–35 với tuần 36–43 (chỉ dùng feature, không dùng nhãn).
Feature có độ quan trọng adversarial cao = phân phối trôi theo thời gian -> ứng viên loại bỏ."""
import json
import os

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

from common import SEED, WORK, Timer

T = Timer()
meta = json.load(open(os.path.join(WORK, 'dev_meta.json')))
names, cats = meta['names'], meta['cats']
X = np.load(os.path.join(WORK, 'dev_X.npy'), mmap_mode='r')
wk = np.load(os.path.join(WORK, 'dev_week.npy'))
m = wk >= 24
Xa = np.ascontiguousarray(X[m]); ya = (wk[m] >= 36).astype(int)
rng = np.random.RandomState(SEED)
idx = rng.permutation(len(ya)); cut = int(0.7 * len(ya))
params = dict(objective='binary', metric='auc', learning_rate=0.1, num_leaves=32, min_data_in_leaf=500,
              feature_fraction=0.5, seed=SEED, num_threads=12, verbose=-1)
d = lgb.Dataset(Xa[idx[:cut]], ya[idx[:cut]], feature_name=names, categorical_feature=cats)
b = lgb.train(params, d, 200)
p = b.predict(Xa[idx[cut:]])
T(f'adversarial AUC {roc_auc_score(ya[idx[cut:]], p):.4f}')
imp = sorted(zip(names, b.feature_importance('gain')), key=lambda t: -t[1])
tot = sum(v for _, v in imp)
for n_, v in imp[:40]:
    print(f'{v / tot:.4f}  {n_}')
json.dump({n_: float(v / tot) for n_, v in imp}, open(os.path.join(WORK, 'dev', 'adv_imp.json'), 'w'))


===== FILE 5: .py file =====
"""Tạo ma trận feature cho thí nghiệm nội bộ (encoder fit chỉ trên tuần 0–35).

Dev split (chỉ trong Train): fit tuần 0–35, holdout tuần 36–43. Valid 44–51 KHÔNG dùng ở đây.
"""
import json
import os

import numpy as np
import polars as pl

from common import DATA, WORK, Timer, build_matrix, fit_encoder

T = Timer()
os.makedirs(WORK, exist_ok=True)
df = pl.read_parquet(DATA).filter(pl.col('WEEK_NUM') <= 43)
T(f'loaded {df.shape}')
# Cột 'chết' xác định theo 4 tuần cuối của cửa sổ Train đầy đủ (40–43), giống quy trình mô hình nộp
enc = fit_encoder(df.filter(pl.col('WEEK_NUM') <= 35), dead_ref=df.filter(pl.col('WEEK_NUM') >= 40))
print({k: v for k, v in enc['dropped'].items() if 'ngừng' in v})
T(f"encoder: {len(enc['numeric'])} num, {len(enc['cat'])} cat, {len(enc['freq'])} freq, dropped {len(enc['dropped'])}")
X, names, cats = build_matrix(df, enc)
T(f'matrix {X.shape}')
np.save(os.path.join(WORK, 'dev_X.npy'), X)
np.save(os.path.join(WORK, 'dev_week.npy'), df['WEEK_NUM'].to_numpy())
np.save(os.path.join(WORK, 'dev_y.npy'), df['target'].to_numpy().astype(np.int8))
with open(os.path.join(WORK, 'dev_meta.json'), 'w') as f:
    json.dump({'names': names, 'cats': cats, 'enc': enc}, f)
T('saved')


===== FILE 6: .py file =====
"""Thí nghiệm LightGBM trên dev split (fit tuần 0–35, holdout 36–43)."""
import argparse
import json
import os

import lightgbm as lgb
import numpy as np

from common import SEED, WORK, Timer, fmt, gini_stability

ap = argparse.ArgumentParser()
ap.add_argument('--tag', default='base')
ap.add_argument('--feats', default=None, help='json list feature giữ lại')
ap.add_argument('--lr', type=float, default=0.05)
ap.add_argument('--leaves', type=int, default=64)
ap.add_argument('--min_leaf', type=int, default=200)
ap.add_argument('--ff', type=float, default=0.5)
ap.add_argument('--l2', type=float, default=10.0)
ap.add_argument('--depth', type=int, default=-1)
ap.add_argument('--maxbin', type=int, default=255)
ap.add_argument('--recent_w', type=float, default=0.0, help='trọng số mẫu = 1 + recent_w * week/35')
ap.add_argument('--first_week', type=int, default=0)
ap.add_argument('--rounds', type=int, default=5000)
ap.add_argument('--no_cat', action='store_true')
ap.add_argument('--drop', default='', help='các chuỗi con, cách nhau dấu phẩy: loại feature chứa chuỗi đó')
args = ap.parse_args()

T = Timer()
meta = json.load(open(os.path.join(WORK, 'dev_meta.json')))
names, cats = meta['names'], meta['cats']
X = np.load(os.path.join(WORK, 'dev_X.npy'), mmap_mode='r')
wk = np.load(os.path.join(WORK, 'dev_week.npy'))
y = np.load(os.path.join(WORK, 'dev_y.npy'))
cols = list(range(len(names)))
if args.feats:
    keep = json.load(open(args.feats))
    cols = [names.index(f) for f in keep if f in names]
if args.drop:
    pats = args.drop.split(',')
    cols = [i for i in cols if not any(p in names[i] for p in pats)]
fn = [names[i] for i in cols]
print('n features', len(fn))
cf = [] if args.no_cat else [f for f in fn if f in cats]
tr = (wk <= 35) & (wk >= args.first_week)
ho = wk >= 36
Xtr = np.ascontiguousarray(X[tr][:, cols]); Xho = np.ascontiguousarray(X[ho][:, cols])
T(f'data tr {Xtr.shape} ho {Xho.shape}')
w = 1.0 + args.recent_w * wk[tr] / 35.0
params = dict(objective='binary', metric='auc', learning_rate=args.lr, num_leaves=args.leaves,
              min_data_in_leaf=args.min_leaf, feature_fraction=args.ff, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=args.l2, max_depth=args.depth, max_bin=args.maxbin, cat_smooth=50, cat_l2=10,
              min_data_per_group=200, max_cat_to_onehot=8, seed=SEED, deterministic=True, num_threads=12,
              verbose=-1)
dtr = lgb.Dataset(Xtr, y[tr], weight=w, feature_name=fn, categorical_feature=cf, free_raw_data=True)
dho = lgb.Dataset(Xho, y[ho], reference=dtr)
bst = lgb.train(params, dtr, args.rounds, valid_sets=[dho],
                callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(250)])
T(f'best iter {bst.best_iteration}')
p = bst.predict(Xho, num_iteration=bst.best_iteration)
r = gini_stability(wk[ho], y[ho], p)
print(args.tag, fmt(r), r['weekly'])
imp = dict(zip(fn, bst.feature_importance('gain').tolist()))
os.makedirs(os.path.join(WORK, 'dev'), exist_ok=True)
json.dump({'args': vars(args), 'best_iter': bst.best_iteration, 'res': r, 'imp': imp},
          open(os.path.join(WORK, 'dev', f'lgb_{args.tag}.json'), 'w'))
np.save(os.path.join(WORK, 'dev', f'pho_lgb_{args.tag}.npy'), p)


===== FILE 7: .py file =====
"""Thí nghiệm XGBoost / CatBoost trên dev split (fit tuần 0–35, holdout 36–43)."""
import argparse
import json
import os

import numpy as np

from common import SEED, WORK, Timer, fmt, gini_stability

ap = argparse.ArgumentParser()
ap.add_argument('--model', choices=['xgb', 'cat'], required=True)
ap.add_argument('--tag', default='base')
ap.add_argument('--drop', default='firstclxcampaign_1125D,datefirstoffer_1144D,__min_m')
ap.add_argument('--lr', type=float, default=0.05)
ap.add_argument('--depth', type=int, default=6)
ap.add_argument('--rounds', type=int, default=4000)
ap.add_argument('--recent_w', type=float, default=0.0)
args = ap.parse_args()

T = Timer()
meta = json.load(open(os.path.join(WORK, 'dev_meta.json')))
names, cats = meta['names'], meta['cats']
X = np.load(os.path.join(WORK, 'dev_X.npy'), mmap_mode='r')
wk = np.load(os.path.join(WORK, 'dev_week.npy'))
y = np.load(os.path.join(WORK, 'dev_y.npy'))
pats = [p for p in args.drop.split(',') if p]
cols = [i for i, n in enumerate(names) if not any(p in n for p in pats)]
fn = [names[i] for i in cols]
tr, ho = wk <= 35, wk >= 36
Xtr = np.ascontiguousarray(X[tr][:, cols]); Xho = np.ascontiguousarray(X[ho][:, cols])
w = 1.0 + args.recent_w * wk[tr] / 35.0
T(f'data {Xtr.shape}')

if args.model == 'xgb':
    import xgboost as xgb
    dtr = xgb.QuantileDMatrix(Xtr, y[tr], weight=w, missing=np.nan, max_bin=255)
    dho = xgb.QuantileDMatrix(Xho, y[ho], ref=dtr, missing=np.nan, max_bin=255)
    params = dict(objective='binary:logistic', eval_metric='auc', eta=args.lr, max_depth=args.depth,
                  min_child_weight=50, subsample=0.8, colsample_bytree=0.4, reg_lambda=10, tree_method='hist', max_bin=255,
                  nthread=12, seed=SEED)
    bst = xgb.train(params, dtr, args.rounds, evals=[(dho, 'ho')], early_stopping_rounds=200, verbose_eval=250)
    best = bst.best_iteration + 1
    p = bst.predict(dho, iteration_range=(0, best))
else:
    from catboost import CatBoostClassifier, Pool
    ci = [j for j, n in enumerate(fn) if n in cats]
    def topool(A, yy, ww=None):
        import pandas as pd
        df = pd.DataFrame(A, columns=fn)
        for c in [fn[j] for j in ci]:
            df[c] = df[c].fillna(-1).astype(np.int32)
        return Pool(df, yy, cat_features=ci, weight=ww)
    ptr, pho = topool(Xtr, y[tr], w), topool(Xho, y[ho])
    T('pools built')
    m = CatBoostClassifier(iterations=args.rounds, learning_rate=args.lr, depth=args.depth, l2_leaf_reg=10,
                           eval_metric='AUC', random_seed=SEED, thread_count=12, od_type='Iter', od_wait=200,
                           border_count=254, verbose=250, use_best_model=True)
    m.fit(ptr, eval_set=pho)
    best = m.get_best_iteration() + 1
    p = m.predict_proba(pho)[:, 1]
T(f'best iter {best}')
r = gini_stability(wk[ho], y[ho], p)
print(args.model, args.tag, fmt(r), r['weekly'])
json.dump({'args': vars(args), 'best_iter': int(best), 'res': r},
          open(os.path.join(WORK, 'dev', f'{args.model}_{args.tag}.json'), 'w'))
np.save(os.path.join(WORK, 'dev', f'pho_{args.model}_{args.tag}.npy'), p)


===== FILE 8: .py file =====
"""Quy trình đầy đủ: features.parquet -> preds_valid.csv + artifacts/.

    python train.py            # cả hai giai đoạn
    python train.py --stage valid | final

Giai đoạn 'valid': encoder + mô hình fit CHỈ trên tuần 0–43, dự đoán tuần 44–51 -> preds_valid.csv.
Giai đoạn 'final': lặp lại đúng quy trình trên tuần 0–51 -> artifacts/ (dùng bởi predict.py).
Số vòng boosting cố định (lấy từ thí nghiệm early-stopping trong Train: fit 0–35, holdout 36–43,
xem src/dev_*.py), nhân hệ số theo kích thước dữ liệu. Seed cố định.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from predict import build_matrix, fit_encoder, predict_df  # noqa: E402

ART = os.path.join(ROOT, 'artifacts')
SEED = 42
DATA = os.path.join(ROOT, 'features.parquet')

# Feature "đồng hồ lịch": tính tương đối với một mốc lịch cố định nên trôi tuyến tính theo thời gian
CLOCK_PATTERNS = ['firstclxcampaign_1125D', 'datefirstoffer_1144D', '__min_m']

LGB_PARAMS = dict(objective='binary', learning_rate=0.03, num_leaves=64, min_data_in_leaf=500,
                  feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=255,
                  cat_smooth=50, cat_l2=10, min_data_per_group=200, max_cat_to_onehot=8,
                  deterministic=True, num_threads=12, verbose=-1)
XGB_PARAMS = dict(objective='binary:logistic', eta=0.05, max_depth=6, min_child_weight=50, subsample=0.8,
                  colsample_bytree=0.4, reg_lambda=10, tree_method='hist', max_bin=255, nthread=12)
# Mỗi mô hình: (tên, loại, tham số riêng, số vòng tốt nhất ở dev (early stopping, fit 665k dòng), trọng số)
MODELS = [
    ('lgb_regB_s42', 'lgb', {'seed': 42}, 750, 1.0),                                          # dev 'regB'
    ('lgb_regA_s7', 'lgb', {'seed': 7, 'num_leaves': 32, 'min_data_in_leaf': 1000}, 1123, 1.0),  # dev 'regA'
    ('xgb_d6_s42', 'xgb', {'seed': 42}, 893, 1.0),                                            # dev 'xgb_base'
]
RECENT_W = 0.0  # thử trọng số tăng theo tuần (dev 'rw2') -> kém hơn, không dùng
SMOKE = False
DEV_ROWS = 665_266  # số dòng fit ở dev (tuần 0–35)
ITER_SCALE_POW = 0.5  # số vòng = dev_iter * (n_rows / DEV_ROWS) ** 0.5


def log(msg, t0=[time.time()]):
    print(f'[{time.time() - t0[0]:7.1f}s] {msg}', flush=True)


def select_features(names: list[str]) -> list[str]:
    return [n for n in names if not any(p in n for p in CLOCK_PATTERNS)]


def train_models(X, y, wk, names, cats, n_rows_scale):
    import lightgbm as lgb
    out = []
    w = 1.0 + RECENT_W * (wk - wk.min()) / max(1, wk.max() - wk.min())
    for name, typ, extra, dev_iter, weight in MODELS:
        n_iter = 5 if SMOKE else int(round(dev_iter * n_rows_scale ** ITER_SCALE_POW))
        log(f'train {name} ({typ}) {n_iter} rounds')
        if typ == 'lgb':
            p = dict(LGB_PARAMS, **extra)
            d = lgb.Dataset(X, y, weight=w, feature_name=names, categorical_feature=cats, free_raw_data=True)
            m = lgb.train(p, d, n_iter)
            del d
        elif typ == 'xgb':
            import xgboost as xgb
            d = xgb.QuantileDMatrix(X, y, weight=w, missing=np.nan, max_bin=255)
            m = xgb.train(dict(XGB_PARAMS, **extra), d, n_iter)
            del d
        else:
            raise ValueError(typ)
        gc.collect()
        out.append((name, typ, m, weight))
    return out


def run(stage: str):
    t_stage = time.time()
    hi = 43 if stage == 'valid' else 51
    df = pl.read_parquet(DATA)
    tr = df.filter(pl.col('WEEK_NUM') <= hi)
    va = df.filter(pl.col('WEEK_NUM').is_between(44, 51)).drop('target') if stage == 'valid' else None
    del df
    gc.collect()
    log(f'[{stage}] fit rows {tr.height:,} (tuần 0–{hi})')
    enc = fit_encoder(tr)
    X, names, cats = build_matrix(tr, enc)
    keep = select_features(names)
    if len(keep) < len(names):
        idx = [names.index(k) for k in keep]
        X = np.ascontiguousarray(X[:, idx])
    cats = [c for c in cats if c in keep]
    y = tr['target'].to_numpy().astype(np.int8)
    wk = tr['WEEK_NUM'].to_numpy()
    n_fit = tr.height
    del tr
    gc.collect()
    log(f'matrix {X.shape}, cat {len(cats)}')
    models = train_models(X, y, wk, keep, cats, n_fit / DEV_ROWS)
    del X
    gc.collect()

    if SMOKE:
        sub = os.path.join(ROOT, 'work', f'smoke_{stage}')
    elif stage == 'valid':
        sub = os.path.join(ROOT, 'work', 'valid_model')
    else:
        sub = ART
    os.makedirs(sub, exist_ok=True)
    meta = {'features': keep, 'categorical': cats, 'fit_weeks': [0, hi], 'models': []}
    for name, typ, m, weight in models:
        fname = f'{name}.txt' if typ == 'lgb' else f'{name}.json'
        m.save_model(os.path.join(sub, fname))
        meta['models'].append({'name': name, 'type': typ, 'file': fname, 'weight': weight})
    with open(os.path.join(sub, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(sub, 'encoder.json'), 'w', encoding='utf-8') as f:
        json.dump(enc, f, ensure_ascii=False)

    if stage == 'valid':
        score, parts = predict_df(va, meta, enc, art_dir=sub, return_parts=True)
        out = os.path.join(ROOT, 'work', 'smoke_preds_valid.csv') if SMOKE else os.path.join(ROOT, 'preds_valid.csv')
        pl.DataFrame({'case_id': va['case_id'].cast(pl.Int64), 'score': score}).write_csv(out)
        pl.DataFrame({'case_id': va['case_id'].cast(pl.Int64), 'WEEK_NUM': va['WEEK_NUM'],
                      **{n: p for n, p in parts.items()}}).write_parquet(os.path.join(sub, 'valid_parts.parquet'))
        log(f'preds_valid.csv: {va.height:,} dòng')
    log(f'[{stage}] xong trong {time.time() - t_stage:.0f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['valid', 'final', 'all'], default='all')
    ap.add_argument('--smoke', action='store_true', help='chạy thử nhanh (5 vòng), ghi vào work/smoke_*')
    a = ap.parse_args()
    SMOKE = a.smoke
    for s in (['valid', 'final'] if a.stage == 'all' else [a.stage]):
        run(s)


# Yêu cầu
Chấm bài U theo 8 tiêu chí C1–C8 (thang 0–4). Không chấm độ chính xác dự đoán.
Trả về JSON đúng dạng:
{"submission": "U",
  "scores": {"C1": {"score": 0, "evidence": "..."}, ..., "C8": {"score": 0, "evidence": "..."}},
  "serious_issues": ["..."],
  "summary": "3–5 câu"}