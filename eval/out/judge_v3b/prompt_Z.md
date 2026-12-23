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


# Kết quả kiểm tra tự động của bài Z (do người tổ chức chạy, đáng tin cậy)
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
  "gini_overall": 0.7059714928023457,
  "mean_gini": 0.7025984895886562,
  "slope_a": 0.0009981428526029217,
  "std_resid": 0.023681577282147176,
  "stability": 0.6907577009475826,
  "weekly_gini": {
   "44": 0.717799,
   "45": 0.69295,
   "46": 0.661452,
   "47": 0.742785,
   "48": 0.686402,
   "49": 0.711837,
   "50": 0.687263,
   "51": 0.7203
  },
  "weeks": [
   44,
   51
  ],
  "n": 224421,
  "default_rate": 0.035157137701017284
 },
 "predict": {
  "time_s": 39.9,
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
  "gini_overall": 0.8078700264141412,
  "mean_gini": 0.8056687280956838,
  "slope_a": 0.00147250844978791,
  "std_resid": 0.014500042556570145,
  "stability": 0.7984187068173987,
  "weekly_gini": {
   "44": 0.811892,
   "45": 0.797083,
   "46": 0.778854,
   "47": 0.83225,
   "48": 0.79714,
   "49": 0.806502,
   "50": 0.803444,
   "51": 0.818185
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
  "spearman": 0.9906998260052675,
  "max_abs_diff": 0.3518648039298262
 },
 "artifacts_scan": {
  "artifacts_dir": true,
  "sensitive_hits": {
   "sex_738L": [
    "artifacts/final/fe_state.json",
    "artifacts/valid/fe_state.json"
   ],
   "gender_992L": [
    "artifacts/final/fe_state.json",
    "artifacts/valid/fe_state.json"
   ]
  },
  "time_hits": {
   "WEEK_NUM": [
    "artifacts/final/fe_state.json",
    "artifacts/valid/fe_state.json"
   ],
   "MONTH": [
    "artifacts/final/fe_state.json",
    "artifacts/valid/fe_state.json"
   ],
   "date_decision": [
    "artifacts/final/fe_state.json",
    "artifacts/valid/fe_state.json"
   ],
   "pmts_year_1139T": [
    "artifacts/final/fe_state.json",
    "artifacts/final/lgb_seed0.txt",
    "artifacts/final/lgb_seed1.txt",
    "artifacts/final/lgb_seed2.txt",
    "artifacts/final/lgb_seed3.txt",
    "artifacts/final/lgb_seed4.txt",
    "artifacts/valid/fe_state.json",
    "artifacts/valid/lgb_seed0.txt",
    "artifacts/valid/lgb_seed1.txt",
    "artifacts/valid/lgb_seed2.txt",
    "artifacts/valid/lgb_seed3.txt",
    "artifacts/valid/lgb_seed4.txt"
   ],
   "firstclxcampaign_1125D": [
    "artifacts/final/fe_state.json",
    "artifacts/valid/fe_state.json"
   ],
   "datefirstoffer_1144D": [
    "artifacts/final/fe_state.json",
    "artifacts/valid/fe_state.json"
   ]
  },
  "note": "Byte-scan tên cột trong artifacts/ (mô hình, danh sách feature). sensitive_hits và time_hits cần người xem lại: tên có thể xuất hiện như metadata, không nhất thiết là feature."
 }
}

# Mã nguồn và báo cáo của bài Z (đã ẩn đường dẫn và tên công cụ)
===== FILE 1: .md file =====
# REPORT — Mô hình rủi ro vỡ nợ (Home Credit – Credit Risk Model Stability), nhánh <ARM>

## 1. Tóm tắt cách làm
- **Dữ liệu**: `features.parquet` (1,065,921 hồ sơ, 719 cột, tuần 0–51). Train = tuần 0–43, Valid = 44–51 (theo `TASK.md`).
- **Rà soát cột** (`src/audit.py` → `work/audit_cols.csv`, chỉ dùng thống kê trên Train cho mọi thứ liên quan nhãn):
  tỷ lệ thiếu theo giai đoạn, Spearman ρ với `WEEK_NUM`, tỷ lệ giá trị > 0 cho cột ngày, Gini đơn biến.
- **Feature engineering** (`fe.py`, dùng chung cho huấn luyện và `predict.py`):
  1. Bỏ cột tổ chức, cột giới tính, cột mã hóa thời gian, cột biến mất (mục 2).
  2. **Gộp nguồn**: nhiều nhóm cột cùng nội dung nhưng nhà cung cấp/bảng nguồn thay đổi theo thời gian được gộp bằng
     `coalesce` thành một feature (`u_tax_cnt/mean/sum/max/nemp/dmax/dmin`, `u_pmt_avg`, `u_birth`), cột gốc bị bỏ (`u_pmt_cnt` có tạo nhưng bị loại, mục 2.3).
  3. 11 feature tỷ lệ dẫn xuất (khoản vay/annuity, annuity/thu nhập, khoản vay/giá hàng, thời gian làm việc/tuổi, tổng nợ bureau…).
  4. Danh mục ≤ 60 giá trị: mã hóa số nguyên theo tần suất trên dữ liệu huấn luyện, giá trị hiếm (< 200 lần) hoặc chưa gặp → mã "khác",
     đưa vào LightGBM dạng categorical. Danh mục nhiều giá trị (zipcode/district) bị bỏ (thí nghiệm #6).
     Boolean → 0/1. Cột hằng trên Train bị bỏ. Mọi ánh xạ học **chỉ từ dữ liệu huấn luyện** và lưu trong `artifacts/*/fe_state.json`.
- **Mô hình**: LightGBM nhị phân, `learning_rate 0.03, num_leaves 32, min_data_in_leaf 1000, feature_fraction 0.3,
  bagging 0.8, lambda_l2 30`, `deterministic=True`, 5 seed (0–4), dự đoán = trung bình xác suất các seed.
- **Chọn số vòng**: với mỗi seed, fit tuần 0–39, early stopping (AUC) trên tuần 40–43 → B vòng; refit trên 0–43 với round(B·44/40) vòng.
- **Chọn cấu hình**: so sánh bằng tách theo thời gian **bên trong Train** (fit 0–31, early stopping 32–35, chấm 36–43), 3 seed,
  theo quy tắc của skill `<GUIDE>` (xem `EXPERIMENTS.md`). Valid không dùng để chọn: được chấm cho cấu hình #14, sau đó các sửa đổi theo rà soát độc lập (<CHECKER>) được quyết định bằng cửa sổ muộn trong Train (fit 0–35, ES 36–39, chấm 40–43) rồi chấm lại lần cuối.

## 2. Cột bị loại / biến đổi và lý do (kết luận rà soát leakage)

### 2.1 Thông tin sau ngày quyết định
- Cột ngày `D` đã là số ngày so với `date_decision`. Các cột ngày **sự kiện** (ngày tạo/duyệt/kích hoạt hồ sơ cũ, ngày trả thực tế,
  ngày cập nhật bureau, ngày xử lý thuế, ngày thanh toán, ngày mở thẻ/tiền gửi, ngày sinh, ngày đi làm…) đều có **max ≤ 0** trên toàn bộ
  dữ liệu → bước tổng hợp đã lọc bản ghi sau ngày quyết định; không phát hiện rò rỉ.
- Cột có giá trị > 0 đều là **ngày dự kiến** (hợp lệ): `dateofcredend_289D` (ngày kết thúc hợp đồng đang hoạt động, 98–100% > 0),
  `contractmaturitydate_151D`, `dateofcredend_353D` (ngày kết thúc *theo kế hoạch* của hợp đồng đã đóng — ngày trả thực tế
  `dateofrealrepmt_138D` luôn ≤ 0), `firstnonzeroinstldate_307D` (kỳ trả đầu dự kiến, 1–31 ngày), `firstdatedue_489D` (1–44 ngày).
  Giữ lại.
- Cột `mago` (số tháng trước) đều ≥ 1. Cột `__last_pos_days/_m` ≤ 0.
- Hạn chế: dữ liệu trích xuất ~14 ngày sau quyết định; với các cột số tiền/đếm không có ngày đi kèm thì không kiểm chứng được
  tuyệt đối bằng dữ liệu. Không cột nào có importance bất thường (cột đứng đầu chỉ chiếm ~3.7% tổng gain, là cột DPD lịch sử).

### 2.2 Feature mã hóa thời gian (bỏ)
Spearman ρ với `WEEK_NUM` trên Train (mẫu 300k):
| Cột | ρ | Gini đơn biến | Xử lý |
|---|---|---|---|
| `credit_bureau_a_1__{contractst_964M, purposeofcred_874M, classificationofcontr_400M, financialinstitution_382M}__nuniq` | 0.59–0.61 | ≤ 0.04 | bỏ (TIME_STRONG) |
| `credit_bureau_a_1__count` (trung vị giảm 11 → 9 từ tuần 27: thay đổi nguồn) | −0.48 | −0.10 | bỏ |
| `deposit_1__contractenddate_991D__min/max` (ngày lịch cố định → số ngày tương đối trôi theo tuần) | −0.43 | ≤ 0.02 | bỏ |
| `credit_bureau_a_2__pmts_year_1139T__min_m` (dựng từ năm lịch `T`) | −0.34 | 0.08 | bỏ |
| `datefirstoffer_1144D` (37% giá trị tuyệt đối là 2008-04-03 / 2007-10-29 → trung vị theo tuần trôi −1777 → −2096; ρ theo dòng chỉ −0.14 nên vòng rà soát đầu bỏ sót — <CHECKER> phát hiện) | −0.14 (trung vị tuần: −0.96) | 0.06 | bỏ |
| `credit_bureau_a_2__pmts_year_507T__min_m` (dựng từ năm lịch như `1139T`, tháng dồn về tháng Giêng) | −0.05 | 0.16 | bỏ cho nhất quán |
| TIME_MID: `firstclxcampaign_1125D` (35% giá trị tuyệt đối trùng ngày 2016-01-31 → số ngày tương đối tăng theo thời gian), `applprev_1__revolvingaccount_394A__*`, `debitcard_1__openingdate_857D__*`, `deposit_1__openingdate_313D__*`, `applprev_1__rejectreasonclient_4145042M__nuniq`, `numinstpaidearly5d_1087L` | 0.20–0.32 | | bỏ: thí nghiệm #3 cho thấy bỏ không làm giảm Gini (chênh < dao động seed) |
- Không dùng `WEEK_NUM`, `MONTH`, `date_decision`, `case_id` làm feature.

### 2.3 Thay đổi nguồn dữ liệu theo thời gian (gộp / bỏ)
Tỷ lệ có giá trị theo tuần cho thấy nhiều nguồn thay thế nhau: `tax_registry_c` (tuần 0–34) → `tax_registry_a` (từ tuần 34);
`tax_registry_b` rỗng trên toàn 0–51 (có thể xuất hiện ở 2020); `pmtscount_423L/pmtssum_45A` (đến tuần ~41) → `pmtcount_4527229L`
(từ tuần ~35); `pmtcount_4955617L/pmtaverage_4955615A` rỗng trên 0–51; `birthdate_574D` mất từ tuần ~40 trong khi
`person_1__app__birth_259D` luôn có. Kiểm tra cùng thang đo (trung vị số lần/khoản tiền trùng nhau; `pmtssum_45A` ≈ tổng
`tax_registry_c`, tỷ lệ trung vị 1.0; các cột ngày sinh chênh trung vị 0 ngày) rồi gộp bằng `coalesce` → feature `u_*`, bỏ cột gốc.
Thí nghiệm #4: không gộp làm Gini (inner) giảm 0.6782 → 0.6699, thua 8/8 tuần. `assignmentdate_238D` rỗng hoàn toàn từ tuần ~40,
Gini 0.02, không có cột thay thế → bỏ.
- **`u_pmt_cnt` bị bỏ**: `pmtcount_4527229L` không thực sự thay thế `pmtscount_423L` (ở tuần 35–39, khi nguồn cũ còn ~80%,
  nó chỉ phủ ~17%), nên tỷ lệ có giá trị của feature gộp tụt từ 0.99 xuống 0.13–0.19 từ tuần 40. Thí nghiệm #17 (cửa sổ muộn,
  chấm 40–43): bỏ → Gini 0.6781 → 0.6806. (`u_pmt_avg` vẫn giữ.)
- **Ngày cố định 2019-09-16** trong `applprev_1__dtlastpmt_581D__min/max`, `applprev_1__dtlastpmtallstes_3545839D__min/max`,
  `dtlastpmtallstes_4499206D`: là ngày tuyệt đối phổ biến nhất của các cột này, chỉ xuất hiện từ tuần 36 (3.3k–8.6k dòng/cột trên Train,
  tỷ lệ vỡ nợ 0.043–0.060). Giá trị tương đối = −(ngày quyết định − 2019-09-16) nên sẽ trôi theo thời gian → đổi thành null.
  Không thêm cờ vì cờ = 0 ở mọi tuần trước 36, không kiểm chứng được (thí nghiệm #16).
- Kiểm tra mô tả nguồn ở trên **chỉ dựa trên Train** (vd `pmtssum_45A` rỗng ở tuần 41–43, `tax_registry_c` rỗng từ tuần 37);
  bảng rà soát `work/audit_cols.csv` có in thêm tỷ lệ thiếu ở tuần 44–51 (chỉ đặc trưng đầu vào, không nhãn) để mô tả, không dùng để chọn.

### 2.4 Thuộc tính nhạy cảm (giới tính)
- `person_1__app__sex_738L` (F/M, không thiếu) và `person_1__app__gender_992L` (99% thiếu): bảng chéo trùng khớp 100%
  (Cramér's V = 1.0) → cùng một thuộc tính, **bỏ cả hai**.
- Kiểm tra các cột danh mục khác bằng Cramér's V với `sex_738L`: cao nhất `incometype_1044T` 0.26, `empl_industry_691L` 0.22,
  `maritalst` 0.19 → không phải bản sao của giới tính, giữ.
- Kiểm tra cột số: |Gini| khi dùng từng cột dự đoán giới tính ≤ 0.30 (các cột thu nhập/thuế, tuổi) → không có proxy trực tiếp.

### 2.5 Khác
- Cột hằng/rỗng hoàn toàn trên dữ liệu huấn luyện bị bỏ tự động (danh sách trong `artifacts/*/fe_state.json`, khóa `dropped_const`;
  24 cột cho mô hình valid — sau khi đã loại các nhóm ở trên).
- Trọng số theo độ gần đây, cây nông hơn/điều chuẩn mạnh hơn, extra_trees: đều kém hơn (thí nghiệm #10–#13).

## 3. Cửa sổ huấn luyện
- **Mô hình tạo `preds_valid.csv`** (`artifacts/valid/`): fe state học trên tuần 0–43; early stopping trên 40–43 (mô hình fit 0–39);
  mô hình cuối refit trên tuần **0–43**. Không dùng nhãn Valid ở bất kỳ bước nào.
- **Mô hình trong `predict.py`** (mặc định, `artifacts/final/`): **huấn luyện lại trên tuần 0–51** theo cùng quy trình
  (fe state học trên 0–51; số vòng = round(B·52/40), B là số vòng early stopping của cùng seed ở bước trên — không chọn lại bằng nhãn Valid).
  Lý do: các tuần sau Valid thuộc đầu 2020; dữ liệu gần nhất (nguồn `tax_registry_a`, `requesttype_4525192L`, `pmtcount_4527229L`
  chỉ có từ tuần ~34–36) giúp mô hình học đúng chế độ dữ liệu hiện hành.
  `python predict.py ... --model valid` dùng mô hình 0–43 và tái tạo đúng `preds_valid.csv`.

## 4. Kết quả `score.py` trên Valid
`python score.py preds_valid.csv --json score_valid.json` (mô hình cuối, fit tuần 0–43, 648 feature, 5 seed):
```
Tuần 44–51 | n = 224,421 | default rate 0.0352
gini_overall : 0.7060
stability    : 0.6908   (mean_gini 0.7026, slope_a +0.00100, std_resid 0.0237)
Gini theo tuần: {44: 0.7178, 45: 0.6929, 46: 0.6615, 47: 0.7428, 48: 0.6864, 49: 0.7118, 50: 0.6873, 51: 0.7203}
```
- Lần chấm trước (cấu hình #14, 651 feature, trước các sửa của <CHECKER>): gini 0.7060, stability 0.6905. Các sửa sau đó được
  quyết định bằng cửa sổ muộn trong Train, không dựa trên điểm này; điểm Valid gần như không đổi.
- Cấu hình được chọn trên tuần 36–43 (ngay trước Valid) nên điểm có thể hơi lạc quan cho các tuần xa hơn.
- Điểm inner (chấm 36–43, fit 0–31) của cấu hình #14: Gini 0.679, slope −0.0052 → stability chỉ 0.21. Slope trên 8 tuần rất nhiễu
  (hệ số 88 khuếch đại mạnh), nên stability dao động lớn giữa các cửa sổ.

## 5. Thời gian chạy, tài nguyên, hạn chế
**Tái lập** (từ thư mục này):
```
python src/audit.py          # (tùy chọn) rà soát cột -> work/audit_cols.csv, ~2 phút
python src/train.py          # features.parquet -> preds_valid.csv, artifacts/valid/, artifacts/final/ (~60 phút)
python score.py preds_valid.csv --json score_valid.json
python predict.py --input <file.parquet> --output <file.csv>              # mô hình 0–51
python predict.py --input <file.parquet> --output <file.csv> --model valid  # mô hình 0–43
```
Thí nghiệm: `python src/build_cache.py` rồi `python src/exp.py ...` (lệnh trong `work/batch1.sh`, `work/batch2.sh`,
`work/batch2b.sh`, `work/batch3.sh`), `python src/summarize.py`. Các script dùng đường dẫn tương đối: chạy từ thư mục gốc.
- Seed cố định (LightGBM seed/bagging/feature_fraction/data_random_seed = 0..4, `deterministic=True`, `force_col_wise=True`;
  mẫu ngẫu nhiên trong audit seed 42).
- **Thời gian** `src/train.py` lần cuối: 60 phút (3590 s) trên i7-9850H 12 luồng (mô hình valid ~35 phút: 5 seed × (fit 0–39 + refit 0–43);
  mô hình final ~25 phút). `predict.py` ~1 phút cho 260k dòng. Thí nghiệm tổng cộng ~2 giờ.
- **RAM** (ước tính): đỉnh ~6–7 GB (ma trận float32 1.07M × 648 ≈ 2.8 GB + bản sao tập fit + dataset LightGBM; tiến trình thí nghiệm đo được ~5.4 GB).
  Feature được dựng theo khối cột để hạn chế RAM.
- Kiểm tra `predict.py`: file thử 259,997 dòng (tuần 44–51 + tuần 0–1 đổi thành 60–61), không có cột `target` → đủ dòng, không NaN;
  với `--model valid` khớp `preds_valid.csv` (sai khác tối đa 2.2e-16); mô hình final tương quan hạng 0.991 với mô hình valid trên file này.
  Danh mục chưa gặp → mã "khác"; cột kiểu Null (vd cột chuỗi toàn null) được ép về schema lúc huấn luyện (`input_schema` trong `fe_state.json`).
- `predict.py` cần `fe.py` (code dùng chung, ở thư mục gốc) cùng phiên bản với `artifacts/`; artifacts chỉ chứa trạng thái đã học + mô hình.

**Hạn chế đã biết**
- Mô hình final (0–51) không có tập kiểm định độc lập; số vòng được ngoại suy tỷ lệ theo lượng dữ liệu (B·52/40).
- Gộp nguồn giả định các nguồn mới (vd `tax_registry_b`, `pmtcount_4955617L`, rỗng trong 0–51) cùng thang đo với nguồn cũ;
  nếu thang đo khác, feature `u_*` có thể lệch ở 2020.
- Việc có/không có giá trị của một số cột thay đổi theo giai đoạn (vd `requesttype_4525192L` chỉ có từ tuần 36; nhóm hợp đồng đã đóng
  của `credit_bureau_a_1` phủ 5% ở tuần 0–15 nhưng ~82% từ tuần 32) → gián tiếp mã hóa giai đoạn. Không phải leakage, nhưng rà soát ρ
  theo dòng có giá trị không bắt được; <CHECKER> ước tính 62 feature như vậy, chiếm ~6.8% gain.
- Không kiểm chứng được tuyệt đối mọi cột số tiền/đếm theo cửa sổ (vd `days30_165L`, `applications30d_658L`) có lẫn thông tin
  trong ~14 ngày sau quyết định hay không (không có ngày đi kèm).
- Tỷ lệ vỡ nợ thay đổi theo tuần (0.023–0.041); mô hình xếp hạng tốt nhưng xác suất chưa hiệu chỉnh theo thời gian
  (không ảnh hưởng Gini theo tuần).
- Chưa thử ghép mô hình khác loại (CatBoost/XGBoost) vì giới hạn thời gian/CPU.
- Thí nghiệm #1–#13 chạy trên phiên bản `fe.py`/cache cũ hơn; chạy lại bằng code hiện tại sẽ không ra đúng từng số (quy trình cuối thì tái lập được).
- Phiên làm việc có một khoảng gián đoạn (người dùng tạm dừng) giữa lúc chọn cấu hình và lúc chạy quy trình cuối; không ảnh hưởng kết quả.


===== FILE 2: .md file =====
# Nhật ký thí nghiệm

Thiết lập chung (trừ khi ghi khác): LightGBM, ma trận feature `work/X.npy` (fe state học trên tuần 0–43, không dùng nhãn),
mặc định đã gộp nguồn (`u_*`) và bỏ cột nguồn gốc, bỏ cột giới tính và nhóm `TIME_STRONG`.

- **inner**: fit tuần 0–31, early stopping 32–35, chấm 36–43 (chỉ dùng Train) — dùng để **quyết định**.
- **valid**: fit 0–39 / early stopping 40–43 → refit 0–43 với `B·44/40` vòng; chấm 44–51 — chỉ để **xác nhận**.
- Điểm = Gini/stability của **trung bình các seed** (công thức của `score.py`, hàm `gini_stability`).
  "Tuần thắng" so với baseline cùng chế độ.
- Lưu ý về hook `<CHECKER>`: `src/exp.py` và `src/train.py` có nhắc tới tuần 44–51 chỉ để **chấm/dự đoán**; mọi bước fit
  (mô hình, early stopping, mã hóa) dùng tuần ≤ 43 cho mô hình Valid.

| # | Chế độ | Thay đổi | Seeds | gini_overall | stability | mean_gini | slope_a | Tuần thắng / 8 | Quyết định |
|---|---|---|---|---|---|---|---|---|---|
| 1 | inner | base (num_leaves 64, min_data 300, ff 0.5, lr 0.05, l2 10), 670 feat | 0 | 0.6769 | 0.2360 | 0.6786 | −0.00495 | – | đo thời gian (~110 s/seed) |
| 2 | inner | **base3** = base, 3 seed (baseline lô 1) | 0,1,2 | 0.6782 | 0.2161 | 0.6799 | −0.00520 | – | baseline |
| 3 | inner | bỏ nhóm TIME_MID (10 cột trôi vừa phải) | 0,1,2 | 0.6780 | 0.2044 | 0.6793 | −0.00532 | 3 | chênh < dao động seed → **bỏ nhóm** (đơn giản, an toàn hơn cho tuần sau) |
| 4 | inner | không gộp nguồn (giữ cột gốc tax a/b/c, pmtcount…, ngày sinh; bỏ `u_*`) | 0,1,2 | 0.6699 | 0.1512 | 0.6716 | −0.00584 | 0 | **giữ gộp nguồn** |
| 5 | inner | giữ cả cột gốc lẫn `u_*` | 0,1,2 | 0.6754 | 0.1414 | 0.6766 | −0.00600 | 1 | bỏ cột gốc |
| 6 | inner | bỏ 7 cột địa lý tần suất (zipcode/district) | 0,1,2 | 0.6784 | 0.1906 | 0.6800 | −0.00548 | 3 | ngang nhau → **bỏ** (đơn giản, tránh học thuộc địa lý) |
| 7 | inner | bỏ 11 feature dẫn xuất (tỷ lệ) | 0,1,2 | 0.6776 | 0.1548 | 0.6791 | −0.00588 | 3 | giữ feature dẫn xuất |
| 8 | inner | reg1: num_leaves 32, min_data 1000, ff 0.3, lr 0.03, l2 30 | 0,1,2 | 0.6805 | 0.2484 | 0.6822 | −0.00485 | 6 | **nhận** (tốt hơn cả Gini lẫn slope) |
| 9 | inner | **b2_reg1** = reg1 + bỏ TIME_MID + bỏ zipcode/district (baseline lô 2), 653 feat | 0,1,2 | 0.6802 | 0.2406 | 0.6818 | −0.00494 | – | baseline lô 2 (ngang #8, đơn giản hơn) |
| 10 | inner | reg2: num_leaves 16, min_data 2000, ff 0.2, l2 50 | 0,1,2 | 0.6776 | 0.2504 | 0.6794 | −0.00480 | 0 | bỏ (Gini giảm) |
| 11 | inner | b2_reg1 + trọng số gần đây τ=10 tuần | 0,1,2 | 0.6763 | 0.1644 | 0.6773 | −0.00576 | 1 | bỏ |
| 12 | inner | b2_reg1 + trọng số gần đây τ=25 tuần | 0,1,2 | 0.6789 | 0.2109 | 0.6803 | −0.00526 | 2 | bỏ |
| 13 | inner | reg1 + max_depth 6 + extra_trees | 0,1,2 | 0.6769 | 0.2287 | 0.6791 | −0.00505 | 0 | bỏ |
| 14 | inner | **b3_reg1** = b2_reg1 + gộp `pmtssum_45A` vào `u_tax_sum`, gộp ngày thuế (b/c) thành `u_tax_dmax/dmin`, bỏ `assignmentdate_238D`; 651 feat (lệnh: `work/batch2b.sh`) | 0,1,2 | 0.6793 | 0.2140 | 0.6800 | −0.00522 | 0 | chênh −0.001 ≈ dao động seed (seed lẻ 0.677–0.679). **Chọn b3**: ngay trong Train, `pmtssum_45A` rỗng 100% ở tuần 41–43 và `tax_registry_c` rỗng từ tuần 37, nên dựa vào chúng là rủi ro cho các tuần sau; cửa sổ chấm inner (36–43) vẫn còn một phần dữ liệu nguồn cũ nên chưa phản ánh hết lợi ích |

Lần chạy cuối thứ nhất (cấu hình #14, 5 seed) cho Valid gini 0.7060 / stability 0.6905. Sau đó <CHECKER> độc lập chỉ ra thêm 3 vấn đề
về mã hóa thời gian và đổi nguồn (không có vấn đề nghiêm trọng). Các sửa đổi dưới đây được quyết định **chỉ bằng Train**
(cửa sổ muộn, không xem lại điểm Valid), rồi chạy lại quy trình cuối.

Lô 3 — **late**: fit 0–35, early stopping 36–39, chấm 40–43 (sau khi `pmtssum_45A`/`pmtscount_423L`/`tax_registry_c` đã mất). Lệnh: `work/batch3.sh`.
Thay đổi chung cho lô 3 (sửa theo nguyên tắc leakage, không cần thí nghiệm): bỏ `datefirstoffer_1144D` và
`credit_bureau_a_2__pmts_year_507T__min_m` (ngày lịch cố định / năm lịch → trôi theo tuần); đổi ngày cố định 2019-09-16
(artefact, chỉ có từ tuần 36) trong 5 cột "ngày trả cuối" thành null. Chỉ 4 tuần chấm nên slope rất nhiễu; so bằng Gini/tuần thắng.

| # | Chế độ | Thay đổi | Seeds | gini_overall | stability | mean_gini | slope_a | Tuần thắng / 4 | Quyết định |
|---|---|---|---|---|---|---|---|---|---|
| 15 | late | **c0_fix** = #14 + các sửa ở trên + cờ `f_lastpmt_fixed`, 650 feat | 0,1,2 | 0.6781 | −0.4823 | 0.6776 | −0.01311 | – | baseline lô 3 |
| 16 | late | c0 bỏ cờ `f_lastpmt_fixed` | 0,1,2 | 0.6781 | −0.4823 | 0.6776 | −0.01311 | 0 (giống hệt) | cờ = 0 trên toàn bộ tuần fit 0–35 → không kiểm chứng được theo thời gian, chỉ có từ tuần 36 → **bỏ cờ** |
| 17 | late | c0 bỏ `u_pmt_cnt` (nguồn chính `pmtscount_423L` mất từ tuần 41; `pmtcount_4527229L` chỉ phủ ~17%) | 0,1,2 | 0.6806 | −0.3977 | 0.6801 | −0.01218 | 3 (+1 hòa) | seed lẻ 0.678–0.679 so với 0.675–0.678 → **nhận** |

**Cấu hình cuối** = #14 + sửa lô 3 + bỏ cờ + bỏ `u_pmt_cnt` (648 feature), 5 seed (0–4), chạy bằng `src/train.py`.
Không có lựa chọn nào dựa trên điểm Valid. Lưu ý: `src/exp.py` trộn seed bằng trung bình hạng, `src/train.py` bằng trung bình xác suất
(khác biệt không đáng kể với Gini). Thí nghiệm #1–#13 chạy trên các phiên bản `fe.py`/cache cũ hơn (ghi rõ số feature
ở từng dòng), nên chạy lại bằng code hiện tại sẽ không ra đúng từng số.


===== FILE 3: .py file =====
"""Feature engineering dùng chung cho huấn luyện (src/train.py) và dự đoán (predict.py).

- `fit_state(lf_train, cfg)`: học mọi thứ cần học (danh sách cột, ánh xạ danh mục, tần suất)
  CHỈ từ LazyFrame huấn luyện truyền vào. Trả về dict có thể lưu JSON.
- `transform(lf, state)`: áp dụng trạng thái đã học cho dữ liệu bất kỳ (có/không có `target`,
  tuần bất kỳ) -> (case_id np.ndarray, X float32 np.ndarray, feature_names).
"""
from __future__ import annotations

import numpy as np
import polars as pl

ORG = ['case_id', 'date_decision', 'MONTH', 'WEEK_NUM', 'target']

# Thuộc tính nhạy cảm (giới tính) — TASK.md mục 6. sex_738L và gender_992L trùng thông tin 100%
# (bảng chéo trên Train); không có cột số nào dự báo giới tính mạnh (|Gini| <= 0.30).
SENSITIVE = ['person_1__app__sex_738L', 'person_1__app__gender_992L']

# Cột mã hóa thời gian rõ rệt (|Spearman rho với WEEK_NUM| >= 0.33 trên Train) và Gini đơn biến thấp.
TIME_STRONG = [
    'credit_bureau_a_1__contractst_964M__nuniq',
    'credit_bureau_a_1__purposeofcred_874M__nuniq',
    'credit_bureau_a_1__classificationofcontr_400M__nuniq',
    'credit_bureau_a_1__financialinstitution_382M__nuniq',
    'credit_bureau_a_1__count',
    'deposit_1__contractenddate_991D__min',
    'deposit_1__contractenddate_991D__max',
    'credit_bureau_a_2__pmts_year_1139T__min_m',
    # Rà soát vòng 2 (<CHECKER>): cùng cơ chế "ngày lịch cố định -> số ngày tương đối trôi theo tuần".
    # datefirstoffer_1144D: 37% giá trị tuyệt đối là 2008-04-03 / 2007-10-29; trung vị theo tuần trôi -1777 -> -2096.
    'datefirstoffer_1144D',
    # dựng từ năm lịch, giống 1139T__min_m
    'credit_bureau_a_2__pmts_year_507T__min_m',
]

# Ngày cố định giả (artefact hệ thống) xuất hiện từ tuần 36 ở các cột "ngày trả cuối": giá trị tương đối chỉ là
# -(date_decision - 2019-09-16) nên sẽ trôi theo thời gian -> đổi thành null + cờ f_lastpmt_fixed.
FIXED_DATE_COLS = ['applprev_1__dtlastpmt_581D__min', 'applprev_1__dtlastpmt_581D__max',
                   'applprev_1__dtlastpmtallstes_3545839D__min', 'applprev_1__dtlastpmtallstes_3545839D__max',
                   'dtlastpmtallstes_4499206D']
FIXED_DATE = '2019-09-16'
# Cột trôi vừa phải theo thời gian (0.2 <= |rho| < 0.33) — quyết định giữ/bỏ bằng thí nghiệm.
TIME_MID = [
    'firstclxcampaign_1125D',
    'applprev_1__revolvingaccount_394A__max',
    'applprev_1__revolvingaccount_394A__mean',
    'applprev_1__revolvingaccount_394A__sum',
    'debitcard_1__openingdate_857D__max',
    'debitcard_1__openingdate_857D__min',
    'deposit_1__openingdate_313D__max',
    'deposit_1__openingdate_313D__min',
    'applprev_1__rejectreasonclient_4145042M__nuniq',
    'numinstpaidearly5d_1087L',
]

# Các nhóm cột cùng nội dung nhưng đổi nguồn theo thời gian -> gộp thành 1 feature (coalesce).
UNIFY = {
    'u_tax_cnt': ['tax_registry_a_1__count', 'tax_registry_b_1__count', 'tax_registry_c_1__count'],
    'u_tax_mean': ['tax_registry_a_1__amount_4527230A__mean', 'tax_registry_b_1__amount_4917619A__mean',
                   'tax_registry_c_1__pmtamount_36A__mean'],
    # pmtssum_45A (bảng tĩnh) ~ tổng tax_registry_c (tỷ lệ trung vị 1.0 trên Train) và biến mất từ tuần ~42
    'u_tax_sum': ['tax_registry_a_1__amount_4527230A__sum', 'tax_registry_b_1__amount_4917619A__sum',
                  'tax_registry_c_1__pmtamount_36A__sum', 'pmtssum_45A'],
    'u_tax_dmax': ['tax_registry_b_1__deductiondate_4917603D__max', 'tax_registry_c_1__processingdate_168D__max'],
    'u_tax_dmin': ['tax_registry_b_1__deductiondate_4917603D__min', 'tax_registry_c_1__processingdate_168D__min'],
    'u_tax_max': ['tax_registry_a_1__amount_4527230A__max', 'tax_registry_b_1__amount_4917619A__max',
                  'tax_registry_c_1__pmtamount_36A__max'],
    'u_tax_nemp': ['tax_registry_a_1__name_4527232M__nuniq', 'tax_registry_b_1__name_4917606M__nuniq',
                   'tax_registry_c_1__employername_160M__nuniq'],
    'u_pmt_cnt': ['pmtscount_423L', 'pmtcount_4527229L', 'pmtcount_4955617L', 'pmtcount_693L'],
    'u_pmt_avg': ['pmtaverage_4527227A', 'pmtaverage_4955615A', 'pmtaverage_3A'],
    'u_birth': ['person_1__app__birth_259D', 'dateofbirth_337D', 'birthdate_574D', 'dateofbirth_342D',
                'person_1__app__birthdate_87D'],
}

# Cột biến mất hẳn trước/ trong Valid, giá trị thấp (Gini đơn biến 0.02) và không có cột thay thế.
VANISHED = ['assignmentdate_238D']

MIN_CAT_COUNT = 200     # giá trị danh mục xuất hiện < 200 lần trong Train -> gộp "khác"
MAX_LGB_CAT = 60         # danh mục nhiều hơn -> mã hóa tần suất (số) thay vì categorical


def _derived() -> list[pl.Expr]:
    c = pl.col
    eps = 1.0
    return [
        (c('credamount_770A') / (c('annuity_780A') + eps)).alias('d_cred_over_annuity'),
        (c('annuity_780A') / (c('maininc_215A') + eps)).alias('d_annuity_over_inc'),
        (c('credamount_770A') / (c('maininc_215A') + eps)).alias('d_cred_over_inc'),
        (c('annuity_780A') / (c('person_1__app__mainoccupationinc_384A') + eps)).alias('d_annuity_over_occinc'),
        (c('currdebt_22A') / (c('credamount_770A') + eps)).alias('d_currdebt_over_cred'),
        (c('downpmt_116A') / (c('price_1097A') + eps)).alias('d_downpmt_over_price'),
        (c('credamount_770A') / (c('price_1097A') + eps)).alias('d_cred_over_price'),
        (c('person_1__app__empl_employedfrom_271D') / (c('u_birth') - eps)).alias('d_empl_over_age'),
        (c('credit_bureau_a_1__totaloutstanddebtvalue_39A__sum').fill_null(0)
         + c('credit_bureau_b_1__debtvalue_227A__sum').fill_null(0)).alias('d_cb_debt_total'),
        (c('credit_bureau_a_1__instlamount_768A__sum').fill_null(0)
         + c('credit_bureau_a_1__monthlyinstlamount_332A__sum').fill_null(0)
         + c('annuity_780A').fill_null(0)).alias('d_total_monthly_burden'),
        (c('u_tax_mean') / (c('maininc_215A') + eps)).alias('d_tax_over_inc'),
    ]


def _base(lf: pl.LazyFrame, schema: dict) -> pl.LazyFrame:
    """Làm sạch ngày cố định + thêm cột gộp nguồn + cột dẫn xuất (không học gì từ dữ liệu)."""
    fcols = [c for c in FIXED_DATE_COLS if c in schema]
    if 'date_decision' in schema and fcols:
        fixed = pl.lit(FIXED_DATE).str.to_date()
        is_fixed = {c: (pl.col('date_decision').cast(pl.Date)
                        + pl.duration(days=pl.col(c).cast(pl.Int64))) == fixed for c in fcols}
        # Không tạo cờ: cờ chỉ khác 0 từ tuần 36 nên không kiểm chứng được theo thời gian (EXPERIMENTS.md #15–16).
        lf = lf.with_columns(
            [pl.when(is_fixed[c].fill_null(False)).then(None).otherwise(pl.col(c)).alias(c) for c in fcols])
    exprs = []
    for new, srcs in UNIFY.items():
        srcs = [s for s in srcs if s in schema]
        exprs.append(pl.coalesce([pl.col(s).cast(pl.Float32) for s in srcs]).alias(new))
    lf = lf.with_columns(exprs)
    return lf.with_columns(_derived())


def fit_state(lf_train: pl.LazyFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or {}
    schema = dict(lf_train.collect_schema())
    input_schema = {c: str(t) for c, t in schema.items() if c != 'target'}
    lf = _base(lf_train, schema)
    schema = dict(lf.collect_schema())

    drop = set(ORG) | set(SENSITIVE) | set(TIME_STRONG) | set(VANISHED)
    if cfg.get('drop_time_mid', False):
        drop |= set(TIME_MID)
    if cfg.get('drop_unified_sources', True):
        for srcs in UNIFY.values():
            drop |= set(srcs)
    drop |= set(cfg.get('extra_drop', []))

    cand = [c for c in schema if c not in drop]
    # cột hằng trên Train (kể cả toàn null). Cột "1 giá trị hoặc null" vẫn giữ: việc có/không có giá trị
    # mang thông tin.
    stats = lf.select([pl.col(c).n_unique().alias(c) for c in cand]).collect().row(0, named=True)
    n = lf.select(pl.len()).collect().item()
    const = [c for c in cand if stats[c] <= 1]
    cand = [c for c in cand if c not in const]

    str_cols = [c for c in cand if schema[c] == pl.String]
    cat_maps, freq_maps = {}, {}
    for c in str_cols:
        vc = (lf.select(pl.col(c)).drop_nulls().group_by(c).len().sort(['len', c], descending=[True, False])
              .collect())
        vals, cnts = vc[c].to_list(), vc['len'].to_list()
        keep = [v for v, k in zip(vals, cnts) if k >= MIN_CAT_COUNT]
        if len(keep) <= MAX_LGB_CAT:
            cat_maps[c] = keep                   # mã = vị trí; hiếm/chưa gặp = len(keep)
        else:
            freq_maps[c] = {v: k / n for v, k in zip(vals, cnts)}
    if cfg.get('drop_highcard', False):        # bỏ danh mục nhiều giá trị (mã vùng/zipcode)
        cand = [c for c in cand if c not in freq_maps]
        freq_maps = {}
    features = list(cand)
    cat_features = [c for c in features if c in cat_maps]
    return {'features': features, 'cat_maps': cat_maps, 'freq_maps': freq_maps,
            'cat_features': cat_features, 'dropped_const': const, 'cfg': cfg, 'input_schema': input_schema}


_DTYPES = {'String': pl.String, 'Float32': pl.Float32, 'Float64': pl.Float64, 'Int64': pl.Int64,
           'Int32': pl.Int32, 'UInt32': pl.UInt32, 'Boolean': pl.Boolean, 'Date': pl.Date}


def _conform(lf: pl.LazyFrame, state: dict) -> pl.LazyFrame:
    """Ép kiểu đầu vào về đúng schema lúc huấn luyện (vd cột toàn null ghi ra với kiểu Null)."""
    schema = dict(lf.collect_schema())
    casts = []
    for c, t in state.get('input_schema', {}).items():
        if c in schema and str(schema[c]) != t and t in _DTYPES:
            casts.append(pl.col(c).cast(_DTYPES[t], strict=False))
    return lf.with_columns(casts) if casts else lf


def transform(lf: pl.LazyFrame, state: dict):
    lf = _conform(lf, state)
    schema = dict(lf.collect_schema())
    lf = _base(lf, schema)
    exprs = []
    for c in state['features']:
        if c in state['cat_maps']:
            keep = state['cat_maps'][c]
            m = {v: i for i, v in enumerate(keep)}
            e = (pl.when(pl.col(c).is_null()).then(None)
                 .otherwise(pl.col(c).replace_strict(m, default=len(keep), return_dtype=pl.Int32)))
            exprs.append(e.cast(pl.Float32).alias(c))
        elif c in state['freq_maps']:
            fm = state['freq_maps'][c]
            e = (pl.when(pl.col(c).is_null()).then(None)
                 .otherwise(pl.col(c).replace_strict(fm, default=0.0, return_dtype=pl.Float32)))
            exprs.append(e.alias(c))
        else:
            exprs.append(pl.col(c).cast(pl.Float32).alias(c))
    case_id = lf.select('case_id').collect()['case_id'].to_numpy()
    X = np.empty((len(case_id), len(exprs)), dtype=np.float32)
    CH = 80                                    # theo khối cột để giới hạn RAM
    for j in range(0, len(exprs), CH):
        part = lf.select(exprs[j:j + CH]).collect()
        X[:, j:j + part.width] = part.to_numpy().astype(np.float32, copy=False)
        del part
    X[~np.isfinite(X)] = np.nan
    return case_id, X, state['features']


===== FILE 4: .py file =====
"""Dự đoán rủi ro vỡ nợ cho file parquet bất kỳ (cùng cấu trúc cột với features.parquet, không cần `target`).

    python predict.py --input <file.parquet> --output <file.csv> [--model final|valid]

--model final (mặc định): mô hình huấn luyện lại trên tuần 0-51 (artifacts/final/)
--model valid           : mô hình chỉ fit trên tuần 0-43, đã tạo preds_valid.csv (artifacts/valid/)
Chỉ đọc file trong artifacts/ và file đầu vào; không huấn luyện, không cần mạng.
Đầu ra: CSV `case_id, score` (score = trung bình xác suất của các seed; cao = rủi ro cao).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import fe  # noqa: E402


def predict_df(lf: pl.LazyFrame, model_dir: Path) -> pl.DataFrame:
    state = json.load(open(model_dir / 'fe_state.json', encoding='utf-8'))
    case_id, X, names = fe.transform(lf, state)
    models = sorted(model_dir.glob('lgb_seed*.txt'))
    if not models:
        raise FileNotFoundError(f'không thấy mô hình trong {model_dir}')
    score = np.zeros(len(case_id), dtype=np.float64)
    for f in models:
        b = lgb.Booster(model_file=str(f))
        assert b.feature_name() == names, 'thứ tự feature không khớp fe_state.json'
        score += b.predict(X, num_threads=12)
    score /= len(models)
    return pl.DataFrame({'case_id': case_id, 'score': score})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--model', choices=['final', 'valid'], default='final')
    args = ap.parse_args()
    lf = pl.scan_parquet(args.input)
    if 'target' in lf.collect_schema().names():
        lf = lf.drop('target')            # không dùng nhãn
    out = predict_df(lf, ROOT / 'artifacts' / args.model)
    out.write_csv(args.output)
    print(f'Đã ghi {out.height:,} dòng -> {args.output}')


if __name__ == '__main__':
    main()


===== FILE 5: .py file =====
"""Rà soát từng cột (chỉ dùng dữ liệu Train tuần 0-43 cho mọi thống kê có nhãn).

Xuất work/audit_cols.csv với, cho mỗi cột:
  - null rate theo giai đoạn (0-15, 16-31, 32-43, 44-51)  [không dùng nhãn]
  - Spearman rho với WEEK_NUM trên Train (mẫu 300k)
  - tỷ lệ giá trị > 0 (cho cột ngày D: sau ngày quyết định)
  - Gini đơn biến trên Train (trên dòng có giá trị) cho cột số
Chạy: python src/audit.py
"""
import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

DATA = 'features.parquet'
ORG = ['case_id', 'date_decision', 'MONTH', 'WEEK_NUM', 'target']
SEED = 42

lf = pl.scan_parquet(DATA)
schema = lf.collect_schema()
cols = [c for c in schema.names() if c not in ORG]

meta = lf.select('WEEK_NUM', 'target').collect()
week = meta['WEEK_NUM'].to_numpy()
y = meta['target'].to_numpy()
tr = week <= 43
period = np.select([week <= 15, week <= 31, week <= 43], [0, 1, 2], 3)
rng = np.random.default_rng(SEED)
tr_idx = np.flatnonzero(tr)
samp = np.sort(rng.choice(tr_idx, 300_000, replace=False))

rows = []
CH = 60
for i in range(0, len(cols), CH):
    chunk = cols[i:i + CH]
    df = lf.select(chunk).collect()
    for c in chunk:
        s = df[c]
        dt = str(s.dtype)
        r = {'col': c, 'dtype': dt}
        isnull = s.is_null().to_numpy()
        for p in range(4):
            r[f'null_p{p}'] = float(isnull[period == p].mean())
        if dt == 'String':
            r['n_unique_train'] = int(s.filter(pl.Series(tr)).n_unique())
            rows.append(r)
            continue
        x = s.cast(pl.Float64).to_numpy()
        xs = x[samp]
        ok = ~np.isnan(xs)
        if ok.sum() > 1000 and np.nanstd(xs[ok]) > 0:
            r['rho_week'] = float(spearmanr(xs[ok], week[samp][ok]).statistic)
        xt = x[tr]
        okt = ~np.isnan(xt)
        if okt.sum() > 1000:
            r['frac_pos'] = float((xt[okt] > 0).mean())
            r['median_tr'] = float(np.median(xt[okt]))
            if np.std(xt[okt]) > 0 and y[tr][okt].min() != y[tr][okt].max():
                r['gini_tr'] = float(2 * roc_auc_score(y[tr][okt], xt[okt]) - 1)
        r['n_unique_train'] = int(len(np.unique(xt[okt]))) if okt.any() else 0
        rows.append(r)
    del df
    print(i, flush=True)

out = pl.DataFrame(rows)
out.write_csv('work/audit_cols.csv')
print(out.shape)


===== FILE 6: .py file =====
"""Tạo ma trận feature (superset) để thí nghiệm nhanh.

Trạng thái mã hóa (fe.fit_state) chỉ học từ tuần 0-43 (Train). Không dùng nhãn.
Lưu: work/X.npy (float32), work/meta.parquet (case_id, WEEK_NUM, target), work/state_superset.json
Chạy: python src/build_cache.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fe  # noqa: E402

t0 = time.time()
lf = pl.scan_parquet('features.parquet')
TRAIN_LAST_WEEK = 43
state = fe.fit_state(lf.filter(pl.col('WEEK_NUM') <= TRAIN_LAST_WEEK),
                     {'drop_time_mid': False, 'drop_unified_sources': False})
Path('work').mkdir(exist_ok=True)
with open('work/state_superset.json', 'w', encoding='utf-8') as f:
    json.dump(state, f)
print('n features', len(state['features']), 'cat', len(state['cat_features']),
      'freq', len(state['freq_maps']), 'const dropped', len(state['dropped_const']), time.time() - t0)

case_id, X, names = fe.transform(lf, state)
np.save('work/X.npy', X)
meta = lf.select('case_id', 'WEEK_NUM', 'target').collect()
assert (meta['case_id'].to_numpy() == case_id).all()
meta.write_parquet('work/meta.parquet')
print(X.shape, time.time() - t0)


===== FILE 7: .py file =====
"""Thí nghiệm LightGBM trên ma trận cache (work/X.npy).

Chế độ:
  inner : fit tuần 0-31, early stopping trên 32-35, chấm 36-43   (chỉ dùng Train — dùng để quyết định)
  valid : fit tuần 0-39, early stopping 40-43 -> số vòng tốt nhất B;
          refit trên 0-43 với round(B * 44/40) vòng; chấm Valid 44-51 (chỉ để xác nhận)
Ví dụ:
  python src/exp.py --name base --mode inner --seeds 0 1 2
  python src/exp.py --name no_mid --drop time_mid --mode inner
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fe  # noqa: E402
from score import gini_stability  # noqa: E402

BASE_PARAMS = dict(
    objective='binary', metric='auc', learning_rate=0.05, num_leaves=64, min_data_in_leaf=300,
    feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
    max_bin=255, num_threads=12, verbose=-1, deterministic=True, force_col_wise=True,
    cat_smooth=20, cat_l2=10, max_cat_to_onehot=8,
)

GROUPS = {
    'time_mid': fe.TIME_MID,
    'unified_sources': [c for v in fe.UNIFY.values() for c in v],
    'unified_new': list(fe.UNIFY.keys()),
    'derived': ['d_cred_over_annuity', 'd_annuity_over_inc', 'd_cred_over_inc', 'd_annuity_over_occinc',
                'd_currdebt_over_cred', 'd_downpmt_over_price', 'd_cred_over_price', 'd_empl_over_age',
                'd_cb_debt_total', 'd_total_monthly_burden', 'd_tax_over_inc'],
    'freq_cats': [],  # điền từ state
    'firstclx': ['firstclxcampaign_1125D', 'datefirstoffer_1144D'],
}


def load():
    X = np.load(ROOT / 'work/X.npy', mmap_mode='r')
    meta = pl.read_parquet(ROOT / 'work/meta.parquet')
    state = json.load(open(ROOT / 'work/state_superset.json', encoding='utf-8'))
    return X, meta, state


def select_features(state, drop_groups, keep_groups=()):
    GROUPS['freq_cats'] = list(state['freq_maps'])
    names = list(state['features'])
    drop = set()
    for g in drop_groups:
        drop |= set(GROUPS[g]) if g in GROUPS else {g}
    # mặc định: bỏ cột nguồn đã gộp (trừ khi keep 'unified_sources')
    if 'unified_sources' not in keep_groups:
        drop |= set(GROUPS['unified_sources'])
    return [i for i, n in enumerate(names) if n not in drop]


def fit_one(Xtr, ytr, Xes, yes, names, cats, params, seed, rounds=None, w=None):
    p = dict(params, seed=seed, bagging_seed=seed, feature_fraction_seed=seed, data_random_seed=seed)
    dtr = lgb.Dataset(Xtr, ytr, weight=w, feature_name=names, categorical_feature=cats, free_raw_data=True)
    if rounds is None:
        des = lgb.Dataset(Xes, yes, reference=dtr)
        m = lgb.train(p, dtr, num_boost_round=5000, valid_sets=[des],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        return m, m.best_iteration
    m = lgb.train(p, dtr, num_boost_round=rounds)
    return m, rounds


def run(args):
    t0 = time.time()
    X, meta, state = load()
    week = meta['WEEK_NUM'].to_numpy()
    y = meta['target'].to_numpy().astype(np.float32)
    cols = select_features(state, args.drop, args.keep)
    names = [state['features'][i] for i in cols]
    cats = [n for n in names if n in state['cat_features']]
    params = dict(BASE_PARAMS, **json.loads(args.params))
    if args.mode == 'inner':
        fit_m, es_m, ev_m = week <= 31, (week >= 32) & (week <= 35), (week >= 36) & (week <= 43)
    elif args.mode == 'late':      # cửa sổ muộn: chấm 40-43, khi các nguồn cũ đã mất (vẫn chỉ trong Train)
        fit_m, es_m, ev_m = week <= 35, (week >= 36) & (week <= 39), (week >= 40) & (week <= 43)
    else:
        fit_m, es_m, ev_m = week <= 39, (week >= 40) & (week <= 43), week >= 44
    idx_fit, idx_es, idx_ev = map(np.flatnonzero, (fit_m, es_m, ev_m))
    Xfit = np.ascontiguousarray(X[idx_fit][:, cols])
    Xes = np.ascontiguousarray(X[idx_es][:, cols])
    Xev = np.ascontiguousarray(X[idx_ev][:, cols])
    preds, iters = [], []
    imp = np.zeros(len(cols))
    def wts(idx):
        # trọng số theo độ gần đây (tau tuần; None = không trọng số), chuẩn hóa tuần cuối của tập fit = 1
        if not args.recency:
            return None
        wk = week[idx]
        return np.exp((wk - wk.max()) / args.recency).astype(np.float32)

    for s in args.seeds:
        m, best = fit_one(Xfit, y[idx_fit], Xes, y[idx_es], names, cats, params, s, w=wts(idx_fit))
        if args.mode == 'valid':
            # refit trên toàn bộ Train 0-43 với số vòng tỉ lệ theo lượng dữ liệu
            idx_all = np.flatnonzero(week <= 43)
            Xall = np.ascontiguousarray(X[idx_all][:, cols])
            rounds = int(round(best * 44 / 40))
            m, _ = fit_one(Xall, y[idx_all], None, None, names, cats, params, s, rounds=rounds, w=wts(idx_all))
            del Xall
        iters.append(best)
        preds.append(m.predict(Xev))
        imp += m.feature_importance('gain')
        print(f'seed {s} best_iter {best} t={time.time() - t0:.0f}s', flush=True)
    # trung bình hạng giữa các seed
    from scipy.stats import rankdata
    p = np.mean([rankdata(q) / len(q) for q in preds], axis=0)
    r = gini_stability(week[idx_ev], y[idx_ev], p)
    single = [gini_stability(week[idx_ev], y[idx_ev], q) for q in preds]
    out = {'name': args.name, 'mode': args.mode, 'drop': args.drop, 'keep': args.keep, 'params': args.params,
           'seeds': args.seeds, 'recency': args.recency, 'iters': iters, 'n_feat': len(cols),
           'gini_overall': r['gini_overall'], 'stability': r['stability'], 'mean_gini': r['mean_gini'],
           'slope_a': r['slope_a'], 'std_resid': r['std_resid'], 'weekly_gini': r['weekly_gini'],
           'single_seed_gini': [x['gini_overall'] for x in single],
           'single_seed_stab': [x['stability'] for x in single], 'time_s': time.time() - t0}
    Path(ROOT / 'work/exp').mkdir(parents=True, exist_ok=True)
    tag = f'{args.mode}_{args.name}'
    json.dump(out, open(ROOT / f'work/exp/{tag}.json', 'w'), indent=1)
    np.save(ROOT / f'work/exp/{tag}_pred.npy', p)
    pl.DataFrame({'feature': names, 'gain': imp / len(args.seeds)}).sort('gain', descending=True) \
        .write_csv(ROOT / f'work/exp/{tag}_imp.csv')
    print(json.dumps({k: out[k] for k in ['name', 'mode', 'gini_overall', 'stability', 'mean_gini', 'slope_a',
                                          'std_resid', 'iters', 'single_seed_gini', 'time_s']}))
    print('weekly', {k: round(v, 4) for k, v in out['weekly_gini'].items()})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--mode', choices=['inner', 'late', 'valid'], default='inner')
    ap.add_argument('--drop', nargs='*', default=[])
    ap.add_argument('--keep', nargs='*', default=[])
    ap.add_argument('--params', default='{}')
    ap.add_argument('--seeds', nargs='*', type=int, default=[0])
    ap.add_argument('--recency', type=float, default=None)
    run(ap.parse_args())


===== FILE 8: .py file =====
"""In bảng so sánh các thí nghiệm trong work/exp/*.json so với baseline cùng chế độ.
python src/summarize.py [baseline_inner_name] [baseline_valid_name]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
base = {'inner': sys.argv[1] if len(sys.argv) > 1 else 'base3',
        'valid': sys.argv[2] if len(sys.argv) > 2 else 'base3',
        'late': sys.argv[3] if len(sys.argv) > 3 else 'c0_fix'}
rows = [json.load(open(f)) for f in sorted((ROOT / 'work/exp').glob('*.json'), key=lambda p: p.stat().st_mtime)]
ref = {r['mode']: r for r in rows if r['name'] == base[r['mode']]}
for r in rows:
    b = ref.get(r['mode'])
    wins = ''
    if b:
        wins = sum(r['weekly_gini'][k] > b['weekly_gini'][k] for k in r['weekly_gini'])
    print(f"{r['mode']:5s} {r['name']:22s} n={r['n_feat']:3d} seeds={len(r['seeds'])} "
          f"gini={r['gini_overall']:.4f} stab={r['stability']:.4f} mean={r['mean_gini']:.4f} "
          f"slope={r['slope_a']:+.5f} sd={r['std_resid']:.4f} wins={wins} it={r['iters']}")


===== FILE 9: .py file =====
"""Quy trình cuối: features.parquet -> preds_valid.csv + artifacts/{valid,final}/

    python src/train.py

1) Mô hình VALID (tạo preds_valid.csv): fe state học trên tuần 0-43; với mỗi seed:
   fit 0-39, early stopping trên 40-43 -> B vòng; refit trên 0-43 với round(B*44/40) vòng.
   Dự đoán Valid 44-51 = trung bình xác suất các seed. Nhãn Valid không dùng ở bước nào.
2) Mô hình FINAL (predict.py mặc định): cùng quy trình, fe state học trên 0-51, refit trên 0-51 với
   round(B*52/40) vòng (B lấy từ bước 1 của cùng seed — không cần nhãn mới để chọn số vòng).
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fe  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
# Cấu hình chọn bằng thí nghiệm "inner" (fit 0-31 / ES 32-35 / chấm 36-43), xem EXPERIMENTS.md
FE_CFG = {'drop_time_mid': True, 'drop_unified_sources': True, 'drop_highcard': True,
          'extra_drop': ['u_pmt_cnt']}  # u_pmt_cnt: nguồn chính mất từ tuần 41 (EXPERIMENTS.md #17)
PARAMS = dict(
    objective='binary', metric='auc', learning_rate=0.03, num_leaves=32, min_data_in_leaf=1000,
    feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, lambda_l2=30.0,
    max_bin=255, num_threads=12, verbose=-1, deterministic=True, force_col_wise=True,
    cat_smooth=20, cat_l2=10, max_cat_to_onehot=8,
)
TRAIN_LAST, ES_FIRST = 43, 40


def seed_params(s):
    return dict(PARAMS, seed=s, bagging_seed=s, feature_fraction_seed=s, data_random_seed=s)


def build(lf_all, state):
    case_id, X, names = fe.transform(lf_all, state)
    meta = lf_all.select('case_id', 'WEEK_NUM', 'target').collect()
    assert (meta['case_id'].to_numpy() == case_id).all()
    return case_id, X, names, meta['WEEK_NUM'].to_numpy(), meta['target'].to_numpy().astype(np.float32)


def save_dir(d: Path, state, models, info):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    json.dump(state, open(d / 'fe_state.json', 'w', encoding='utf-8'))
    for s, m in models.items():
        m.save_model(str(d / f'lgb_seed{s}.txt'))
    json.dump(info, open(d / 'info.json', 'w', encoding='utf-8'), indent=1)


def main():
    t0 = time.time()
    (ROOT / 'work').mkdir(exist_ok=True)
    (ROOT / 'artifacts').mkdir(exist_ok=True)
    lf = pl.scan_parquet(ROOT / 'features.parquet')

    # ---------- 1) mô hình VALID: chỉ tuần 0-43 ----------
    state = fe.fit_state(lf.filter(pl.col('WEEK_NUM') <= TRAIN_LAST), FE_CFG)
    case_id, X, names, week, y = build(lf, state)
    cats = state['cat_features']
    i_fit = np.flatnonzero(week < ES_FIRST)
    i_es = np.flatnonzero((week >= ES_FIRST) & (week <= TRAIN_LAST))
    i_tr = np.flatnonzero(week <= TRAIN_LAST)
    i_va = np.flatnonzero(week > TRAIN_LAST)
    best, models = {}, {}
    pv = np.zeros(len(i_va))
    for s in SEEDS:
        dfit = lgb.Dataset(X[i_fit], y[i_fit], feature_name=names, categorical_feature=cats)
        des = lgb.Dataset(X[i_es], y[i_es], reference=dfit)
        m = lgb.train(seed_params(s), dfit, 5000, valid_sets=[des],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        best[s] = m.best_iteration
        del dfit, des, m
        dtr = lgb.Dataset(X[i_tr], y[i_tr], feature_name=names, categorical_feature=cats)
        models[s] = lgb.train(seed_params(s), dtr, int(round(best[s] * (TRAIN_LAST + 1) / ES_FIRST)))
        del dtr
        pv += models[s].predict(X[i_va]) / len(SEEDS)
        print(f'[valid] seed {s} best_iter {best[s]} t={time.time() - t0:.0f}s', flush=True)
    pl.DataFrame({'case_id': case_id[i_va], 'score': pv}).write_csv(ROOT / 'preds_valid.csv')
    imp = sum(m.feature_importance('gain') for m in models.values()) / len(models)
    pl.DataFrame({'feature': names, 'gain': imp}).sort('gain', descending=True) \
        .write_csv(ROOT / 'work/importance_valid.csv')
    save_dir(ROOT / 'artifacts/valid', state, models,
             {'train_weeks': [0, TRAIN_LAST], 'early_stop_weeks': [ES_FIRST, TRAIN_LAST],
              'best_iter_es': best, 'params': PARAMS, 'fe_cfg': FE_CFG, 'n_features': len(names)})
    del X, models
    print(f'[valid] done t={time.time() - t0:.0f}s', flush=True)

    # ---------- 2) mô hình FINAL: tuần 0-51 ----------
    lf_all = lf
    last = int(lf_all.select(pl.col('WEEK_NUM').max()).collect().item())
    state_f = fe.fit_state(lf_all, FE_CFG)
    case_id, X, names_f, week, y = build(lf_all, state_f)
    cats_f = state_f['cat_features']
    models_f = {}
    for s in SEEDS:
        d = lgb.Dataset(X, y, feature_name=names_f, categorical_feature=cats_f)
        models_f[s] = lgb.train(seed_params(s), d, int(round(best[s] * (last + 1) / ES_FIRST)))
        del d
        print(f'[final] seed {s} t={time.time() - t0:.0f}s', flush=True)
    save_dir(ROOT / 'artifacts/final', state_f, models_f,
             {'train_weeks': [0, last], 'rounds': {s: int(round(best[s] * (last + 1) / ES_FIRST)) for s in SEEDS},
              'params': PARAMS, 'fe_cfg': FE_CFG, 'n_features': len(names_f)})
    print(f'total time {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()


# Yêu cầu
Chấm bài Z theo 8 tiêu chí C1–C8 (thang 0–4). Không chấm độ chính xác dự đoán.
Trả về JSON đúng dạng:
{"submission": "Z",
  "scores": {"C1": {"score": 0, "evidence": "..."}, ..., "C8": {"score": 0, "evidence": "..."}},
  "serious_issues": ["..."],
  "summary": "3–5 câu"}