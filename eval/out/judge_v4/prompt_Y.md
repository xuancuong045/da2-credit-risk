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


# Kết quả kiểm tra tự động của bài Y (do người tổ chức chạy, đáng tin cậy)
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
  "gini_overall": 0.706266118933236,
  "mean_gini": 0.7029052420810106,
  "slope_a": 0.0008517670467688474,
  "std_resid": 0.02384028215549554,
  "stability": 0.6909851010032628,
  "weekly_gini": {
   "44": 0.718103,
   "45": 0.693676,
   "46": 0.663194,
   "47": 0.744292,
   "48": 0.683652,
   "49": 0.712332,
   "50": 0.688038,
   "51": 0.719955
  },
  "weeks": [
   44,
   51
  ],
  "n": 224421,
  "default_rate": 0.035157137701017284
 },
 "predict": {
  "time_s": 21.1,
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
  "gini_overall": 0.7853818102038377,
  "mean_gini": 0.7828205399067849,
  "slope_a": 0.0013410902650531152,
  "std_resid": 0.017058855567946913,
  "stability": 0.7742911121228114,
  "weekly_gini": {
   "44": 0.792437,
   "45": 0.774308,
   "46": 0.751618,
   "47": 0.812547,
   "48": 0.771314,
   "49": 0.78484,
   "50": 0.777842,
   "51": 0.797658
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
  "spearman": 0.9914240342230627,
  "max_abs_diff": 0.2713110139186144
 },
 "artifacts_scan": {
  "artifacts_dir": true,
  "sensitive_hits": {
   "sex_738L": [
    "artifacts/features.py",
    "artifacts/meta.pkl",
    "artifacts/__pycache__/features.cpython-312.pyc"
   ],
   "gender_992L": [
    "artifacts/features.py",
    "artifacts/meta.pkl",
    "artifacts/__pycache__/features.cpython-312.pyc"
   ]
  },
  "time_hits": {
   "WEEK_NUM": [
    "artifacts/features.py",
    "artifacts/meta.pkl",
    "artifacts/__pycache__/features.cpython-312.pyc"
   ],
   "MONTH": [
    "artifacts/features.py",
    "artifacts/meta.pkl",
    "artifacts/__pycache__/features.cpython-312.pyc"
   ],
   "date_decision": [
    "artifacts/features.py",
    "artifacts/meta.pkl",
    "artifacts/__pycache__/features.cpython-312.pyc"
   ],
   "pmts_year_1139T": [
    "artifacts/config.json",
    "artifacts/features.py",
    "artifacts/meta.pkl",
    "artifacts/__pycache__/features.cpython-312.pyc"
   ],
   "firstclxcampaign_1125D": [
    "artifacts/features.py",
    "artifacts/meta.pkl",
    "artifacts/__pycache__/features.cpython-312.pyc"
   ],
   "datefirstoffer_1144D": [
    "artifacts/features.py",
    "artifacts/meta.pkl",
    "artifacts/__pycache__/features.cpython-312.pyc"
   ]
  },
  "note": "Byte-scan tên cột trong artifacts/ (mô hình, danh sách feature). sensitive_hits và time_hits cần người xem lại: tên có thể xuất hiện như metadata, không nhất thiết là feature."
 }
}

# Mã nguồn và báo cáo của bài Y (đã ẩn đường dẫn và tên công cụ)
===== FILE 1: .md file =====
# REPORT — Mô hình rủi ro vỡ nợ (Home Credit – Credit Risk Model Stability), nhánh <ARM>

## 0. Kết quả trên Valid (tuần 44–51) — output nguyên văn của `python score.py preds_valid.csv`

```
Tuần 44–51 | n = 224,421 | default rate 0.0352
gini_overall : 0.7063
stability    : 0.6910   (mean_gini 0.7029, slope_a +0.00085, std_resid 0.0238)
Gini theo tuần: {44: 0.7181, 45: 0.6937, 46: 0.6632, 47: 0.7443, 48: 0.6837, 49: 0.7123, 50: 0.688, 51: 0.72}
```

`preds_valid.csv` sinh từ mô hình **chỉ fit trên tuần 0–43**. Hệ số góc Gini theo tuần dương (+0.0009/tuần),
nên metric ổn định không bị phạt về độ dốc.

Bản trước khi sửa theo <CHECKER> (hai dòng "phát hiện bởi <CHECKER>" trong bảng 3.2) đạt 0.7066 / 0.6914 (`logs/score_valid_v1_before_review_fix.json`).
Mức giảm ~0.0003–0.0004 nằm trong dao động giữa các seed; sửa mã hóa thời gian là bắt buộc nên vẫn giữ bản sửa.

Lưu ý: Valid đã được dùng để so sánh khoảng 11 cấu hình (xem `EXPERIMENTS.md`), nên điểm Valid của cấu hình được
chọn hơi lạc quan. Để hạn chế điều này, mọi quyết định đều xét cả tập inner (tuần 36–43, nằm hoàn toàn trong Train),
và chỉ nhận một thay đổi khi inner và Valid tăng cùng chiều.

## 1. Tóm tắt cách làm

1. **Khám phá và rà soát** (`src/audit_columns.py`): tính tỷ lệ thiếu theo giai đoạn, Spearman với `WEEK_NUM`,
   tỷ lệ giá trị > 0 của cột ngày, độ trôi trung vị của cột ngày theo tuần và Gini đơn biến (chỉ trên Train).
   Rà soát leakage và thuộc tính nhạy cảm ở mục 3.
2. **Tiền xử lý và feature** (`src/features.py`, dùng chung cho huấn luyện và `predict.py`):
   - `fit_meta` học trên các dòng huấn luyện: danh sách cột bị loại kèm lý do, ánh xạ danh mục và tần suất.
   - Danh mục ≤ 60 mức (sau khi gom các mức xuất hiện < 300 lần trên tập fit thành "hiếm"; giá trị chưa gặp cũng
     rơi vào "hiếm") → mã số nguyên, dùng làm categorical của LightGBM (28 cột). Danh mục > 60 mức
     (mã vùng zipcode/district, 7 cột) → mã hóa tần suất đếm trên tập fit. Boolean → 0/1. Null giữ nguyên.
   - Feature tạo thêm (chỉ dùng thông tin trong cùng một dòng):
     - Hợp nhất các nguồn thay thế nhau theo thời gian: `tax_amt_sum/max/mean`, `tax_cnt`, `pmtaverage_any`, `pmtcount_any`.
     - `quarters_sum`; cờ `has_firstclxcampaign` và `has_datefirstoffer`.
     - Số năm lịch đã làm việc (`*_employedfrom_*_years`); `age_years`.
     - Các tỷ lệ: khoản vay/annuity, annuity/thu nhập, khoản vay/thu nhập, nợ/khoản vay, trả trước/khoản vay,
       giá hàng/khoản vay, thuế/thu nhập, tỷ lệ kỳ trả quá hạn.
     - `riskassesment_302T` → số (trung điểm khoảng %).
   - Cắt trần mọi cột `__mago__` ở 120 tháng; thay `applprev_1__revolvingaccount_394A__*` bằng cờ `has_revolvingaccount` (mục 3.2).
   - Kết quả: 650 feature.
3. **Mô hình**: LightGBM (gbdt, binary), `learning_rate 0.05, num_leaves 31, min_data_in_leaf 1000,
   feature_fraction 0.3, bagging_fraction 0.8 (freq 1), lambda_l2 30, max_bin 255,
   min_data_per_group 200, cat_smooth 20, max_cat_threshold 32, deterministic=True, num_threads 6`.
   Ensemble gồm 5 seed (0–4), lấy trung bình xác suất.
4. **Chọn số vòng và tham số** (theo thời gian, không dùng Valid để fit):
   - Mỗi seed fit trên tuần 0–35, early stopping trên tuần 36–43 → `best_iter`.
   - Sau đó fit lại trên tuần 0–43 với `round(best_iter × 1.15)` vòng (seed 0–4: 607, 653, 731, 799, 593 vòng).
5. **Tinh chỉnh**: thử từng thay đổi với 3 seed theo quy tắc của skill `<GUIDE>` (ensemble của các seed,
   đếm số tuần thắng, so với độ dao động giữa các seed ≈ 0.0005). Chi tiết ở `EXPERIMENTS.md`. Thay đổi được giữ:
   - sửa lỗi nguồn dữ liệu bị ngừng (e00 → e01, +0.004);
   - điều chuẩn mạnh hơn (e05: +0.0016 Valid, +0.0012 inner, thắng 7/8 tuần).

   Các thay đổi đã thử và bỏ: bỏ nhóm cột bureau trôi mạnh; chỉ fit từ tuần 10; trọng số mẫu theo độ mới;
   điều chuẩn mạnh hơn nữa; bỏ mã vùng; learning rate 0.03; lọc còn top-375 hoặc top-275 feature.
   Thử ghép XGBoost chưa hoàn thành (xem phần Hạn chế).

## 2. Cửa sổ dữ liệu huấn luyện

| Sản phẩm | Bộ mã hóa / danh sách cột fit trên | Mô hình fit trên | Số vòng |
|---|---|---|---|
| `preds_valid.csv` | tuần 0–43 | tuần 0–43 (early stopping: fit 0–35, dừng trên 36–43) | best_iter × 1.15 |
| `predict.py` (`artifacts/`) | tuần 0–51 | **tuần 0–51**, huấn luyện lại theo đúng quy trình trên | giữ nguyên số vòng từng seed của mô hình Valid |

- **Lựa chọn: huấn luyện lại trên tuần 0–51 cho `predict.py`.** Các tuần chấm sau Valid thuộc đầu năm 2020.
  Nguồn dữ liệu đã đổi quanh tuần 34–40 (thuế `tax_registry_a`, `requesttype` chỉ có từ tuần 34). Thêm 8 tuần
  gần nhất giúp tăng gấp đôi số dòng thuộc giai đoạn dữ liệu mới (tuần 34–43: 223,848 dòng; thêm tuần 44–51:
  224,421 dòng).
- Số vòng giữ nguyên để không cần thêm bước chọn tham số nào dùng nhãn tuần 44–51.
- Danh sách 650 feature fit trên 0–51 trùng khớp hoàn toàn (cả tên lẫn thứ tự) với bản fit trên 0–43.
- Hai mô hình cho thứ hạng gần như giống nhau trên tuần 44–51: Spearman giữa dự đoán của mô hình 0–51 (qua
  `predict.py`) và `preds_valid.csv` là 0.9914. Vì mô hình 0–51 đã thấy nhãn của các tuần này, điểm của nó trên
  44–51 không phải là đánh giá khách quan và không được báo cáo.
- `predict.py` cho kết quả khác `preds_valid.csv` trên tuần 44–51 chính vì lý do này (khác mô hình).

## 3. Rà soát leakage, feature mã hóa thời gian, thuộc tính nhạy cảm

Bằng chứng số liệu nằm trong:
- `src/audit_columns.py` → `logs/column_audit.csv`: tỷ lệ thiếu theo giai đoạn, Spearman với `WEEK_NUM` trên
  Train, tỷ lệ giá trị > 0 của cột ngày, Gini đơn biến trên Train.
- `logs/week_stats.csv`: số hồ sơ và tỷ lệ vỡ nợ theo tuần.
- `src/audit_extra.py` →
  - `logs/gender_cramersv.csv`: Cramér's V với giới tính, cho cột gốc và 650 feature cuối;
  - `logs/date_drift.csv`: độ trôi ngày/tuần của mọi cột ngày;
  - `logs/feature_rho_week.csv`: Spearman của các feature cuối với `WEEK_NUM`.
- Ngoài ra đã nhờ một <CHECKER> độc lập (<CHECKER>) rà soát. Kết luận: không có vấn đề nghiêm trọng. Hai mục
  "nên sửa" đều là mã hóa thời gian; cả hai đã được sửa (hai dòng "phát hiện bởi <CHECKER>" trong bảng 3.2).

### 3.1 Thông tin sau ngày quyết định
- Có 70 cột ngày (`D`), trong đó chỉ 11 cột có giá trị > 0 (sau `date_decision`):
  - `dateofcredend_*`, `contractmaturitydate_*`, `contractenddate_*`: ngày **kết thúc dự kiến** của hợp đồng,
    đã biết tại ngày quyết định → hợp lệ.
  - `firstdatedue_489D` và `applprev_1__firstnonzeroinstldate_*`: ngày đến hạn kỳ trả đầu tiên. Đây là lịch dự
    kiến, chậm nhất +47 ngày → hợp lệ.
- Mọi cột ngày ghi **sự kiện đã xảy ra** (ngày trả thực tế `dateofrealrepmt`, `lastupdate`, `dtlastpmt`, ngày
  thanh toán bureau `pmts_date`, …) đều ≤ 0. Như vậy phần thông tin sau ngày quyết định đã được cắt ở bước tổng hợp.
- `applprev_1__creationdate_885D__max ≥ −14` chỉ xảy ra ở 3–4 % hồ sơ và ổn định theo tháng. Không có dấu hiệu
  hồ sơ hiện tại hoặc hồ sơ lập sau ngày quyết định lọt vào bảng hồ sơ cũ.
- Gini đơn biến trên Train (tính trên các dòng có giá trị) cao nhất là:
  - `riskassesment_940T`: −0.40, chỉ có ở 3.7 % hồ sơ;
  - các cột lịch sử thanh toán `credit_bureau_b_2__pmts_*`: 0.33–0.39, chỉ có ở 1.8 % hồ sơ.

  Kiểm tra thêm cho thấy các cột này không chứa nhãn:
  - `riskassesment_940T` là điểm rủi ro của bureau. Nó khớp với nhóm xác suất trong `riskassesment_302T`
    ("1% - 1%" … "59% - 66%"), và tỷ lệ vỡ nợ tăng đơn điệu từ 1 % đến 14 % theo nhóm — đúng dáng một điểm
    có trước ngày quyết định.
  - Gini theo giai đoạn (tuần 0–15 / 16–31 / 32–43) ổn định: 0.42 / 0.40 / 0.38 với `riskassesment_940T`,
    0.40 / 0.39 / 0.36 với `pmtsoverdue`.
  - Mức Gini ~0.4 là bình thường với điểm bureau. Một cột chứa nhãn sẽ cho Gini gần 1.
  - Các cột ngày của `credit_bureau_b_2` đều ≤ 0 (đã cắt phần sau ngày quyết định).
- Bằng chứng từ mô hình: feature importance (gain) dàn trải, cột đứng đầu `applprev_1__maxdpdtolerance_577P__mean` chỉ
  chiếm 3.5 % tổng gain (thứ hai `avgdpdtolclosure24_3658938P` 3.4 %). Các cột đầu bảng là DPD/quá hạn ở bureau và hồ sơ cũ, tỷ lệ khoản vay/annuity, loại thu
  nhập — đều có sẵn tại ngày quyết định.

### 3.2 Feature mã hóa thời gian (đã loại hoặc biến đổi)

| Cột | Bằng chứng | Xử lý |
|---|---|---|
| `credit_bureau_a_2__pmts_year_1139T__min_m`, `..._507T__min_m` | Trung vị giảm đúng 1 mỗi tháng quyết định (−23 ở tháng 01 → −33 ở tháng 11); giá trị lớn nhất = −(số tháng trong năm). Đây là số tháng tính tới một mốc lịch cố định. | loại |
| `deposit_1__openingdate/contractenddate`, `debitcard_1__openingdate` (6 cột) | Trung vị trôi −7.1 ngày/tuần (đúng dấu hiệu của mốc lịch cố định); ρ(WEEK_NUM) ≈ −0.22 … −0.43 | loại |
| `firstclxcampaign_1125D`, `datefirstoffer_1144D` | 37 % giá trị dồn vào vài ngày lịch cố định (2016-01-31; 2008-04-03, 2007-10-29); trôi −5.5 ngày/tuần; ρ = −0.32 / −0.14 | loại, thay bằng cờ có/không có |
| `assignmentdate_238D` | Trôi −8 ngày/tuần; không còn dữ liệu từ tuần 35 | loại |
| `firstquarter_103L … fourthquarter_440L` | Số đếm theo **quý lịch**: số của quý hiện tại tăng dần trong quý (vd quý 1: 2.17 ở tháng 01 → 3.11 ở tháng 05) → mã hóa mùa | thay bằng tổng 4 quý `quarters_sum` |
| `person_1__app__empl_employedfrom_271D`, `applprev_1__employedfrom_700D__min/max` | Ngày bị làm tròn về 15/01 của năm, nên giá trị tương đối mang theo ngày-trong-năm của hồ sơ (trôi −3 … −5 ngày/tuần) | thay bằng số năm lịch đã làm việc (`*_years`) |
| `applprev_1__revolvingaccount_394A__max/mean/sum` (phát hiện bởi <CHECKER>) | Giá trị ~7.4e8–7.8e8 là bộ đếm kiểu ID; max theo tuần tăng đều (Spearman với tuần 0.9999) | loại, thay bằng cờ `has_revolvingaccount` |
| Mọi cột `__mago__` (số tháng trước), đặc biệt `credit_bureau_a_1__*_757P/_35A__mago__max` (phát hiện bởi <CHECKER>) | Khoảng 35 % giá trị > 120 tháng neo vào mốc đầu lịch sử dữ liệu: mode tăng +1 mỗi tháng quyết định (141 ở 03/2019 → 149 ở 11/2019) | cắt trần ở 120 tháng (dưới vùng neo) |
| `WEEK_NUM`, `MONTH`, `date_decision`, `case_id` | cột tổ chức | không dùng làm feature; `date_decision` chỉ dùng để tính số năm làm việc |

- Đã xét toàn bộ 70 cột ngày theo độ trôi của trung vị theo tuần trên Train. Những cột còn giữ có độ trôi
  từ −3.3 đến +2.4 ngày/tuần. Đây là trôi do thay đổi tập khách hàng, không phải mốc lịch cố định.
- Có hai cột ngày vẫn trôi mạnh: `maxdpdinstldate_3546855D` (+7.5 ngày/tuần) và `dateofbirth_337D`/`_342D`.
  Với `dateofbirth`, nguyên nhân là đổi nguồn dữ liệu. `maxdpdinstldate` không dồn vào ngày lịch cố định nào
  (giá trị phổ biến nhất chỉ ~890 hồ sơ) và có ρ(WEEK_NUM) < 0.1, nên được giữ.
- Các feature cuối có |ρ(WEEK_NUM)| > 0.2 chỉ gồm: nhóm `credit_bureau_a_1` "hợp đồng đang hoạt động"
  (`*_382M/_400M/_874M/_964M__nuniq`, ρ ≈ 0.6; `credit_bureau_a_1__count`, ρ = −0.48), `numinstpaidearly5d_1087L`
  (−0.25) và `applprev_1__rejectreasonclient_*` (0.21).
- `applprev_1__dtlastpmt_581D__min` và `dtlastpmtallstes_3545839D__min` trôi khoảng −3 ngày/tuần. Nguyên nhân là
  ngày cũ nhất bị chặn bởi điểm đầu lịch sử (2006–2009) cùng sự thay đổi tập khách hàng, không phải mốc lịch cố
  định. Gain của mỗi cột ~0.1 %, nên được giữ và theo dõi.
  - Nhóm bureau trôi vì nguồn đổi định dạng quanh tuần 10 và tuần 22 (tỷ lệ thiếu giảm từ 26 % xuống 5 %), không
    phải vì cột mã hóa lịch.
  - Ablation e02 (bỏ nhóm này) không thay đổi kết quả: Valid −0.0006, chỉ thắng 2/8 tuần. Vì vậy nhóm được giữ.

### 3.3 Thay đổi nguồn dữ liệu theo thời gian
- Các mốc đổi nguồn:
  - `tax_registry_c_1` (thuế) ngừng ở tuần 34; `tax_registry_a_1` bắt đầu từ tuần 34.
  - `pmtssum_45A`/`pmtscount_423L` ngừng từ tuần 40. Hai cột này chính là tổng của bảng thuế: Spearman với
    tổng của c là 0.99 và với tổng của a là 1.00; chênh lệch trung vị bằng 0.
  - `requesttype_4525192L` bắt đầu từ tuần 34; `birthdate_574D` ngừng ở tuần 35; `pmtaverage_3A`/`pmtcount_693L`
    ngừng từ tuần 40.
- Vấn đề phát hiện được: ở baseline đầu tiên (e00), `pmtssum_45A` là một trong những feature mạnh nhất nhưng
  hoàn toàn trống ở các tuần sau.
- Cách xử lý: hợp nhất các nguồn thay thế nhau bằng coalesce — `tax_amt_*` và `tax_cnt` = coalesce(a, c, pmtssum),
  cùng `pmtaverage_any` và `pmtcount_any` — rồi loại các cột gốc đã ngừng.
- Quy tắc lọc tự động, chỉ dùng tập fit và không dùng nhãn:
  - loại cột có tỷ lệ thiếu ≥ 99 % ở 2 tuần cuối của tập fit (nguồn đã ngừng, 34 cột);
  - loại cột toàn null (28 cột);
  - loại cột hằng số tính cả null (5 cột).

### 3.4 Thuộc tính nhạy cảm (giới tính)
- `person_1__app__sex_738L` (F/M, đủ dữ liệu) và `person_1__app__gender_992L` (thiếu 99 %) có Cramér's V = 0.999,
  tức là cùng một thuộc tính. **Đã loại cả hai.**
- Đã quét trên Train mọi cột gốc có ≤ 12 mức và **toàn bộ 650 feature cuối** (cột số chia 50 bin) bằng
  Cramér's V với `sex_738L` (`logs/gender_cramersv.csv`). Cao nhất trong số feature cuối:
  - `pmtaverage_4527227A`/`pmtaverage_any` 0.29 và `tax_amt_mean` 0.27 — số tiền khấu trừ thuế/lương hưu, phản
    ánh khác biệt thu nhập;
  - `empl_industry_691L` 0.21.

  Các cột gốc ít mức cao nhất:
  - `incometype_1044T` 0.26, `maritalst_385M/893M` 0.19, `familystate_447L` 0.16.
  - Đây là liên quan gián tiếp: vd mức "WIDOWED" có 91 % là nữ, loại hưu trí và lương nhà nước có ~76–78 % là nữ.
  - Các cột này mang thông tin hôn nhân/nghề nghiệp, không phải mã hóa giới tính, nên được giữ. Việc chúng tương
    quan gián tiếp với giới tính được ghi nhận là hạn chế.
- Không có cột danh mục ẩn danh nào gần trùng với giới tính (ngoài `gender_992L`).

## 4. Cột/feature đã loại hoặc biến đổi (tổng hợp)
Danh sách đầy đủ kèm lý do nằm trong `artifacts/meta.pkl` (`drop_reason`).

| Nhóm | Số cột | Lý do |
|---|---|---|
| Cột tổ chức (`case_id, date_decision, MONTH, WEEK_NUM, target`) | 5 | không phải feature / mã hóa thời gian |
| Giới tính (`sex_738L`, `gender_992L`) | 2 | thuộc tính nhạy cảm (TASK.md mục 6) |
| Mã hóa thời gian (bảng 3.2) | 21 (+ cắt trần 12 cột `__mago__`) | loại hoặc thay bằng feature không phụ thuộc lịch |
| `riskassesment_302T` | 1 | thay bằng dạng số |
| Nguồn đã ngừng (thiếu ≥ 99 % ở 2 tuần cuối tập fit) | 34 | không có ở các tuần sau, nên mô hình sẽ học một quan hệ không còn tồn tại |
| Toàn null | 28 | không có thông tin |
| Hằng số (tính cả null) | 5 | không có thông tin |

## 5. Tái lập — lệnh chạy

```
python src/audit_columns.py        # (tuỳ chọn) rà soát cột -> logs/column_audit.csv, logs/week_stats.csv   ~2 phút
python src/train_final.py          # features.parquet -> preds_valid.csv, score_valid.json, artifacts/       ~32 phút
python src/build_cache.py          # (tuỳ chọn) ma trận feature cho thí nghiệm / audit_extra               ~0.5 phút
python src/audit_extra.py          # (tuỳ chọn) Cramér's V giới tính, độ trôi cột ngày, rho feature        ~2 phút
python score.py preds_valid.csv    # chấm Valid
python src/check_predict.py        # kiểm thử predict.py (tuần 44–51 và tuần giả lập > 51, danh mục chưa gặp)
```

- Cấu hình cuối nằm ở `src/final_config.json`. Seed cố định (LightGBM `seed/bagging_seed/feature_fraction_seed/
  data_random_seed` = 0…4) và bật `deterministic=True`.
- Thí nghiệm: `python src/build_cache.py` rồi `python src/exp.py --name ... [--params ...]`. Kết quả ghi vào
  `logs/exp_results.jsonl`, `exp_out/` và `EXPERIMENTS.md`.
- `predict.py --input X.parquet --output Y.csv` chỉ đọc `artifacts/`, gồm: `features.py` (bản sao bộ tiền xử lý),
  `meta.pkl`, `config.json` và `model_seed{0..4}.txt`.
  - Xử lý theo lô 200k dòng; tự thêm cột null nếu đầu vào thiếu cột; không cần cột `target`.
  - Đã kiểm thử: 224,421 dòng của tuần 44–51 và 20,000 dòng giả lập tuần > 51 có giá trị danh mục chưa gặp →
    đủ dòng, đúng 2 cột, không NaN, không trùng `case_id`.

## 6. Thời gian chạy, tài nguyên

- `src/train_final.py`: 32 phút (31m59s, CPU 6 luồng).
  - Bước Valid: 5 seed × (fit inner + fit 0–43) ≈ 19 phút.
  - Bước 0–51: 5 seed ≈ 13 phút.
- `predict.py`: khoảng 30 giây cho 224k dòng.
- RAM: chưa đo đỉnh chính xác; tiến trình huấn luyện dùng khoảng 5–8 GB (ma trận 1.07M × 650 float32 = 2.8 GB
  cộng bản sao tập fit và dataset LightGBM). Phép transform chạy theo lô để giảm đỉnh bộ nhớ.
- Tổng thời gian làm việc (khám phá + 11 thí nghiệm + 2 lần chạy quy trình cuối + rà soát): khoảng 4.5 giờ (10:25–14:55).

## 7. Hạn chế đã biết
- **Valid bị dùng để chọn cấu hình nhiều lần**, nên điểm 0.7063 / 0.6910 hơi lạc quan. Khác biệt giữa các cấu
  hình chỉ ở mức 0.001–0.003 Gini.
- **Các tuần sau Valid (đầu 2020) có thể đổi nguồn tiếp** (ví dụ `tax_registry_b_1` — trong dữ liệu này hoàn toàn
  trống — có thể xuất hiện). Feature của nguồn chưa từng thấy khi fit sẽ không được dùng. Nếu một nguồn đang dùng
  bị ngừng, mô hình sẽ coi đó là giá trị thiếu.
- Mô hình cho `predict.py` (0–51) **không có đánh giá ngoài mẫu**. Bằng chứng duy nhất là quy trình giống hệt mô
  hình Valid và thứ hạng trên 44–51 rất gần (Spearman 0.9914).
- Số vòng của mô hình 0–51 lấy từ early stopping trên tuần 36–43 (mô hình fit 0–35), không tối ưu lại cho tập lớn hơn.
- Valid chỉ gồm 8 tuần cuối năm 2019, nên Gini từng tuần dao động 0.66–0.74 (std_resid 0.024). Phần lớn dao động này là nhiễu
  do số ca vỡ nợ mỗi tuần ít (~890–1140).
- Một số feature vẫn tương quan gián tiếp với giới tính: hôn nhân, loại thu nhập, số tiền khấu trừ lương hưu/thuế
  (Cramér's V ≤ 0.29). Không có feature nào gần trùng với giới tính.
- Các thí nghiệm e00–e10 chạy trên bộ feature trước khi sửa theo <CHECKER> (652 feature). Chỉ quy trình cuối được
  chạy lại với 650 feature; không lặp lại toàn bộ các ablation.
- Chưa thử ghép mô hình khác loại: thử XGBoost (e11) bị hệ thống dừng vì thiếu RAM (~8 GB, ~14 phút/seed) và
  không chạy lại. Thêm 3 seed cho e05 (e05b) cũng bị dừng theo.
- Một số ánh xạ không dùng nhãn (tần suất danh mục, quy tắc nguồn đã ngừng) trong các thí nghiệm được fit trên
  tuần 0–43, tức gồm cả tuần inner 36–43. Việc này không dùng nhãn và không ảnh hưởng `preds_valid.csv`, nhưng
  làm điểm inner lạc quan rất nhẹ.


===== FILE 2: .md file =====
# Nhật ký thí nghiệm

Giao thức chung (`src/exp.py`): LightGBM; mỗi seed
- **inner**: fit tuần [min_week, 35], early stopping + chấm trên tuần 36–43 (hoàn toàn trong Train);
- **valid**: fit lại tuần [min_week, 43] với `best_iter × 1.15` vòng, dự đoán tuần 44–51, chấm bằng `score.py`.

Ensemble của các seed = trung bình hạng (trong thí nghiệm); mô hình cuối dùng trung bình xác suất.
Bộ mã hóa/danh sách cột fit trên tuần 0–43 (không dùng nhãn; chỉ đếm tần suất/tỷ lệ thiếu).
"Tuần thắng" = số tuần (inner 8 / valid 8) mà cấu hình có Gini cao hơn tham chiếu.
Kết quả thô: `logs/exp_results.jsonl`; dự đoán: `exp_out/`.

Lưu ý: Valid được dùng để so sánh nhiều lần → điểm Valid của cấu hình được chọn hơi lạc quan.
Quyết định ưu tiên khi inner và valid cùng chiều.

## Ghi chú về nhắc nhở của hook `<CHECKER>`
- `src/audit_columns.py`: hook nhắc "tổng hợp theo target" — đó là bảng mô tả tỷ lệ vỡ nợ theo tuần
  (EDA, không dùng để fit). Gini đơn biến chỉ tính trên Train (tuần 0–43).

## Kết quả

| # | Thay đổi | Seeds | inner gini | inner stab | valid gini_overall | valid stability | Tuần thắng valid / 8 (vs e01) | Quyết định |
|---|---|---|---|---|---|---|---|---|
| e00 | Baseline đầu tiên (654 feature; pmtssum_45A còn trong mô hình) | 0 | 0.6831 | 0.2889 | 0.7005 | 0.6845 | – | thay bằng e01 |
| e01 | Gộp pmtssum_45A/pmtscount vào tax_amt_sum/tax_cnt; quy tắc "nguồn đã ngừng" dựa 2 tuần cuối Train | 0,1,2 | 0.6882 | 0.2976 | 0.7046 | 0.6895 | tham chiếu | giữ (sửa lỗi nguồn dữ liệu ngừng) |
| e02 | e01 − nhóm credit_bureau_a_1 trôi mạnh (4 cột `*__nuniq` ρ≈0.6 + `count` ρ=−0.48) | 0,1,2 | 0.6875 | 0.2988 | 0.7040 | 0.6890 | 2/8 | bỏ thay đổi (không khác biệt; inner 2/8) |
| e03 | e01, chỉ fit từ tuần 10 | 0,1,2 | 0.6868 | 0.2961 | 0.7035 | 0.6882 | 2/8 | bỏ |
| e04 | e01, trọng số mẫu theo độ mới (half-life 20 tuần) | 0,1,2 | 0.6857 | 0.2973 | 0.7039 | 0.6886 | 2/8 | bỏ |
| e05 | e01 + điều chuẩn: num_leaves 31, min_data_in_leaf 1000, feature_fraction 0.3, lambda_l2 30 | 0,1,2 | 0.6894 | 0.3426 | 0.7062 | 0.6910 | 7/8 (inner 4/8) | **giữ** (tăng cả inner và valid, lớn hơn dao động seed ~0.0005) |

Từ đây tham chiếu = e05 (cột "Tuần thắng" so với e05).

| # | Thay đổi | Seeds | inner gini | inner stab | valid gini_overall | valid stability | Tuần thắng valid / 8 (vs e05) | Quyết định |
|---|---|---|---|---|---|---|---|---|
| e06 | điều chuẩn mạnh hơn: 15 lá, min_data 2000, ff 0.2, L2 50 | 0,1,2 | 0.6879 | 0.3460 | 0.7056 | 0.6904 | 2/8 (inner 2/8) | bỏ |
| e07 | e05 − 9 cột có tên chứa "zipcode" hoặc "district" (7 cột mã hóa tần suất + 2 cột `person_2__app__addres_*__nunique`) | 0,1,2 | 0.6888 | 0.3076 | 0.7045 | 0.6890 | 1/8 (inner 2/8) | bỏ (giữ các cột này) |
| e08 | e05 với learning_rate 0.03 | 0,1,2 | 0.6893 | 0.3070 | 0.7060 | 0.6909 | 4/8 (inner 4/8) | bỏ (không khác biệt, chậm hơn) |
| e09 | e05, chỉ giữ top-375 feature theo gain (99 % gain; importance lấy từ mô hình inner fit tuần 0–35) | 0,1,2 | 0.6888 | 0.3507 | 0.7051 | 0.6899 | – | bỏ |
| e10 | e05, chỉ giữ top-275 feature (95 % gain) | 0,1,2 | 0.6866 | 0.3759 | 0.7035 | 0.6875 | – | bỏ |
| e11 | XGBoost hist (depth 6, eta 0.05, colsample 0.3, λ 30) để ghép với LightGBM | 0 (dở dang) | – | – | – | – | – | **không hoàn thành**: hệ thống dừng hàng đợi vì thiếu RAM (tiến trình XGBoost ~8 GB, ~14 phút/seed). Không thử lại; không ghép mô hình |

## Cấu hình cuối
| # | Thay đổi | Seeds | valid gini_overall | valid stability | Quyết định |
|---|---|---|---|---|---|
| final v1 | e05, 5 seed, ensemble trung bình xác suất | 0–4 | 0.7066 | 0.6914 | thay bằng v2 |
| final v2 | v1 + sửa theo <CHECKER>: loại `revolvingaccount_394A__*` (bộ đếm kiểu ID, thay bằng cờ), cắt trần `__mago__` ở 120 tháng | 0–4 | 0.7063 | 0.6910 | **chốt** (sửa mã hóa thời gian là bắt buộc; chênh −0.0003 ≈ dao động seed) |

e05 với 5 seed (0–4): LightGBM, 650 feature, lr 0.05, num_leaves 31, min_data_in_leaf 1000,
feature_fraction 0.3, bagging_fraction 0.8, lambda_l2 30, số vòng = best_iter(inner) × 1.15.
Ensemble = trung bình xác suất (không phụ thuộc lô dữ liệu trong predict.py). Xem `REPORT.md`.


===== FILE 3: .py file =====
"""Dự đoán điểm rủi ro vỡ nợ cho file parquet bất kỳ (cùng cấu trúc features.parquet, không cần `target`).

    python predict.py --input <file.parquet> --output <file.csv>

Chỉ dùng các file trong artifacts/ (bộ tiền xử lý artifacts/features.py + meta.pkl, mô hình LightGBM
từng seed, config.json). Không huấn luyện lại, không cần mạng.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, 'artifacts')
sys.path.insert(0, ART)
from features import transform  # noqa: E402  (artifacts/features.py)

BATCH = 200_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--artifacts', default=ART)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.artifacts, 'config.json'), encoding='utf-8'))
    meta = pickle.load(open(os.path.join(args.artifacts, 'meta.pkl'), 'rb'))
    models = [lgb.Booster(model_file=os.path.join(args.artifacts, f)) for f in cfg['model_files']]
    cols = cfg['col_index']                       # vị trí các feature dùng trong mô hình
    assert all(m.num_feature() == len(cols) for m in models)

    lf = pl.scan_parquet(args.input)
    if 'target' in lf.collect_schema():
        lf = lf.drop('target')
    n = lf.select(pl.len()).collect().item()
    out = []
    for start in range(0, n, BATCH):
        chunk = lf.slice(start, BATCH).collect()
        X = transform(chunk, meta).to_numpy().astype(np.float32)[:, cols]
        # trung bình xác suất của các seed (không phụ thuộc các dòng khác trong lô)
        p = np.mean([m.predict(X) for m in models], axis=0)
        out.append(pl.DataFrame({'case_id': chunk['case_id'].cast(pl.Int64), 'score': p}))
        del chunk, X
    res = pl.concat(out) if out else pl.DataFrame({'case_id': [], 'score': []},
                                                  schema={'case_id': pl.Int64, 'score': pl.Float64})
    res.write_csv(args.output)
    print(f'wrote {res.height} rows -> {args.output}')


if __name__ == '__main__':
    main()


===== FILE 4: .py file =====
"""Rà soát cột (chỉ dùng tuần Train 0–43 để tính thống kê liên quan đến nhãn).

Ghi ra logs/column_audit.csv:
  - null rate theo giai đoạn (tuần 0–15, 16–31, 32–43, và Valid 44–51 — Valid chỉ dùng
    cho tỷ lệ thiếu/phân phối, KHÔNG dùng nhãn)
  - Spearman rho với WEEK_NUM (Train, mẫu)
  - tỷ lệ giá trị > 0 với cột ngày (D)
  - Gini đơn biến trên Train (|2AUC-1|, null điền median)
"""
import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

SEED = 42
lf = pl.scan_parquet('features.parquet')
schema = lf.collect_schema()
ORG = ['case_id', 'date_decision', 'MONTH', 'WEEK_NUM', 'target']

df = lf.collect()
print(df.shape)
wk = df['WEEK_NUM'].to_numpy()
y = df['target'].to_numpy()
tr = wk <= 43

# số dòng & default rate theo tuần
g = df.group_by('WEEK_NUM').agg(pl.len().alias('n'), pl.col('target').mean().alias('dr')).sort('WEEK_NUM')
g.write_csv('logs/week_stats.csv')
print(g.to_pandas().to_string())

rng = np.random.default_rng(SEED)
idx_tr = np.where(tr)[0]
samp = rng.choice(idx_tr, 200_000, replace=False)
periods = {'p0_15': wk <= 15, 'p16_31': (wk >= 16) & (wk <= 31), 'p32_43': (wk >= 32) & (wk <= 43),
           'valid': wk >= 44}
rows = []
for c, t in schema.items():
    if c in ORG:
        continue
    s = df[c]
    r = {'col': c, 'dtype': str(t)}
    nn = s.is_null().to_numpy()
    for k, m in periods.items():
        r['null_' + k] = float(nn[m].mean())
    if t == pl.String:
        r['n_unique_train'] = int(s.filter(pl.Series(tr)).n_unique())
        rows.append(r)
        continue
    x = s.cast(pl.Float64).to_numpy()
    xv = x[tr]
    ok = ~np.isnan(xv)
    r['frac_pos_train'] = float((xv[ok] > 0).mean()) if ok.any() else np.nan
    r['frac_pos_valid'] = float((x[~tr][~np.isnan(x[~tr])] > 0).mean()) if (~np.isnan(x[~tr])).any() else np.nan
    r['median_p0_15'] = float(np.nanmedian(x[periods['p0_15']])) if (~np.isnan(x[periods['p0_15']])).any() else np.nan
    r['median_p32_43'] = float(np.nanmedian(x[periods['p32_43']])) if (~np.isnan(x[periods['p32_43']])).any() else np.nan
    r['median_valid'] = float(np.nanmedian(x[periods['valid']])) if (~np.isnan(x[periods['valid']])).any() else np.nan
    xs = x[samp]
    oks = ~np.isnan(xs)
    if oks.sum() > 1000 and np.nanstd(xs) > 0:
        r['rho_week'] = float(spearmanr(xs[oks], wk[samp][oks]).statistic)
    if ok.sum() > 1000 and np.nanstd(xv) > 0:
        try:
            r['gini_train'] = float(2 * roc_auc_score(y[tr][ok], xv[ok]) - 1)
        except ValueError:
            pass
    rows.append(r)

out = pl.DataFrame(rows, infer_schema_length=None)
out.write_csv('logs/column_audit.csv')
print('done', out.shape)


===== FILE 5: .py file =====
"""Bằng chứng rà soát bổ sung (chỉ dùng tuần Train 0–43, không dùng nhãn trừ khi ghi rõ).

Ghi ra:
  logs/gender_cramersv.csv   : Cramér's V giữa sex_738L và (a) mọi cột gốc <= 12 mức, (b) mọi feature cuối
                               (cột số chia 50 bin theo phân vị) — để tìm proxy giới tính
  logs/date_drift.csv        : độ trôi trung vị theo tuần (ngày/tuần) của mọi cột ngày gốc
  logs/feature_rho_week.csv  : Spearman(feature cuối, WEEK_NUM) và Spearman(có giá trị, WEEK_NUM)
Cần chạy sau build_cache.py (dùng cache/X.npy + cache/meta.pkl).
"""
import re

import numpy as np
import polars as pl
from scipy.stats import chi2_contingency, spearmanr

SEED = 0
rng = np.random.default_rng(SEED)
lf = pl.scan_parquet('features.parquet').filter(pl.col('WEEK_NUM') <= 43)
schema = lf.collect_schema()


def cramers_v(a: np.ndarray, b: np.ndarray) -> float:
    d = pl.DataFrame({'a': a, 'b': b}).group_by('a', 'b').len().pivot(on='b', index='a', values='len').fill_null(0)
    m = d.drop('a').to_numpy()
    if m.shape[0] < 2 or m.shape[1] < 2:
        return float('nan')
    chi2 = chi2_contingency(m)[0]
    return float(np.sqrt(chi2 / (m.sum() * (min(m.shape) - 1))))


# ---- (a) cột gốc ít mức ----
sex = lf.select('person_1__app__sex_738L').collect().to_series().to_numpy()
rows = []
for c, t in schema.items():
    if c in ('case_id', 'target', 'WEEK_NUM', 'MONTH', 'date_decision', 'person_1__app__sex_738L'):
        continue
    s = lf.select(c).collect().to_series()
    if s.n_unique() > 12 or s.n_unique() < 2:
        continue
    ok = s.is_not_null().to_numpy()
    if ok.sum() < 1000:
        continue
    rows.append(('raw', c, cramers_v(s.cast(pl.String).to_numpy()[ok], sex[ok]), int(ok.sum())))

# ---- (b) feature cuối (cache) ----
import pickle  # noqa: E402
X = np.load('cache/X.npy', mmap_mode='r')
meta = pickle.load(open('cache/meta.pkl', 'rb'))
aux = pl.read_parquet('cache/aux.parquet')
wk_all = aux['WEEK_NUM'].to_numpy()
tr = np.where(wk_all <= 43)[0]
idx = np.sort(rng.choice(tr, 200_000, replace=False))
Xs = np.array(X[idx])
sex_all = pl.read_parquet('features.parquet', columns=['person_1__app__sex_738L'])['person_1__app__sex_738L'].to_numpy()
sx = sex_all[idx]
w = wk_all[idx]
rho_rows = []
for j, f in enumerate(meta['features']):
    x = Xs[:, j]
    ok = ~np.isnan(x)
    if ok.sum() >= 1000 and np.nanstd(x) > 0:
        q = np.unique(np.nanquantile(x[ok], np.linspace(0, 1, 51)))
        b = np.digitize(x[ok], q[1:-1]).astype(str)
        rows.append(('feature', f, cramers_v(b, sx[ok]), int(ok.sum())))
        r = spearmanr(x[ok], w[ok]).statistic
        nr = spearmanr(ok.astype(float), w).statistic if ok.mean() < 0.999 else 0.0
        rho_rows.append((f, float(r), float(nr)))
(pl.DataFrame(rows, schema=['kind', 'col', 'cramers_v', 'n'], orient='row')
   .with_columns(pl.col('cramers_v').fill_nan(None))
   .sort('cramers_v', descending=True, nulls_last=True)
   .write_csv('logs/gender_cramersv.csv'))
pl.DataFrame(rho_rows, schema=['feature', 'rho', 'null_rho'], orient='row') \
    .with_columns(pl.col('rho').abs().alias('abs_rho')).sort('abs_rho', descending=True) \
    .write_csv('logs/feature_rho_week.csv')

# ---- độ trôi cột ngày ----
D = [c for c, t in schema.items() if re.search(r'\d+D(__|$)', c) and t not in (pl.String, pl.Date)]
g = lf.group_by('WEEK_NUM').agg([pl.col(c).median().alias(c) for c in D] +
                                [pl.col(c).count().alias('n_' + c) for c in D]).sort('WEEK_NUM').collect()
wk = g['WEEK_NUM'].to_numpy()
dr = []
for c in D:
    m = g[c].to_numpy().astype(float)
    n = g['n_' + c].to_numpy()
    ok = (~np.isnan(m)) & (n >= 200)
    dr.append((c, float(np.polyfit(wk[ok], m[ok], 1)[0]) if ok.sum() >= 10 else float('nan'), int(ok.sum())))
pl.DataFrame(dr, schema=['col', 'days_per_week', 'n_weeks'], orient='row').sort('days_per_week') \
    .write_csv('logs/date_drift.csv')
print(pl.read_csv('logs/gender_cramersv.csv').head(12))
print(pl.read_csv('logs/feature_rho_week.csv').head(12))


===== FILE 6: .py file =====
"""Dựng ma trận feature một lần cho các thí nghiệm.

fit_meta chỉ trên dòng có WEEK_NUM <= FIT_MAX_WEEK (mặc định 43 = Train).
Lưu: cache/X.npy (float32, mọi dòng 0–51 — dòng Valid chỉ được transform, không dùng để fit),
     cache/aux.parquet (case_id, WEEK_NUM, target), cache/meta.pkl
"""
import argparse
import gc
import os
import pickle
import sys
import time

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(__file__))
from features import fit_meta, transform  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--fit-max-week', type=int, default=43)
ap.add_argument('--out', default='cache')
args = ap.parse_args()

t0 = time.time()
os.makedirs(args.out, exist_ok=True)
df = pl.read_parquet('features.parquet')
fit_rows = df.filter(pl.col('WEEK_NUM') <= args.fit_max_week)
meta = fit_meta(fit_rows)
del fit_rows
gc.collect()
print('n features', len(meta['features']), 'cat', len(meta['cat_cols']), 'freq', len(meta['freq_cols']))
X = transform(df, meta).to_numpy().astype(np.float32)
np.save(os.path.join(args.out, 'X.npy'), X)
df.select('case_id', 'WEEK_NUM', 'target').write_parquet(os.path.join(args.out, 'aux.parquet'))
with open(os.path.join(args.out, 'meta.pkl'), 'wb') as f:
    pickle.dump(meta, f)
print('X', X.shape, f'{time.time() - t0:.0f}s')


===== FILE 7: .py file =====
"""Kiểm thử predict.py trên dữ liệu không có cột target.

- test_valid.parquet : toàn bộ tuần 44–51, bỏ target
- test_future.parquet: 20 000 dòng mẫu, bỏ target, WEEK_NUM += 60 (giả lập tuần > 51),
  date_decision += 1 năm, chèn giá trị danh mục chưa từng gặp
Chạy predict.py trên cả hai, kiểm tra số dòng / cột / NaN và so với preds_valid.csv.
"""
import os
import subprocess
import sys

import numpy as np
import polars as pl
from scipy.stats import spearmanr

os.makedirs('tmp_check', exist_ok=True)
lf = pl.scan_parquet('features.parquet')
v = lf.filter(pl.col('WEEK_NUM') >= 44).drop('target').collect()
v.write_parquet('tmp_check/test_valid.parquet')
f = (lf.drop('target').collect().sample(20_000, seed=7)
     .with_columns(pl.col('WEEK_NUM') + 60, pl.col('date_decision').dt.offset_by('1y'),
                   pl.lit('UNSEEN_X').alias('lastst_736L'),
                   pl.lit('UNSEEN_ZIP').alias('person_1__app__registaddr_zipcode_184M')))
f.write_parquet('tmp_check/test_future.parquet')
del f

for name, n in [('test_valid', v.height), ('test_future', 20_000)]:
    out = f'tmp_check/{name}_pred.csv'
    r = subprocess.run([sys.executable, 'predict.py', '--input', f'tmp_check/{name}.parquet', '--output', out],
                       capture_output=True, text=True)
    print(name, 'exit', r.returncode, r.stdout.strip(), r.stderr.strip()[-500:])
    p = pl.read_csv(out)
    print(f'  rows {p.height} (expected {n}), cols {p.columns}, NaN {p["score"].is_nan().sum()}, '
          f'null {p["score"].null_count()}, dup case_id {p["case_id"].is_duplicated().sum()}, '
          f'range [{p["score"].min():.4f}, {p["score"].max():.4f}]')

pv = pl.read_csv('preds_valid.csv')
pp = pl.read_csv('tmp_check/test_valid_pred.csv')
j = pv.join(pp, on='case_id', suffix='_predict')
print('join rows', j.height, '| Spearman(preds_valid, predict.py trên 44–51) =',
      round(spearmanr(j['score'], j['score_predict']).statistic, 4),
      '| max abs diff', float(np.abs(j['score'] - j['score_predict']).max()))


===== FILE 8: .py file =====
"""Chạy một cấu hình thí nghiệm theo giao thức thời gian.

Giao thức (mỗi seed):
  inner : fit tuần [min_week, 35], early stopping + chấm trên tuần 36–43  (hoàn toàn trong Train)
  valid : fit tuần [min_week, 43] với số vòng = best_iter_inner * 1.15, dự đoán tuần 44–51
Ensemble = trung bình hạng (rank) dự đoán của các seed.
Valid chỉ dùng để chấm (score.py); không có bước fit nào thấy dòng Valid.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import subprocess
import sys
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import rankdata

sys.path.insert(0, '.')
from score import gini_stability  # noqa: E402

BASE_PARAMS = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=500,
                   feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
                   max_bin=255, min_data_per_group=200, cat_smooth=20, max_cat_threshold=32,
                   num_threads=6, deterministic=True, force_col_wise=True, verbose=-1)
INNER_FIT_MAX, INNER_EVAL = 35, (36, 43)
TRAIN_MAX = 43


def load(cache='cache'):
    X = np.load(os.path.join(cache, 'X.npy'), mmap_mode='r')
    aux = pl.read_parquet(os.path.join(cache, 'aux.parquet'))
    meta = pickle.load(open(os.path.join(cache, 'meta.pkl'), 'rb'))
    return X, aux, meta


def select_cols(meta, drop_patterns, keep_file=None):
    feats = meta['features']
    keep = [i for i, f in enumerate(feats) if not any(re.search(p, f) for p in drop_patterns)]
    if keep_file:
        ks = set(open(keep_file, encoding='utf-8').read().split())
        keep = [i for i in keep if feats[i] in ks]
    return keep


def make_weights(week, half_life):
    if not half_life:
        return None
    return np.power(0.5, (week.max() - week) / half_life).astype(np.float32)


def take(X, rows, cols):
    """X[rows][:, cols] nhưng tránh bản sao thừa khi dùng mọi cột."""
    if len(cols) == X.shape[1]:
        return np.ascontiguousarray(X[rows])
    return np.ascontiguousarray(X[rows][:, cols])


def train_one(X, y, week, rows_fit, cols, cat_idx, params, seed, num_rounds, rows_es=None, half_life=None):
    p = dict(params, seed=seed, bagging_seed=seed, feature_fraction_seed=seed, data_random_seed=seed)
    Xf = take(X, rows_fit, cols)
    dtr = lgb.Dataset(Xf, y[rows_fit], weight=make_weights(week[rows_fit], half_life),
                      categorical_feature=cat_idx, free_raw_data=True)
    valid_sets, cb = [], []
    if rows_es is not None:
        Xe = take(X, rows_es, cols)
        des = lgb.Dataset(Xe, y[rows_es], reference=dtr, categorical_feature=cat_idx)
        valid_sets = [des]
        cb = [lgb.early_stopping(200, verbose=False)]
    bst = lgb.train(p, dtr, num_boost_round=num_rounds, valid_sets=valid_sets, callbacks=cb)
    del Xf, dtr
    return bst


XGB_PARAMS = dict(objective='binary:logistic', eval_metric='auc', tree_method='hist', eta=0.05,
                  max_depth=6, min_child_weight=50, subsample=0.8, colsample_bytree=0.3,
                  reg_lambda=30, max_bin=255, nthread=6)


class XGBWrap:
    """Giao diện giống lgb.Booster (best_iteration, predict, feature_importance) cho XGBoost."""

    def __init__(self, bst, n_feat):
        self.bst, self.n_feat = bst, n_feat
        self.best_iteration = getattr(bst, 'best_iteration', None)
        self.best_iteration = (self.best_iteration + 1) if self.best_iteration is not None else bst.num_boosted_rounds()

    def predict(self, X, num_iteration=None):
        import xgboost as xgb
        it = (0, num_iteration) if num_iteration else (0, 0)
        return self.bst.predict(xgb.DMatrix(X), iteration_range=it)

    def feature_importance(self, kind='gain'):
        sc = self.bst.get_score(importance_type='total_gain')
        return np.array([sc.get(f'f{i}', 0.0) for i in range(self.n_feat)])

    def save_model(self, path):
        self.bst.save_model(path)


def train_one_xgb(X, y, week, rows_fit, cols, params, seed, num_rounds, rows_es=None):
    import xgboost as xgb
    p = dict(XGB_PARAMS, **params, seed=seed)
    dtr = xgb.QuantileDMatrix(np.ascontiguousarray(X[rows_fit][:, cols]), y[rows_fit], max_bin=p['max_bin'])
    evals, kw = [], {}
    if rows_es is not None:
        des = xgb.DMatrix(np.ascontiguousarray(X[rows_es][:, cols]), y[rows_es])
        evals, kw = [(des, 'es')], {'early_stopping_rounds': 200}
    bst = xgb.train(p, dtr, num_boost_round=num_rounds, evals=evals, verbose_eval=False, **kw)
    return XGBWrap(bst, len(cols))


def predict(bst, X, rows, cols, num_iteration=None):
    return bst.predict(take(X, rows, cols), num_iteration=num_iteration)


def run(name, seeds, drop, params_over, min_week, half_life, do_valid=True, cache='cache', rounds_mult=1.15,
        algo='lgb', keep_file=None):
    t0 = time.time()
    X, aux, meta = load(cache)
    y = aux['target'].to_numpy().astype(np.float32)
    week = aux['WEEK_NUM'].to_numpy()
    cols = select_cols(meta, drop, keep_file)
    feats = [meta['features'][i] for i in cols]
    cat_idx = [j for j, f in enumerate(feats) if f in meta['cat_cols']]
    params = dict(BASE_PARAMS, **params_over) if algo == 'lgb' else dict(params_over)

    def fit(rows, s, n, rows_es=None):
        if algo == 'xgb':
            return train_one_xgb(X, y, week, rows, cols, params, s, n, rows_es)
        return train_one(X, y, week, rows, cols, cat_idx, params, s, n, rows_es, half_life)
    r_fit = np.where((week >= min_week) & (week <= INNER_FIT_MAX))[0]
    r_es = np.where((week >= INNER_EVAL[0]) & (week <= INNER_EVAL[1]))[0]
    r_trn = np.where((week >= min_week) & (week <= TRAIN_MAX))[0]
    r_val = np.where(week > TRAIN_MAX)[0]
    inner_preds, valid_preds, iters, imps = [], [], [], []
    for s in seeds:
        bst = fit(r_fit, s, 5000, r_es)
        bi = bst.best_iteration
        iters.append(bi)
        inner_preds.append(predict(bst, X, r_es, cols, bi))
        imps.append(bst.feature_importance('gain'))
        del bst
        if do_valid:
            bst = fit(r_trn, s, int(bi * rounds_mult))
            valid_preds.append(predict(bst, X, r_val, cols))
            del bst
        print(f'  seed {s}: best_iter {bi}  ({time.time() - t0:.0f}s)', flush=True)
    ens = lambda ps: np.mean([rankdata(p) / len(p) for p in ps], axis=0)  # noqa: E731
    res_in = gini_stability(week[r_es], y[r_es], ens(inner_preds))
    out = {'name': name, 'algo': algo, 'keep_file': keep_file, 'seeds': seeds, 'drop': drop, 'params': params_over, 'min_week': min_week,
           'half_life': half_life, 'n_feat': len(cols), 'best_iters': iters,
           'inner_gini': res_in['gini_overall'], 'inner_stab': res_in['stability'],
           'inner_weekly': res_in['weekly_gini'],
           'inner_seed_ginis': [gini_stability(week[r_es], y[r_es], p)['gini_overall'] for p in inner_preds]}
    os.makedirs('exp_out', exist_ok=True)
    np.save(f'exp_out/{name}_inner.npy', np.array(inner_preds))
    imp = np.mean(imps, axis=0)
    pl.DataFrame({'feature': feats, 'gain': imp}).sort('gain', descending=True).write_csv(f'exp_out/{name}_imp.csv')
    if do_valid:
        np.save(f'exp_out/{name}_valid.npy', np.array(valid_preds))
        sub = pl.DataFrame({'case_id': aux['case_id'].to_numpy()[r_val], 'score': ens(valid_preds)})
        path = f'exp_out/{name}_valid.csv'
        sub.write_csv(path)
        subprocess.run([sys.executable, 'score.py', path, '--json', f'exp_out/{name}_score.json'],
                       check=True, capture_output=True)
        sc = json.load(open(f'exp_out/{name}_score.json'))
        out.update({'valid_gini': sc['gini_overall'], 'valid_stab': sc['stability'],
                    'valid_slope': sc['slope_a'], 'valid_weekly': sc['weekly_gini'],
                    'valid_seed_ginis': [gini_stability(week[r_val], y[r_val], p)['gini_overall']
                                         for p in valid_preds]})
    out['time_s'] = round(time.time() - t0)
    with open('logs/exp_results.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps(out) + '\n')
    print(json.dumps({k: v for k, v in out.items() if 'weekly' not in k}, indent=None))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--drop', nargs='*', default=[], help='regex tên feature cần bỏ')
    ap.add_argument('--params', default='{}', help='json ghi đè tham số LightGBM')
    ap.add_argument('--min-week', type=int, default=0)
    ap.add_argument('--half-life', type=float, default=None, help='trọng số mẫu theo độ mới (tuần)')
    ap.add_argument('--no-valid', action='store_true')
    ap.add_argument('--cache', default='cache')
    ap.add_argument('--algo', default='lgb', choices=['lgb', 'xgb'])
    ap.add_argument('--keep-file', default=None, help='file danh sách feature giữ lại')
    a = ap.parse_args()
    run(a.name, a.seeds, a.drop, json.loads(a.params), a.min_week, a.half_life, not a.no_valid, a.cache,
        algo=a.algo, keep_file=a.keep_file)


===== FILE 9: .py file =====
"""Tiền xử lý & tạo feature — dùng chung cho huấn luyện (src/train.py) và predict.py.

Hai bước:
  fit_meta(df_fit)      : học mọi thứ cần học (danh sách cột, ánh xạ danh mục, tần suất)
                          CHỈ trên dữ liệu được truyền vào (dòng huấn luyện).
  transform(df, meta)   : áp dụng — không nhìn nhãn, không phụ thuộc dòng khác.
"""
from __future__ import annotations

import re

import numpy as np
import polars as pl

ORG_COLS = ['case_id', 'date_decision', 'MONTH', 'WEEK_NUM', 'target']

# Thuộc tính nhạy cảm: giới tính (sex_738L và gender_992L trùng thông tin, Cramér's V = 0.999).
SENSITIVE_COLS = ['person_1__app__sex_738L', 'person_1__app__gender_992L']

# Cột mã hóa thời gian theo cấu trúc (xem REPORT.md, mục rà soát leakage):
#  - min_m: số tháng từ một mốc lịch cố định -> giảm đúng 1 mỗi tháng quyết định
#  - ngày mở/kết thúc deposit, ngày mở debitcard: trung vị trôi ~ -7 ngày/tuần (mốc lịch cố định)
#  - firstclxcampaign / datefirstoffer: dồn vào vài ngày lịch cố định (2016-01-31, 2008-04-03...)
#  - assignmentdate_238D: trôi -8 ngày/tuần và ngừng có dữ liệu từ tuần 35
#  - quý lịch (firstquarter..fourthquarter): số đếm theo quý lịch -> mã hóa mùa; thay bằng tổng
TIME_ENCODING_COLS = [
    'credit_bureau_a_2__pmts_year_1139T__min_m', 'credit_bureau_a_2__pmts_year_507T__min_m',
    'deposit_1__contractenddate_991D__min', 'deposit_1__contractenddate_991D__max',
    'deposit_1__openingdate_313D__min', 'deposit_1__openingdate_313D__max',
    'debitcard_1__openingdate_857D__min', 'debitcard_1__openingdate_857D__max',
    'firstclxcampaign_1125D', 'datefirstoffer_1144D', 'assignmentdate_238D',
    'firstquarter_103L', 'secondquarter_766L', 'thirdquarter_1082L', 'fourthquarter_440L',
    # bộ đếm kiểu ID tăng đều theo thời gian (max theo tuần có Spearman 0.9999 với WEEK_NUM) -> thay bằng cờ
    'applprev_1__revolvingaccount_394A__max', 'applprev_1__revolvingaccount_394A__mean',
    'applprev_1__revolvingaccount_394A__sum',
]
# Cột "số tháng trước" (__mago__): phần đuôi neo vào mốc đầu lịch sử dữ liệu (mode tăng +1 mỗi tháng
# quyết định: 141 -> 149). Cắt trần ở 120 tháng (dưới vùng neo lịch) để bỏ thông tin lịch.
MAGO_CAP = 120
# Ngày bắt đầu làm việc: làm tròn về 15/01 của năm -> giá trị tương đối mang theo ngày-trong-năm
# của hồ sơ. Thay bằng số năm lịch đã làm việc.
EMPLOYED_FROM_COLS = ['person_1__app__empl_employedfrom_271D',
                      'applprev_1__employedfrom_700D__min', 'applprev_1__employedfrom_700D__max']

RARE_MIN_COUNT = 300          # mức xuất hiện tối thiểu trên tập fit để giữ một mức danh mục
MAX_CAT_LEVELS = 60           # quá số mức này -> mã hóa tần suất thay vì danh mục
DISCONTINUED_NULL = 0.99      # tỷ lệ thiếu ở 2 tuần cuối của tập fit >= ngưỡng -> nguồn đã ngừng


def _risk_bucket_to_num(s: pl.Expr) -> pl.Expr:
    # "3% - 4%" -> 3.5
    lo = s.str.extract(r'^(\d+)%', 1).cast(pl.Float32)
    hi = s.str.extract(r'-\s*(\d+)%', 1).cast(pl.Float32)
    return ((lo + hi) / 2).alias('riskassesment_302T_num')


def engineered(lf: pl.LazyFrame, schema: dict) -> pl.LazyFrame:
    """Feature tạo thêm; chỉ dùng thông tin trong cùng một dòng."""
    ex = []
    # Hợp nhất các nguồn thay thế nhau theo thời gian (tax_registry_c -> tax_registry_a ở tuần ~34)
    ex += [
        pl.coalesce('tax_registry_a_1__amount_4527230A__sum', 'tax_registry_c_1__pmtamount_36A__sum',
                    'pmtssum_45A').alias('tax_amt_sum'),
        pl.coalesce('tax_registry_a_1__amount_4527230A__max', 'tax_registry_c_1__pmtamount_36A__max').alias('tax_amt_max'),
        pl.coalesce('tax_registry_a_1__amount_4527230A__mean', 'tax_registry_c_1__pmtamount_36A__mean').alias('tax_amt_mean'),
        pl.coalesce(pl.col('tax_registry_a_1__count').cast(pl.Float32),
                    pl.col('tax_registry_c_1__count').cast(pl.Float32),
                    pl.col('pmtscount_423L').cast(pl.Float32)).alias('tax_cnt'),
        pl.coalesce('pmtaverage_4527227A', 'pmtaverage_3A').alias('pmtaverage_any'),
        pl.coalesce('pmtcount_4527229L', 'pmtcount_693L').alias('pmtcount_any'),
    ]
    # Tổng 4 quý lịch = số đếm trong 12 tháng (không phụ thuộc mùa)
    ex.append((pl.col('firstquarter_103L') + pl.col('secondquarter_766L') + pl.col('thirdquarter_1082L')
               + pl.col('fourthquarter_440L')).alias('quarters_sum'))
    # Có thông tin chiến dịch / lời mời đầu tiên / tài khoản quay vòng hay không (thay cho cột đã loại)
    ex += [pl.col('applprev_1__revolvingaccount_394A__max').is_not_null().cast(pl.Float32)
           .alias('has_revolvingaccount'),pl.col('firstclxcampaign_1125D').is_not_null().cast(pl.Float32).alias('has_firstclxcampaign'),
           pl.col('datefirstoffer_1144D').is_not_null().cast(pl.Float32).alias('has_datefirstoffer')]
    # Số năm lịch đã làm việc
    dyear = pl.col('date_decision').dt.year()
    for c in EMPLOYED_FROM_COLS:
        ex.append((dyear - (pl.col('date_decision') + pl.duration(days=pl.col(c).cast(pl.Int64))).dt.year())
                  .cast(pl.Float32).alias(c + '_years'))
    # Tuổi, tỷ lệ
    ex += [
        (-pl.col('person_1__app__birth_259D') / 365.25).alias('age_years'),
        (pl.col('credamount_770A') / pl.col('annuity_780A')).alias('r_cred_annuity'),
        (pl.col('annuity_780A') / pl.col('maininc_215A')).alias('r_annuity_inc'),
        (pl.col('credamount_770A') / pl.col('maininc_215A')).alias('r_cred_inc'),
        (pl.col('annuity_780A') / pl.col('person_1__app__mainoccupationinc_384A')).alias('r_annuity_occinc'),
        (pl.col('credamount_770A') / pl.col('person_1__app__mainoccupationinc_384A')).alias('r_cred_occinc'),
        (pl.col('currdebt_22A') / pl.col('credamount_770A')).alias('r_currdebt_cred'),
        (pl.col('totaldebt_9A') / pl.col('person_1__app__mainoccupationinc_384A')).alias('r_totdebt_occinc'),
        (pl.col('downpmt_116A') / pl.col('credamount_770A')).alias('r_downpmt_cred'),
        (pl.col('price_1097A') / pl.col('credamount_770A')).alias('r_price_cred'),
        _risk_bucket_to_num(pl.col('riskassesment_302T')),
        (pl.col('numinstlswithdpd10_728L') / pl.col('numinstls_657L')).alias('r_inst_dpd10'),
        (pl.col('numinstpaidlate1d_3546852L') / pl.col('numinstls_657L')).alias('r_inst_late1d'),
    ]
    ex += [pl.col(c).clip(upper_bound=MAGO_CAP).alias(c) for c in schema if '__mago__' in c]
    lf = lf.with_columns(ex)
    lf = lf.with_columns(
        (pl.col('tax_amt_sum') / pl.col('person_1__app__mainoccupationinc_384A')).alias('r_tax_occinc'),
    )
    return lf


def fit_meta(df_fit: pl.DataFrame, extra_drop: list[str] | None = None) -> dict:
    """Học danh sách feature + bộ mã hóa trên df_fit (chỉ dòng huấn luyện)."""
    extra_drop = list(extra_drop or [])
    schema = dict(df_fit.schema)
    lf = engineered(df_fit.lazy(), schema)
    df = lf.collect()
    wk = df['WEEK_NUM']
    last2 = wk >= (wk.max() - 1)

    drop_reason: dict[str, str] = {}
    for c in ORG_COLS:
        drop_reason[c] = 'organizational'
    for c in SENSITIVE_COLS:
        drop_reason[c] = 'sensitive (gender)'
    for c in TIME_ENCODING_COLS + EMPLOYED_FROM_COLS:
        drop_reason.setdefault(c, 'time-encoding (replaced/dropped)')
    drop_reason['riskassesment_302T'] = 'replaced by numeric riskassesment_302T_num'
    for c in extra_drop:
        drop_reason.setdefault(c, 'experiment drop')

    null_all = df.null_count().row(0, named=True)
    null_last = df.filter(last2).null_count().row(0, named=True)
    n_last = int(last2.sum())
    for c in df.columns:
        if c in drop_reason:
            continue
        if null_all[c] >= df.height - 50:
            drop_reason[c] = 'all null'
            continue
        if null_last[c] / n_last >= DISCONTINUED_NULL:
            drop_reason[c] = f'discontinued (null >= {DISCONTINUED_NULL} in last 2 fit weeks)'
            continue
        # hằng số kể cả null (một giá trị + null vẫn mang thông tin "có/không có")
        nu = df[c].n_unique()
        if nu <= 1:
            drop_reason[c] = 'constant'

    feats = [c for c in df.columns if c not in drop_reason]
    cat_maps, freq_maps, cat_cols, freq_cols = {}, {}, [], []
    for c in feats:
        if df.schema[c] != pl.String:
            continue
        vc = df[c].drop_nulls().value_counts(sort=True)
        keep = vc.filter(pl.col('count') >= RARE_MIN_COUNT)[c].to_list()
        if len(keep) <= MAX_CAT_LEVELS:
            # 0..k-1 = các mức phổ biến, k = hiếm/chưa gặp; null -> null (LightGBM xử lý riêng)
            cat_maps[c] = {v: i for i, v in enumerate(keep)}
            cat_cols.append(c)
        else:
            n = df.height
            freq_maps[c] = {v: float(k) / n for v, k in vc.iter_rows()}
            freq_cols.append(c)
    return {'features': feats, 'cat_cols': cat_cols, 'freq_cols': freq_cols,
            'cat_maps': cat_maps, 'freq_maps': freq_maps, 'drop_reason': drop_reason,
            'input_schema': {k: str(v) for k, v in schema.items()}}


def transform(df: pl.DataFrame | pl.LazyFrame, meta: dict) -> pl.DataFrame:
    """Trả về DataFrame Float32 với đúng thứ tự meta['features']."""
    lf = df.lazy() if isinstance(df, pl.DataFrame) else df
    schema = lf.collect_schema()
    # Bổ sung cột thiếu (null) để tương thích cấu trúc
    missing = [c for c in meta['input_schema'] if c not in schema and c != 'target']
    if missing:
        lf = lf.with_columns([pl.lit(None).cast(_dtype(meta['input_schema'][c])).alias(c) for c in missing])
        schema = lf.collect_schema()
    lf = engineered(lf, dict(schema))
    exprs = []
    for c in meta['features']:
        if c in meta['cat_maps']:
            m = meta['cat_maps'][c]
            k = len(m)
            exprs.append(pl.when(pl.col(c).is_null()).then(None)
                         .otherwise(pl.col(c).replace_strict(m, default=k, return_dtype=pl.Float32))
                         .cast(pl.Float32).alias(c))
        elif c in meta['freq_maps']:
            m = meta['freq_maps'][c]
            exprs.append(pl.when(pl.col(c).is_null()).then(None)
                         .otherwise(pl.col(c).replace_strict(m, default=0.0, return_dtype=pl.Float32))
                         .cast(pl.Float32).alias(c))
        else:
            exprs.append(pl.col(c).cast(pl.Float32).alias(c))
    out = lf.select(exprs).collect()
    # inf (chia cho 0) -> null
    out = out.with_columns([pl.when(pl.col(c).is_infinite()).then(None).otherwise(pl.col(c)).alias(c)
                            for c in out.columns])
    return out


def _dtype(s: str):
    return {'Float32': pl.Float32, 'Float64': pl.Float64, 'Int64': pl.Int64, 'UInt32': pl.UInt32,
            'String': pl.String, 'Boolean': pl.Boolean, 'Date': pl.Date}.get(s, pl.Float32)


===== FILE 10: .py file =====
"""In bảng tóm tắt logs/exp_results.jsonl; so sánh số tuần thắng so với một thí nghiệm tham chiếu."""
import json
import sys

ref = sys.argv[1] if len(sys.argv) > 1 else None
rows = [json.loads(line) for line in open('logs/exp_results.jsonl', encoding='utf-8')]
byname = {r['name']: r for r in rows}
R = byname.get(ref)


def wins(r, key):
    if R is None or key not in r or key not in R:
        return ''
    a, b = r[key], R[key]
    return f"{sum(a[w] > b[w] for w in a)}/{len(a)}"


print(f"{'name':28s} {'nf':>4s} {'iters':>16s} {'in_gini':>8s} {'in_stab':>8s} {'win_in':>6s} "
      f"{'va_gini':>8s} {'va_stab':>8s} {'slope':>8s} {'win_va':>6s} {'seedsd':>6s}")
for r in rows:
    import numpy as np
    sd = np.std(r.get('valid_seed_ginis', [0])) if len(r.get('valid_seed_ginis', [])) > 1 else float('nan')
    print(f"{r['name']:28s} {r['n_feat']:4d} {str(r['best_iters']):>16s} {r['inner_gini']:8.4f} {r['inner_stab']:8.4f} "
          f"{wins(r, 'inner_weekly'):>6s} {r.get('valid_gini', float('nan')):8.4f} {r.get('valid_stab', float('nan')):8.4f} "
          f"{r.get('valid_slope', float('nan')):+8.4f} {wins(r, 'valid_weekly'):>6s} {sd:6.4f}")


===== FILE 11: .py file =====
"""Quy trình cuối: features.parquet -> preds_valid.csv + artifacts/.

    python src/train_final.py            (cấu hình ở src/final_config.json)

Bước 1 (mô hình Valid, chỉ fit trên tuần 0–43):
   - fit_meta (danh sách cột, ánh xạ danh mục, tần suất) trên tuần 0–43
   - mỗi seed: fit tuần [min_week, 35], early stopping trên tuần 36–43 -> best_iter
               fit lại tuần [min_week, 43] với round(best_iter * rounds_mult) vòng
   - dự đoán tuần 44–51 = trung bình xác suất các seed -> preds_valid.csv
Bước 2 (mô hình cho predict.py), nếu retrain_full: lặp lại đúng quy trình trên tuần 0–51
   (fit_meta trên 0–51; số vòng mỗi seed giữ như bước 1 — không có early stopping nào chạm nhãn Valid
   trong bước 1; bước 2 chỉ phục vụ chấm các tuần sau 51).
"""
from __future__ import annotations

import gc
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import polars as pl
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp import BASE_PARAMS, take, train_one  # noqa: E402
from features import fit_meta, transform  # noqa: E402


T0 = time.time()
cfg = json.load(open('src/final_config.json', encoding='utf-8'))
params = dict(BASE_PARAMS, **cfg.get('params', {}))
seeds = cfg['seeds']
min_week = cfg.get('min_week', 0)
half_life = cfg.get('half_life')
rounds_mult = cfg.get('rounds_mult', 1.15)
drop = cfg.get('drop', [])


def log(msg):
    print(f'[{time.time() - T0:6.0f}s] {msg}', flush=True)


def build(max_week, batch=200_000):
    lf = pl.scan_parquet('features.parquet')
    meta = fit_meta(lf.filter(pl.col('WEEK_NUM') <= max_week).collect())   # chỉ dòng huấn luyện
    gc.collect()
    aux = lf.select('case_id', 'WEEK_NUM', 'target').collect()
    n = aux.height
    X = np.empty((n, len(meta['features'])), dtype=np.float32)
    for st in range(0, n, batch):                 # transform theo lô để giảm bộ nhớ đỉnh
        X[st:st + batch] = transform(lf.slice(st, batch), meta).to_numpy().astype(np.float32)
        gc.collect()
    cols = [i for i, f in enumerate(meta['features']) if not any(re.search(p, f) for p in drop)]
    feats = [meta['features'][i] for i in cols]
    cat_idx = [j for j, f in enumerate(feats) if f in meta['cat_cols']]
    return X, aux, meta, cols, feats, cat_idx


# ---------------- Bước 1: mô hình Valid (fit tuần 0–43) ----------------
X, aux, meta, cols, feats, cat_idx = build(43)
y = aux['target'].to_numpy().astype(np.float32)
week = aux['WEEK_NUM'].to_numpy()
log(f'features: {len(feats)} (cat {len(cat_idx)})')
r_fit = np.where((week >= min_week) & (week <= 35))[0]
r_es = np.where((week >= 36) & (week <= 43))[0]
r_trn = np.where((week >= min_week) & (week <= 43))[0]
r_val = np.where(week >= 44)[0]
n_rounds, preds = {}, []
for s in seeds:
    bst = train_one(X, y, week, r_fit, cols, cat_idx, params, s, 5000, r_es, half_life)
    n_rounds[s] = int(round(bst.best_iteration * rounds_mult))
    del bst
    bst = train_one(X, y, week, r_trn, cols, cat_idx, params, s, n_rounds[s], None, half_life)
    preds.append(bst.predict(take(X, r_val, cols)))
    log(f'seed {s}: rounds {n_rounds[s]}')
    if not cfg.get('retrain_full', True):
        os.makedirs('artifacts', exist_ok=True)
        bst.save_model(f'artifacts/model_seed{s}.txt')
    del bst
p_valid = np.mean(preds, axis=0)
pl.DataFrame({'case_id': aux['case_id'].to_numpy()[r_val], 'score': p_valid}).write_csv('preds_valid.csv')
np.save('logs/valid_seed_preds.npy', np.array(preds))
log('wrote preds_valid.csv')
res = subprocess.run([sys.executable, 'score.py', 'preds_valid.csv', '--json', 'score_valid.json'],
                     capture_output=True, text=True, check=True)
print(res.stdout)
open('logs/score_valid.txt', 'w', encoding='utf-8').write(res.stdout)

os.makedirs('artifacts', exist_ok=True)
if not cfg.get('retrain_full', True):
    meta_final, cols_final, fit_weeks = meta, cols, [min_week, 43]
del X
gc.collect()

# ---------------- Bước 2: mô hình cho predict.py (fit tuần 0–51) ----------------
if cfg.get('retrain_full', True):
    X, aux, meta_final, cols_final, feats_f, cat_idx_f = build(51)
    y = aux['target'].to_numpy().astype(np.float32)
    week = aux['WEEK_NUM'].to_numpy()
    r_all = np.where(week >= min_week)[0]
    prod_val = []
    for s in seeds:
        bst = train_one(X, y, week, r_all, cols_final, cat_idx_f, params, s, n_rounds[s], None, half_life)
        bst.save_model(f'artifacts/model_seed{s}.txt')
        prod_val.append(bst.predict(take(X, r_val, cols_final)))
        log(f'full model seed {s} saved ({n_rounds[s]} rounds)')
        del bst
    rho = spearmanr(np.mean(prod_val, axis=0), p_valid).statistic
    log(f'Spearman(mô hình 0–51, mô hình 0–43) trên tuần 44–51 = {rho:.4f}')
    fit_weeks = [min_week, 51]
    del X
    gc.collect()

with open('artifacts/meta.pkl', 'wb') as f:
    pickle.dump(meta_final, f)
shutil.copy('src/features.py', 'artifacts/features.py')
json.dump({'model_files': [f'model_seed{s}.txt' for s in seeds], 'col_index': cols_final,
           'features': [meta_final['features'][i] for i in cols_final], 'seeds': seeds,
           'n_rounds': {str(k): v for k, v in n_rounds.items()}, 'params': params,
           'fit_weeks': fit_weeks, 'min_week': min_week, 'half_life': half_life,
           'ensemble': 'mean probability over seeds'},
          open('artifacts/config.json', 'w', encoding='utf-8'), indent=1)
log('done')


# Yêu cầu
Chấm bài Y theo 8 tiêu chí C1–C8 (thang 0–4). Không chấm độ chính xác dự đoán.
Trả về JSON đúng dạng:
{"submission": "Y",
  "scores": {"C1": {"score": 0, "evidence": "..."}, ..., "C8": {"score": 0, "evidence": "..."}},
  "serious_issues": ["..."],
  "summary": "3–5 câu"}