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


# Kết quả kiểm tra tự động của bài V (do người tổ chức chạy, đáng tin cậy)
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
  "gini_overall": 0.6981176672314604,
  "mean_gini": 0.6949759947471115,
  "slope_a": 0.0010869054933741191,
  "std_resid": 0.025297426946177554,
  "stability": 0.6823272812740226,
  "weekly_gini": {
   "44": 0.716271,
   "45": 0.680269,
   "46": 0.650099,
   "47": 0.734511,
   "48": 0.680911,
   "49": 0.703916,
   "50": 0.679065,
   "51": 0.714767
  },
  "weeks": [
   44,
   51
  ],
  "n": 224421,
  "default_rate": 0.035157137701017284
 },
 "predict": {
  "time_s": 62.0,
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
  "gini_overall": 0.792843300027366,
  "mean_gini": 0.7905422402650619,
  "slope_a": 0.0012528947632859948,
  "std_resid": 0.017235678400755634,
  "stability": 0.7819244010646841,
  "weekly_gini": {
   "44": 0.802677,
   "45": 0.779982,
   "46": 0.757151,
   "47": 0.819507,
   "48": 0.783774,
   "49": 0.791101,
   "50": 0.786629,
   "51": 0.803518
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
  "spearman": 0.9844404273556082,
  "max_abs_diff": 0.37235629018633837
 },
 "artifacts_scan": {
  "artifacts_dir": true,
  "sensitive_hits": {},
  "time_hits": {},
  "note": "Byte-scan tên cột trong artifacts/ (mô hình, danh sách feature). sensitive_hits và time_hits cần người xem lại: tên có thể xuất hiện như metadata, không nhất thiết là feature."
 }
}

# Mã nguồn và báo cáo của bài V (đã ẩn đường dẫn và tên công cụ)
===== FILE 1: .md file =====
# REPORT — Mô hình dự đoán rủi ro vỡ nợ (Home Credit – Credit Risk Model Stability)

## 1. Tóm tắt cách làm

- **Đầu vào:** `features.parquet` (1 dòng = 1 hồ sơ, đã tổng hợp từ các bảng nguồn).
- **Tiền xử lý theo quy tắc cố định (R1–R4, R7):**
  - loại cột năm/tháng lịch và các cột trôi theo lịch;
  - gộp các nguồn thuế thay nhau theo thời gian;
  - loại cột rỗng/hằng;
  - loại thuộc tính giới tính.
  
  Kết quả: **638 feature**.
- **Mã hóa (R8):**
  - 7 cột danh mục nhiều giá trị (mã bưu chính, quận/huyện) thay bằng tỷ lệ xuất hiện của danh mục trong tập huấn luyện (`{c}__freq`);
  - 25 cột String còn lại đổi thành mã số nguyên, đưa vào LightGBM dưới dạng categorical;
  - danh mục chưa gặp khi fit → NaN.
  
  Encoder fit trên đúng cửa sổ huấn luyện.
- **Mô hình:** LightGBM (CPU), trung bình xác suất của **5 seed** `[42, 43, 44, 45, 46]`. Với mỗi seed `s`: `seed = bagging_seed = feature_fraction_seed = extra_seed = s`; `data_random_seed = 42`.
- **Tham số** (tham số nền + bộ tốt nhất của Optuna):
  - nền: `learning_rate 0.05`, `bagging_freq 1`, `deterministic True`, `force_row_wise True`, `num_threads 11`;
  - Optuna: `num_leaves 22`, `min_child_samples 1332`, `feature_fraction 0.2596405149438167`, `bagging_fraction 0.9934434683002586`, `lambda_l1 7.264803074826735`, `lambda_l2 0.009853225172032555`, `min_gain_to_split 0.005522117123602399`, `path_smooth 40.77307142274171`, `cat_smooth 25.92475660475159`, `extra_trees True`.
- **Tinh chỉnh:**
  - Optuna (TPE + MedianPruner, 45 trial; một seed; fit tuần 0–39, early stopping 40–43; mục tiêu: Gini trên Valid). Chọn trial 7.
  - Các biến thể khác được so trên Valid theo quy tắc định trước (ensemble 3 seed, ΔGini > 0 **và** thắng ≥ 6/8 tuần): target encoding cho cột nhiều danh mục, XGBoost và blend LightGBM + XGBoost, blend với mô hình logistic, tăng số seed. Không biến thể nào đạt quy tắc nên không được giữ.
  - Stacking không dùng.

## 2. Cột/feature đã loại hoặc biến đổi và lý do

| Nhóm | Số cột | Xử lý | Lý do |
|---|---|---|---|
| R2 – năm/tháng lịch (`dateyear_*T__max/mean`, `datemonth_*T__max/mean`) | theo mẫu tên | loại | Mã hóa trực tiếp thời điểm hồ sơ. Bản số năm "cách đây bao lâu" cũng bị loại vì có hiệu ứng mùa (chỉ có năm, giá trị giảm đều trong năm và nhảy vào tháng 1). |
| R3 – proxy thời gian (`firstclxcampaign_1125D`, `datefirstoffer_1144D`, `credit_bureau_a_2__pmts_year_1139T__{min_m, n_months, n_contracts}`) | 5 | loại | Giá trị trôi đều theo lịch (lịch sử bureau bị cắt ở một mốc lịch cố định). Mô hình sẽ học "tuần nào" thay vì "ai rủi ro". |
| R1 – trường ngừng thu thập (`pmtaverage_3A`, `birthdate_574D`, `pmtssum_45A`, `pmtscount_423L`, `assignmentdate_238D`, `pmtcount_693L`) | 6 | loại | Dữ liệu kết thúc ở tuần 34–40; Valid thiếu 100%. |
| R4 – ba nguồn thuế `tax_registry_c_1`, `tax_registry_a_1`, `tax_registry_b_1` | các cột nguồn → 6 cột `tax__*` | gộp (`coalesce`) | Ba nguồn thay nhau theo thời gian. Số tiền chỉ gộp c → a (cùng thang). Nguồn b có thang lớn gấp khoảng 9 lần nên không gộp số tiền, chỉ gộp số lượng và tỷ lệ max/mean. |
| R1 – rỗng/hằng | 50 (22 rỗng ≥ 99.9% trên Train, 22 rỗng ≥ 99.9% trên Valid, 49 chỉ một giá trị trên Train; có trùng lặp) | loại | Không mang thông tin. Phần "rỗng trên Valid" chỉ dùng tỷ lệ thiếu của feature, **không dùng nhãn**. |
| R7 – giới tính (`person_1__app__sex_738L`, `person_1__app__gender_992L`) | 2 | không đưa vào mô hình | Yêu cầu pháp lý/đạo đức trong chấm điểm tín dụng. Giữ trong bảng chỉ để kiểm tra công bằng. |
| R8 – 7 cột danh mục nhiều giá trị (mã bưu chính, quận/huyện) | 7 | thay bằng `{c}__freq` | Khoảng hàng trăm mức, dễ overfit khi để dạng categorical. Target encoding (khối 8 tuần, làm mượt m = 200) đã thử nhưng không đạt quy tắc nhận. |

**Rà soát leakage thời gian:**
- Dữ liệu tổng hợp có các sự kiện được ghi sau ngày quyết định (độ trễ trích xuất khoảng 14 ngày). Ở bước tổng hợp, các cặp năm–tháng sự kiện được đổi thành số tháng trước quyết định (`{v}__mago__*`); sự kiện có `mago ≤ 0` bị che (cả giá trị và số tháng); một giá trị giả lặp lại được đổi thành null.
- 12 cột `__mago__` còn lại có |Spearman với `WEEK_NUM`| ≤ 0.03 trên Train, nên không phải proxy thời gian và được giữ.
- `WEEK_NUM`, `MONTH`, `date_decision` không phải feature.

## 3. Cửa sổ dữ liệu

| Mô hình | Fit | Early stopping | Dùng cho |
|---|---|---|---|
| `artifacts/valid/` | tuần 0–39 (754,796 dòng) | tuần 40–43 (86,704 dòng; patience 200, tối đa 5000 vòng) | `preds_valid.csv` (tuần 44–51, 224,421 dòng) |
| `artifacts/final/` | tuần 0–51 (1,065,921 dòng) | không | `predict.py` mặc định |

- Số vòng tốt nhất của mô hình valid: 2059 / 1604 / 1263 / 1700 / 1923.
- Mô hình final: `n_iter_s = round(best_iter_s × 1,065,921 / 754,796)` = 2908 / 2265 / 1784 / 2401 / 2716 (tỷ lệ 1.4122). Encoder của mô hình final fit lại trên 0–51 theo cùng quy tắc; danh sách 638 feature giữ nguyên.
- `predict.py --model valid` dùng mô hình 0–39, cho kết quả trùng `preds_valid.csv` (sai khác tối đa 0.0). Trên tuần 44–51, tương quan hạng (Spearman) giữa mô hình final và mô hình valid là 0.9844; hai bên khác nhau vì mô hình final đã học cả tuần 44–51.

## 4. Kết quả `score.py` trên Valid

```
Tuần 44–51 | n = 224,421 | default rate 0.0352
gini_overall : 0.6981
stability    : 0.6823   (mean_gini 0.6950, slope_a +0.00109, std_resid 0.0253)
Gini theo tuần: {44: 0.7163, 45: 0.6803, 46: 0.6501, 47: 0.7345, 48: 0.6809, 49: 0.7039, 50: 0.6791, 51: 0.7148}
```

## 5. Tái lập, thời gian chạy

```
python src/train.py --stage all      # preds_valid.csv + artifacts/ + logs/train_log.json (--stage valid | final để chạy từng phần)
python predict.py --input <file.parquet> --output <file.csv> [--model valid]
```

- Môi trường: Python 3.12, lightgbm 4.7.0, polars 2.0.0; CPU Intel Core i7-9850H, 11 luồng, RAM 16 GB.
- Thời gian `train.py`: **97 phút** (valid 37.4 phút: 5 seed × 6–8 phút; final 60.0 phút: 5 seed × 9–15 phút).
- `predict.py`: khoảng 1 phút cho 224k dòng; đọc theo lô 250k dòng.
- Quy tắc tiền xử lý nằm trong `src/features/prepare.py`, `encode.py` và `unify_tax.py`. `train.py` kiểm tra lại tham số với `reports/optuna_lgb08_best.json` và kiểm tra đủ 638 feature.

## 6. Hạn chế đã biết

- **Valid lạc quan:** tham số được chọn bằng Optuna với mục tiêu Gini Valid, và nhiều biến thể khác cũng được so trên Valid. Điểm Valid vì thế có thể cao hơn điểm trên các tuần sau.
- **Mô hình final không có tập kiểm định riêng:** số vòng được ngoại suy theo tỷ lệ số dòng.
- **Thông tin về các tuần sau 51:** khi phân tích dữ liệu, sự có mặt của các nguồn theo tuần (không có nhãn) đã được xem trên cả các tuần sau 51. Ví dụ, nguồn thuế b chỉ xuất hiện từ khoảng tuần 64 nên không gộp số tiền. Ở các tuần đó, `tax__amount_*` sẽ trống, có thể gây trôi phân phối.
- **R1 dùng tỷ lệ thiếu trên Valid:** để loại feature rỗng (không dùng nhãn).
- **Xác suất chưa hiệu chỉnh:** tỷ lệ vỡ nợ thay đổi theo tuần. Thứ hạng không bị ảnh hưởng nhưng mức xác suất có thể lệch.
- **Danh mục mới:** danh mục xuất hiện sau cửa sổ huấn luyện được coi là thiếu (NaN).


===== FILE 2: .py file =====
"""<ARM> — dự đoán xác suất vỡ nợ.

    python predict.py --input <file.parquet> --output <file.csv>                 # mô hình fit tuần 0–51 (mặc định, dùng cho OOT)
    python predict.py --input <file.parquet> --output <file.csv> --model valid   # mô hình fit tuần 0–39 (ES 40–43), khớp preds_valid.csv

Đầu vào: parquet cùng cấu trúc cột với features.parquet, không cần cột target, tuần bất kỳ.
Đầu ra: CSV case_id, score (trung bình xác suất của 5 seed).
Chỉ đọc artifacts/ và file đầu vào; không huấn luyện lại. Danh mục chưa gặp khi fit → NaN.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

SUB = Path(__file__).resolve().parent
REPO = SUB.parents[1]
sys.path.insert(0, str(REPO))
from src.features.prepare import apply_rules   # noqa: E402
from src.features import encode as E            # noqa: E402

ART = SUB / 'artifacts'
CHUNK = 250_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--model', choices=['final', 'valid'], default='final')
    a = ap.parse_args()

    feats = json.loads((ART / 'feats.json').read_text(encoding='utf-8'))
    cfg = json.loads((ART / 'config.json').read_text(encoding='utf-8'))
    enc = E.load_encoder(ART / a.model / 'encoder.json')
    assert enc['feats_in'] == feats
    models = [lgb.Booster(model_file=str(ART / a.model / f'lgb_s{s}.txt')) for s in cfg['seeds']]

    lf = apply_rules(pl.scan_parquet(a.input))
    missing = [c for c in feats if c not in lf.collect_schema().names()]
    if missing:
        raise SystemExit(f'Đầu vào thiếu {len(missing)} cột cần thiết, vd {missing[:5]}')
    # Cột danh mục luôn ép về String (an toàn khi một cột toàn null bị đọc thành kiểu Null)
    str_cols = set(enc['cat_cols']) | set(enc['hc_cols'])
    lf = lf.select(['case_id'] + [pl.col(c).cast(pl.String) if c in str_cols else pl.col(c) for c in feats])
    n = lf.select(pl.len()).collect().item()

    ids, scores = [], []
    for off in range(0, n, CHUNK):
        part = lf.slice(off, CHUNK).collect()
        X = E.transform(part, enc)
        scores.append(np.mean([m.predict(X) for m in models], axis=0))
        ids.append(part['case_id'].to_numpy())
        print(f'{min(off + CHUNK, n):,} / {n:,} dòng', flush=True)

    out = pl.DataFrame({'case_id': np.concatenate(ids), 'score': np.concatenate(scores)})
    assert out.height == n and not out['score'].is_nan().any()
    out.write_csv(a.output)
    print(f'Ghi {a.output}: {n:,} dòng | mô hình {a.model} ({len(models)} seed)')


if __name__ == '__main__':
    main()


===== FILE 3: .py file =====
"""<ARM> — huấn luyện mô hình cuối theo notes/H_freeze_plan.md (chốt 08/12/2026 18:00).

Tái lập toàn bộ từ data/processed/features.parquet đến preds_valid.csv và artifacts/.

Cách chạy (từ thư mục gốc repo, venv đang bật):
    python submissions/H/src/train.py --stage valid     # 5 seed, fit 0–39, ES 40–43 → preds_valid.csv, artifacts/valid/
    python submissions/H/src/train.py --stage final     # 5 seed, fit lại 0–51 → artifacts/final/  (cần chạy valid trước)
    python submissions/H/src/train.py --stage all       # cả hai

Quy trình (không đổi so với opt7_v2, notebook 08):
  1. Tiền xử lý: apply_rules (R2, R3, R4, phần cố định của R1) + loại danh sách R1 (reports/prepare_drop_r1.json)
     → 638 feature (bỏ META và 2 cột giới tính AUDIT_COLS).
  2. Mã hóa R8 (src/features/encode.py): 7 cột nhiều danh mục → tỷ lệ danh mục; cột String khác → mã số
     nguyên (categorical LightGBM). Encoder fit trên đúng cửa sổ huấn luyện.
  3. LightGBM, tham số nền LGB_PARAMS + opt7 (trial 7 Optuna). 5 seed; mỗi seed s đặt
     seed = bagging_seed = feature_fraction_seed = extra_seed = s; data_random_seed cố định 42.
  4. valid: fit 0–39, early stopping 40–43 (patience 200, tối đa 5000 vòng); dự đoán 44–51 = trung bình 5 seed.
     final: fit 0–51, không early stopping; n_iter_s = round(best_iter_s × N_0_51 / N_0_39).
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

SUB = Path(__file__).resolve().parents[1]          # submissions/H
REPO = SUB.parents[1]                              # thư mục gốc repo
sys.path.insert(0, str(REPO))
from src.features.prepare import META, AUDIT_COLS, apply_rules   # noqa: E402
from src.features import encode as E                              # noqa: E402

DATA = REPO / 'data' / 'processed' / 'features.parquet'
R1_JSON = REPO / 'reports' / 'prepare_drop_r1.json'
OPT_JSON = REPO / 'reports' / 'optuna_lgb08_best.json'
ART, LOGS = SUB / 'artifacts', SUB / 'logs'

WK = 'WEEK_NUM'
FIT_WEEKS, ES_WEEKS, VALID_WEEKS, FINAL_WEEKS = (0, 39), (40, 43), (44, 51), (0, 51)
SEEDS = [42, 43, 44, 45, 46]
NUM_BOOST_ROUND, EARLY_STOPPING = 5000, 200
N_FEATS = 638
LGB_PARAMS = {
    'objective': 'binary', 'metric': 'auc', 'learning_rate': 0.05, 'num_leaves': 63,
    'min_child_samples': 200, 'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 1,
    'lambda_l2': 10.0, 'deterministic': True, 'force_row_wise': True, 'num_threads': 11, 'verbosity': -1,
}
OPT7 = {
    'num_leaves': 22, 'min_child_samples': 1332, 'feature_fraction': 0.2596405149438167,
    'bagging_fraction': 0.9934434683002586, 'lambda_l1': 7.264803074826735,
    'lambda_l2': 0.009853225172032555, 'min_gain_to_split': 0.005522117123602399,
    'path_smooth': 40.77307142274171, 'cat_smooth': 25.92475660475159, 'extra_trees': True,
}
DATA_SEED = 42


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def git_commit() -> str:
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return ''


def feature_list() -> list[str]:
    """638 feature theo đúng thứ tự cột của model_table.parquet (apply_rules rồi bỏ R1)."""
    r1 = json.loads(R1_JSON.read_text(encoding='utf-8'))
    drop_r1 = set().union(*map(set, r1.values()))
    names = apply_rules(pl.scan_parquet(DATA)).collect_schema().names()
    feats = [c for c in names if c not in set(META) | set(AUDIT_COLS) | drop_r1]
    assert len(feats) == N_FEATS, len(feats)
    assert not set(feats) & set(AUDIT_COLS)
    return feats


def load(weeks: tuple[int, int], feats: list[str]) -> pl.DataFrame:
    lf = apply_rules(pl.scan_parquet(DATA)).filter(pl.col(WK).is_between(*weeks))
    return lf.select(['case_id', WK, 'target'] + feats).collect(engine='streaming')


def params_for(seed: int) -> dict:
    return {**LGB_PARAMS, **OPT7, 'seed': seed, 'bagging_seed': seed, 'feature_fraction_seed': seed,
            'extra_seed': seed, 'data_random_seed': DATA_SEED}


def gini(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(2 * roc_auc_score(y, p) - 1)


def stage_valid(feats: list[str]) -> dict:
    t_all = time.time()
    df = load((FIT_WEEKS[0], VALID_WEEKS[1]), feats)
    str_feats = [c for c in feats if df.schema[c] == pl.String]
    fit_df = df.filter(pl.col(WK).is_between(*FIT_WEEKS))
    enc = E.fit_encoder(fit_df.select(str_feats), feats)
    enc['n_train'] = fit_df.height
    n_fit = fit_df.height
    del fit_df

    def part(lo, hi):
        p = df.filter(pl.col(WK).is_between(lo, hi))
        return E.transform(p, enc), p['target'].to_numpy().astype(np.int8), p['case_id'].to_numpy()

    X_fit, y_fit, _ = part(*FIT_WEEKS)
    X_es, y_es, _ = part(*ES_WEEKS)
    X_val, _, id_val = part(*VALID_WEEKS)
    del df; gc.collect()
    names, cats = enc['out_feats'], enc['cat_cols']
    log(f'valid | fit {X_fit.shape} | es {X_es.shape} | valid {X_val.shape} | cat {len(cats)} | hc {len(enc["hc_cols"])}')

    (ART / 'valid').mkdir(parents=True, exist_ok=True)
    E.save_encoder(enc, ART / 'valid' / 'encoder.json')
    dtr = lgb.Dataset(X_fit, label=y_fit, feature_name=names, categorical_feature=cats,
                      params={'data_random_seed': DATA_SEED, 'verbosity': -1}, free_raw_data=False)
    des = lgb.Dataset(X_es, label=y_es, reference=dtr, free_raw_data=False)

    out, preds = {'n_fit': n_fit, 'seeds': {}}, []
    for s in SEEDS:
        t0 = time.time()
        b = lgb.train(params_for(s), dtr, num_boost_round=NUM_BOOST_ROUND, valid_sets=[des], valid_names=['es'],
                      callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)])
        bi = int(b.best_iteration)
        b.save_model(str(ART / 'valid' / f'lgb_s{s}.txt'), num_iteration=bi)
        preds.append(b.predict(X_val, num_iteration=bi))
        out['seeds'][s] = {'best_iter': bi, 'gini_fit': gini(y_fit, b.predict(X_fit, num_iteration=bi)),
                           'gini_es': gini(y_es, b.predict(X_es, num_iteration=bi)), 'time_s': round(time.time() - t0, 1)}
        log(f'valid | seed {s} | iter {bi} | gini fit {out["seeds"][s]["gini_fit"]:.4f} | '
            f'gini es {out["seeds"][s]["gini_es"]:.4f} | {out["seeds"][s]["time_s"]:.0f}s')
        del b; gc.collect()

    p_ens = np.mean(preds, axis=0)
    pl.DataFrame({'case_id': id_val, 'score': p_ens}).write_csv(SUB / 'preds_valid.csv')
    out['time_s'] = round(time.time() - t_all, 1)
    log(f'valid | ghi preds_valid.csv ({len(id_val):,} dòng) | {out["time_s"] / 60:.1f} phút')
    return out


def stage_final(feats: list[str], valid_log: dict) -> dict:
    t_all = time.time()
    df = load(FINAL_WEEKS, feats)
    str_feats = [c for c in feats if df.schema[c] == pl.String]
    enc = E.fit_encoder(df.select(str_feats), feats)
    enc['n_train'] = df.height
    X, y = E.transform(df, enc), df['target'].to_numpy().astype(np.int8)
    n_final, n_fit = df.height, int(valid_log['n_fit'])
    del df; gc.collect()
    names, cats = enc['out_feats'], enc['cat_cols']
    ratio = n_final / n_fit
    log(f'final | X {X.shape} | N_0_51 / N_0_39 = {n_final:,} / {n_fit:,} = {ratio:.4f}')

    (ART / 'final').mkdir(parents=True, exist_ok=True)
    E.save_encoder(enc, ART / 'final' / 'encoder.json')
    dtr = lgb.Dataset(X, label=y, feature_name=names, categorical_feature=cats,
                      params={'data_random_seed': DATA_SEED, 'verbosity': -1}, free_raw_data=False)

    out = {'n_final': n_final, 'ratio': ratio, 'seeds': {}}
    for s in SEEDS:
        t0 = time.time()
        n_iter = int(round(valid_log['seeds'][str(s)]['best_iter'] * ratio))
        b = lgb.train(params_for(s), dtr, num_boost_round=n_iter)
        b.save_model(str(ART / 'final' / f'lgb_s{s}.txt'))
        out['seeds'][s] = {'n_iter': n_iter, 'time_s': round(time.time() - t0, 1)}
        log(f'final | seed {s} | iter {n_iter} | {out["seeds"][s]["time_s"]:.0f}s')
        del b; gc.collect()
    out['time_s'] = round(time.time() - t_all, 1)
    log(f'final | xong {out["time_s"] / 60:.1f} phút')
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['valid', 'final', 'all'], required=True)
    a = ap.parse_args()

    opt = json.loads(OPT_JSON.read_text(encoding='utf-8'))['best_params']
    assert opt == OPT7, f'optuna_lgb08_best.json khác OPT7 đã chốt: {opt}'
    ART.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    feats = feature_list()
    (ART / 'feats.json').write_text(json.dumps(feats, ensure_ascii=False), encoding='utf-8')
    (ART / 'config.json').write_text(json.dumps(
        {'seeds': SEEDS, 'lgb_params': {**LGB_PARAMS, **OPT7}, 'data_random_seed': DATA_SEED,
         'early_stopping': EARLY_STOPPING, 'num_boost_round_max': NUM_BOOST_ROUND}, indent=2), encoding='utf-8')

    log_path = LOGS / 'train_log.json'
    L = json.loads(log_path.read_text(encoding='utf-8')) if log_path.exists() else {}
    L.update({'git_commit': git_commit(), 'lightgbm': lgb.__version__, 'polars': pl.__version__,
              'windows': {'fit': FIT_WEEKS, 'es': ES_WEEKS, 'valid': VALID_WEEKS, 'final': FINAL_WEEKS}})
    if a.stage in ('valid', 'all'):
        L['valid'] = stage_valid(feats)
        log_path.write_text(json.dumps(L, indent=2, default=str), encoding='utf-8')
        L = json.loads(log_path.read_text(encoding='utf-8'))      # khóa seed thành chuỗi như khi đọc lại
    if a.stage in ('final', 'all'):
        assert 'valid' in L, 'Chạy --stage valid trước (cần best_iter từng seed)'
        L['final'] = stage_final(feats, L['valid'])
        log_path.write_text(json.dumps(L, indent=2, default=str), encoding='utf-8')
    log(f'Log: {log_path}')


if __name__ == '__main__':
    main()


# Yêu cầu
Chấm bài V theo 8 tiêu chí C1–C8 (thang 0–4). Không chấm độ chính xác dự đoán.
Trả về JSON đúng dạng:
{"submission": "V",
  "scores": {"C1": {"score": 0, "evidence": "..."}, ..., "C8": {"score": 0, "evidence": "..."}},
  "serious_issues": ["..."],
  "summary": "3–5 câu"}