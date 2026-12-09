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
