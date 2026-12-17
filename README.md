# Online Retail Customer Return Prediction

Dự án Machine Learning dự đoán khả năng khách hàng quay lại mua hàng trong tương lai dựa trên dữ liệu lịch sử giao dịch bán lẻ trực tuyến, kết hợp và so sánh hai thuật toán bắt buộc: **Decision Tree** và **Support Vector Machine (SVM)**.

---

## 1. Project Overview

Dự án xây dựng một pipeline hoàn chỉnh từ dữ liệu giao dịch thô (`transaction-level`) đến dự đoán hành vi mua lại ở cấp khách hàng (`customer-level`), chú trọng vào:
- Tính toàn vẹn dữ liệu (`RowID` traceability, không double-count).
- Tính nhất quán nghiệp vụ khi hợp nhất 5 module tiền xử lý.
- Ngăn chặn tuyệt đối rò rỉ dữ liệu (**Data Leakage**) ở cả bước tiền xử lý, tách tập thời gian và huấn luyện mô hình.
- Khả năng giải thích và đối chiếu định lượng giữa **Decision Tree** và **SVM**.

## 2. Problem Statement

Với tập khách hàng đã có ít nhất một giao dịch mua hàng hợp lệ trong giai đoạn lịch sử (**History Period**), bài toán đặt ra là:

> Khách hàng đó có phát sinh giao dịch mua hàng hợp lệ trong giai đoạn tiếp theo (**Prediction Period**) hay không?

Đây là bài toán **phân loại nhị phân (Binary Classification)** với nhãn `Return`:
- `Return = 1`: Khách hàng có mua hàng hợp lệ trong Prediction Period.
- `Return = 0`: Khách hàng đủ điều kiện quan sát nhưng không mua hàng hợp lệ trong Prediction Period.

## 3. Dataset Description

- **Nguồn:** UCI Online Retail Dataset (`01_data/raw/Online Retail.xlsx`).
- **Kích thước gốc:** `541,909` dòng × `8` cột (`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`).
- **Khoảng thời gian:** `2010-12-01 08:26:00` → `2011-12-09 12:50:00`.
- **Các vấn đề dữ liệu thô:**
  - `135,080` dòng thiếu `CustomerID`.
  - `5,268` bản sao trùng lặp hoàn toàn dư thừa (`4,879` nhóm, `10,147` dòng).
  - `9,288` dòng hóa đơn hủy (`InvoiceNo` bắt đầu bằng `C`, `Quantity < 0`).
  - `1,336` dòng `Quantity < 0` không phải hóa đơn `C` (điều chỉnh kho).
  - `3` dòng hóa đơn điều chỉnh nợ xấu (`InvoiceNo` bắt đầu bằng `A`).
  - `2,517` dòng có `UnitPrice <= 0` (`2,515` bằng `0`, `2` âm).
  - `2,946` dòng có `StockCode` không phải sản phẩm thật (`POST`, `DOT`, `M`, `C2`, `D`, `S`, `BANK CHARGES`, `AMAZONFEE`, `CRUK`, `B`, `GIFT_*`).

## 4. Project Objectives

1. Hợp nhất 5 module phân tích làm sạch thành một pipeline thống nhất, bảo toàn `RowID`, không double-count.
2. Kiểm chứng toàn vẹn dữ liệu đầu vào/ra bằng bộ kiểm tra tự động.
3. Tạo tập đặc trưng mức khách hàng với cơ chế **Temporal Split** chống Data Leakage.
4. Huấn luyện, tối ưu siêu tham số (CV chỉ trên train) và so sánh **Decision Tree** với **SVM**.
5. Lưu trữ đầy đủ tài liệu audit, từ điển đặc trưng, báo cáo đánh giá và bộ unit tests tự động.

## 5. Technology Stack

- **Ngôn ngữ:** Python 3.14
- **Xử lý dữ liệu:** `pandas`, `numpy`, `openpyxl`
- **Machine Learning:** `scikit-learn` (`DecisionTreeClassifier`, `SVC`, `StandardScaler`, `Pipeline`, `GridSearchCV`)
- **Kiểm thử:** `unittest` (standard library)

## 6. Repository Structure

```text
Machine_learning_project-main/
├── main.py                                  # Pipeline Data Cleaning & Validation hợp nhất
├── README.md                                # Tài liệu chính của dự án
├── 00_project_docs/
│   ├── AUDIT_REPORT.md                      # Báo cáo audit mã nguồn & dữ liệu
│   ├── RULES_TO_FINALIZE.md                 # Phân tích xung đột & bảng rule ưu tiên
│   ├── FEATURE_DICTIONARY.md                # Từ điển feature, cohort & giới hạn nhãn
│   ├── MODEL_EVALUATION.md                  # Đánh giá & so sánh 2 mô hình theo 8 tiêu chí
│   ├── MODEL_COMPARISON_REPORT.md           # Tóm tắt kết quả so sánh mô hình
│   └── FILE_MANIFEST.txt                    # Danh mục file toàn dự án
├── 01_data/
│   └── raw/
│       └── Online Retail.xlsx               # Dữ liệu gốc (chỉ đọc)
├── 02_cleaning/
│   ├── missing_customers.py                 # Phân tích thiếu CustomerID (R1..R6)
│   ├── cancellation.py                      # Phân tích hóa đơn hủy (C), điều chỉnh (A), điều chỉnh kho
│   ├── price_quantity.py                    # Phân tích giá, số lượng, log-IQR, Winsorization
│   ├── special_stockcode.py                 # Phân loại StockCode sản phẩm thật vs mã đặc biệt
│   └── duplicate_consistency.py             # Phát hiện exact duplicate & consistency flags
├── 03_reports/                              # Báo cáo CSV từng module & validation tổng hợp
├── 04_processed/                            # Dữ liệu sạch, khách vãng lai tách riêng, audit & summary
├── 05_feature_engineering/
│   ├── customer_features.py                 # Tạo dataset mức khách hàng & nhãn Return
│   ├── customer_dataset.csv                 # 3,612 khách hàng × 17 cột
│   ├── feature_summary.csv                  # Thống kê mô tả các feature
│   ├── label_cohort_summary.csv             # Thống kê mốc thời gian & cohort
│   └── feature_correlation.csv              # Ma trận tương quan giữa các feature
├── 06_modeling/
│   ├── common.py                            # FEATURE_COLS, train/test split, metrics, confusion matrix
│   ├── evaluate_compare.py                  # Chạy & so sánh Decision Tree vs SVM
│   ├── decision_tree/decision_tree.py       # DecisionTreeClassifier + GridSearchCV
│   └── svm/svm.py                           # Pipeline(StandardScaler + SVC) + GridSearchCV
├── 07_results/
│   ├── evaluation_results.csv               # Bảng so sánh kết quả Test
│   ├── confusion_matrix/                    # Ma trận nhầm lẫn của 2 mô hình
│   └── figures/                             # Feature importance & Decision Tree rules
└── tests/
    └── test_pipeline.py                     # Unit & integration tests tự động
```

## 7. Data Analysis

Chi tiết đối chiếu 5 module trên dữ liệu gốc được ghi nhận tại [AUDIT_REPORT.md](00_project_docs/AUDIT_REPORT.md) và [RULES_TO_FINALIZE.md](00_project_docs/RULES_TO_FINALIZE.md). Các xung đột chính đã được giải quyết:
- **`PADS` (4 dòng):** Thống nhất là sản phẩm thật (`SAN_PHAM_NGOAI_MAU`); dòng giá `0.000` bị loại ở bước kiểm tra giá.
- **`DCGS*` (45 dòng):** Thống nhất là sản phẩm thật (`SAN_PHAM_NGOAI_MAU`), nhưng 45/45 dòng thiếu `CustomerID` nên không vào tập modeling khách hàng.
- **`Cancellation + SpecialCode` (584 dòng):** Ưu tiên loại `REMOVE_NON_PRODUCT_CODE` trước `Cancellation`.
- **`Duplicate + lỗi khác` (71 nhóm):** Loại bản sao dư (`REMOVE_AS_EXACT_DUPLICATE_EXTRA`); dòng đại diện tiếp tục kiểm tra các rule nghiệp vụ thay vì giữ máy móc.
- **`FREE_GIFT` (40 dòng có `CustomerID`, `UnitPrice = 0`):** Ghi nhận vào `03_reports/review_cases_report.csv` và loại khỏi tập tính tần suất mua (`REMOVE_ZERO_PRICE`).

## 8. Data Cleaning

5 module trong `02_cleaning/` cung cấp hàm `analyze_*` gắn cờ theo `RowID` mà **không tự ý xóa dòng nối tiếp nhau**:
- `missing_customers.py`: `analyze_missing_customers()`
- `cancellation.py`: `analyze_cancellations()`
- `price_quantity.py`: `analyze_price_quantity(..., fit_mask=...)`
- `special_stockcode.py`: `analyze_special_stockcodes()`
- `duplicate_consistency.py`: `analyze_duplicates()`

## 9. Preprocessing Pipeline

Pipeline trong `main.py` thực thi theo luồng:

```text
Online Retail.xlsx
  → Schema Validation & RowID (= index + 2)
  → Run 5 Analysis Modules (fit thresholds ONLY on History Period <= 2011-09-30)
  → Merge Flags on RowID (1-to-1)
  → Apply Priority Cleaning Rules
  → FinalDecision + FinalReason (zero double-count)
  → Post-Cleaning Validation (14 checks)
  → Atomic Write Outputs (04_processed/* & 03_reports/*)
```

Mỗi dòng nhận một `FinalDecision` thống nhất trong `{KEEP, KEEP_AS_DUPLICATE_REPRESENTATIVE, KEEP_SEPARATELY, REMOVE_AS_EXACT_DUPLICATE_EXTRA, REMOVE}`:
- `KEEP` (`394,819`) + `KEEP_AS_DUPLICATE_REPRESENTATIVE` (`4,836`) = **`399,655` dòng** lưu tại `04_processed/cleaned_transactions.csv` (`391,151` bán hợp lệ + `8,504` hủy đơn).
- `KEEP_SEPARATELY` = **`131,387` dòng** bán vãng lai hợp lệ thiếu `CustomerID`, lưu riêng tại `04_processed/anonymous_transactions.csv`.
- `REMOVE` (`5,599`) + `REMOVE_AS_EXACT_DUPLICATE_EXTRA` (`5,268`) = **`10,867` dòng** loại bỏ.
- Tổng: `399,655 + 131,387 + 10,867 = 541,909` dòng gốc.

## 10. Data Validation

Kết quả kiểm tra sau làm sạch (`03_reports/before_after_comparison.csv`):

| Metric | Before | After | Difference | Status |
|---|---:|---:|---:|---|
| Input Rows | 541,909 | 541,909 | 0 | PASS |
| Kept Rows (Customer-level Modeling) | 0 | 399,655 | +399,655 | PASS |
| Kept Separately (Anonymous Sales) | 0 | 131,387 | +131,387 | PASS |
| Removed Rows (Total) | 0 | 10,867 | +10,867 | PASS |
| RowID Count (Audit) | 541,909 | 541,909 | 0 | PASS |
| Exact Duplicate Extra Rows | 5,268 | 0 | -5,268 | PASS |
| Missing CustomerID Rows | 135,080 | 0 | -135,080 | PASS |
| Invalid Quantity Rows (0 or Non-C < 0) | 1,336 | 0 | -1,336 | PASS |
| Invalid UnitPrice Rows (<= 0) | 2,517 | 0 | -2,517 | PASS |
| Non-Product StockCode Rows | 2,946 | 0 | -2,946 | PASS |
| Unique Customers | 4,372 | 4,361 | -11 | INFO |
| Unique Invoices | 25,900 | 21,781 | -4,119 | INFO |
| Unique StockCodes | 4,070 | 3,676 | -394 | INFO |
| Total Net Revenue (TotalSpent) | 9,747,747.93 | 8,265,476.93 | -1,482,271.00 | INFO |

## 11. Customer-level Aggregation

Từ `399,655` dòng sạch (`4,361` khách hàng), `05_feature_engineering/customer_features.py` chọn cohort gồm **`3,612` khách hàng** có ít nhất 1 giao dịch mua hợp lệ trong History Period (`<= 2011-09-30 23:59:59`):
- Loại `35` khách hàng chỉ có đơn hủy trong History Period.
- Loại `714` khách hàng mới chỉ xuất hiện ở Prediction Period.

## 12. Feature Engineering

Chi tiết định nghĩa và kiểm tra tương quan xem tại [FEATURE_DICTIONARY.md](00_project_docs/FEATURE_DICTIONARY.md):
- **11 đặc trưng đưa vào mô hình (`FEATURE_COLS`):** `Recency`, `Frequency`, `Monetary`, `TotalQuantity`, `UniqueProducts`, `AverageOrderValue`, `AverageQuantityPerInvoice`, `CustomerTenureDays`, `CancellationCount`, `ReturnCount`, `IsUK`.
- Các cột `NumberOfInvoices` ($r = 0.985$ với `Frequency`), `GrossMonetary` ($r = 0.998$ với `Monetary`) và `Monetary_capped` ($r = 0.9799$ với `Monetary`) được tạo trong `customer_dataset.csv` nhưng loại khỏi `FEATURE_COLS` để tránh trùng lặp thông tin.

## 13. Return Label Definition

- **History Period:** `2010-12-01 08:26:00` → `2011-09-30 23:59:59` (`303.65` ngày, `268,701` dòng sạch).
- **Prediction Period:** `2011-10-01 00:00:00` → `2011-12-09 12:50:00` (`69.53` ngày, `130,954` dòng sạch).
- **Phân bố nhãn (`3,612` khách hàng):**
  - `Return = 1`: `1,837` (`50.86%`)
  - `Return = 0`: `1,775` (`49.14%`)

## 14. Data Leakage Prevention

1. **Cleaning & Winsorize:** `qty_extreme = 20,736.0`, `qty_high = 498.83`, `val_extreme = 1,393.29`, `spent_cap = 900.88` và median price của từng `StockCode` chỉ fit trên History Period (`<= 2011-09-30`).
2. **Temporal Feature/Label Split:** Toàn bộ 11 feature đầu vào chỉ dùng dữ liệu History Period; nhãn `Return` chỉ dùng dữ liệu Prediction Period.
3. **Model Preprocessing:** Chia Train/Test (`80/20`, `stratify=y`, `random_state=42`); `StandardScaler` của SVM nằm trong `sklearn.pipeline.Pipeline`, chỉ fit trên từng fold train của CV và trên `X_train`; tập Test (`723` mẫu) chỉ dùng để đánh giá cuối cùng.

## 15. Decision Tree

- Script: `06_modeling/decision_tree/decision_tree.py` (`DecisionTreeClassifier(criterion="entropy", random_state=42)`).
- 5-fold `GridSearchCV` (scoring `f1`, trên tập Train `2,889` mẫu).
- Tham số tối ưu: `{'class_weight': None, 'max_depth': 6, 'min_samples_leaf': 5, 'min_samples_split': 20}`.
- 4 đặc trưng quan trọng nhất: `Frequency` (`0.4494`), `CustomerTenureDays` (`0.1411`), `UniqueProducts` (`0.1279`), `Recency` (`0.1083`).

## 16. SVM

- Script: `06_modeling/svm/svm.py` (`Pipeline([("scaler", StandardScaler()), ("svc", SVC(random_state=42))])`).
- 5-fold `GridSearchCV` thử cả `linear` và `rbf` kernel với `C` và `class_weight`.
- Tham số tối ưu: `{'svc__C': 10.0, 'svc__class_weight': None, 'svc__gamma': 'scale', 'svc__kernel': 'rbf'}`.

## 17. Evaluation Metrics

- `Accuracy`, `Precision`, `Recall`, `F1-score`, `Balanced Accuracy`, `ROC-AUC`, `Confusion Matrix`, `Train_F1`, `Overfit_Gap_F1`, `TrainTimeSec`.
- Tỷ lệ lớp gần cân bằng (`50.86%` / `49.14%`), không cần oversampling/SMOTE.

## 18. Model Comparison

Kết quả trên tập Test (`723` khách hàng, từ `07_results/evaluation_results.csv`):

| Model | Accuracy | Precision | Recall | F1 | Balanced Accuracy | ROC-AUC | Train F1 | Overfit Gap (F1) | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Decision Tree** | 0.6750 | 0.7152 | 0.6005 | 0.6529 | 0.6763 | 0.7261 | 0.6875 | +0.0346 | 12.79 |
| **SVM (`StandardScaler + SVC`)** | **0.7054** | **0.7460** | **0.6386** | **0.6881** | **0.7066** | **0.7554** | 0.6839 | **-0.0042** | **10.74** |

Chi tiết phân tích 8 tiêu chí xem tại [MODEL_EVALUATION.md](00_project_docs/MODEL_EVALUATION.md).

## 19. How to Install

```powershell
python -m pip install pandas numpy openpyxl scikit-learn
```

## 20. How to Run

Chạy lần lượt từ thư mục gốc `Machine_learning_project-main/`:

```powershell
# 1. Data Cleaning & Validation
python main.py

# 2. Customer-level Feature Engineering & Temporal Split
python 05_feature_engineering\customer_features.py

# 3. Huấn luyện, đánh giá & so sánh Decision Tree vs SVM
python 06_modeling\evaluate_compare.py

# 4. Chạy bộ Unit & Integration Tests
python -m unittest discover -s tests -v
```

## 21. Project Results

- **Cleaning:** `541,909` dòng gốc → `399,655` dòng modeling sạch + `131,387` dòng vãng lai tách riêng + `10,867` dòng loại bỏ (10/10 kiểm tra toàn vẹn đạt `PASS`).
- **Cohort:** `3,612` khách hàng (`1,837` `Return=1`, `1,775` `Return=0`), `0` giá trị thiếu.
- **Mô hình tốt nhất về hiệu năng tổng thể:** **SVM (`StandardScaler + SVC`, RBF kernel)** với `F1 = 0.6881`, `Balanced Accuracy = 0.7066`, `ROC-AUC = 0.7554`, không overfit (`Overfit_Gap_F1 = -0.0042`).
- **Mô hình giải thích nghiệp vụ:** **Decision Tree** cung cấp tập luật rõ ràng tại `07_results/figures/decision_tree_rules.txt`.

## 22. Limitations

1. **Right-censoring cuối dataset:** Dữ liệu kết thúc giữa ngày `2011-12-09 12:50:00` (chỉ có `69.53` ngày cho Prediction Period và không phủ hết mùa mua sắm tháng 12).
2. **Giới hạn thông tin nhân khẩu học / marketing:** Dataset chỉ có thông tin giao dịch và quốc gia (`91%` UK), không có dữ liệu nhân khẩu học, kênh tiếp thị hay danh mục sản phẩm chuẩn hóa.
3. **Tính thời vụ (Seasonality):** History Period (`10` tháng) và Prediction Period (`~2.3` tháng quý IV) khác nhau về mùa vụ; đánh giá bằng random stratified split trong cùng một cohort thời gian chưa kiểm chứng khả năng tổng quát sang năm tài chính kế tiếp.

## 23. Future Improvements

- Bổ sung **Rolling-origin / Expanding-window Temporal Validation** qua nhiều mốc cutoff khác nhau.
- Khai thác đặc trưng văn bản từ `Description` (TF-IDF / nhóm sản phẩm) và đặc trưng xu hướng chi tiêu theo tháng (`trend slope`).
- Thử nghiệm thêm các mô hình ensemble (Random Forest, Gradient Boosting) làm baseline tham chiếu bên cạnh Decision Tree và SVM.

## 24. Project Progress

### Completed
- [x] Repository Audit (`00_project_docs/AUDIT_REPORT.md`)
- [x] Rule Conflict Resolution (`00_project_docs/RULES_TO_FINALIZE.md`)
- [x] Refactored 5 Cleaning Modules + Unified `main.py`
- [x] Post-Cleaning Validation (`03_reports/before_after_comparison.csv`)
- [x] Customer-level Feature Engineering & Leakage Prevention (`05_feature_engineering/customer_features.py`, `FEATURE_DICTIONARY.md`)
- [x] Decision Tree & SVM Training + 5-fold CV + Balanced Accuracy (`06_modeling/*`)
- [x] Model Evaluation & Comparison (`07_results/*`, `MODEL_EVALUATION.md`, `MODEL_COMPARISON_REPORT.md`)
- [x] Documentation & README Synchronization
- [x] Automated Unit & Integration Tests (`tests/test_pipeline.py`)

### In Progress
- Không có hạng mục đang dang dở.

### Not Started
- Triển khai các hướng mở rộng ở Mục 23 (Rolling-origin validation, NLP trên `Description`).
