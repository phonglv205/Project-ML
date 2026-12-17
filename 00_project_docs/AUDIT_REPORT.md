# BÁO CÁO AUDIT TOÀN BỘ REPOSITORY (PHASE 1)

**Ngày thực hiện audit:** 2026-12-17  
**Phạm vi:** Toàn bộ mã nguồn Python, báo cáo CSV, dataset gốc (`Online Retail.xlsx`), pipeline xử lý, feature engineering, modeling và tài liệu dự án.  
**Nguyên tắc:** Mọi số liệu trong báo cáo đều được đối chiếu trực tiếp từ code và dữ liệu thực tế trên `01_data/raw/Online Retail.xlsx` (`541,909` dòng × `8` cột, khoảng thời gian `2010-12-01 08:26:00` → `2011-12-09 12:50:00`).

---

## 1. Tổng quan cấu trúc repository kiểm tra

| Thành phần | Đường dẫn | Vai trò thực tế |
|---|---|---|
| Dữ liệu gốc | `01_data/raw/Online Retail.xlsx` | Dataset UCI Online Retail (`541,909` dòng, `8` cột) |
| Module làm sạch 1 | `02_cleaning/missing_customers.py` | Phân tích và phân loại dòng thiếu `CustomerID` (`R1..R6`) |
| Module làm sạch 2 | `02_cleaning/cancellation.py` | Phân loại hóa đơn hủy (`C`), điều chỉnh kho (`Quantity < 0` không `C`), mua hợp lệ |
| Module làm sạch 3 | `02_cleaning/price_quantity.py` | Kiểm tra `UnitPrice <= 0`, `Quantity <= 0`, `Extreme Qty` (`log-IQR`), `TotalSpent` |
| Module làm sạch 4 | `02_cleaning/special_stockcode.py` | Phân loại `StockCode` sản phẩm thật vs phí/chiết khấu/voucher/điều chỉnh |
| Module làm sạch 5 | `02_cleaning/duplicate_consistency.py` | Phát hiện exact duplicate (8 cột gốc), gắn `DuplicateGroupID`, `RepeatCount`, cờ consistency |
| Pipeline chính | `main.py` | Hợp nhất quy tắc làm sạch, tạo `cleaned_transactions.csv` |
| Báo cáo tiền xử lý | `03_reports/*.csv` | 7 file báo cáo CSV từ các module độc lập |
| Dữ liệu sau làm sạch | `04_processed/*.csv` | `cleaned_transactions.csv`, `cleaning_before_after.csv`, `cleaning_removal_summary.csv` |
| Feature Engineering | `05_feature_engineering/customer_features.py` | Aggregate mức khách hàng theo `cutoff = 2011-09-30 23:59:59`, tạo nhãn `Return` |
| Modeling & Eval | `06_modeling/*.py` | `common.py`, `decision_tree/decision_tree.py`, `svm/svm.py`, `evaluate_compare.py` |
| Kết quả mô hình | `07_results/*` | `evaluation_results.csv`, confusion matrices, feature importance, decision tree rules |
| Tài liệu | `README.md`, `00_project_docs/*` | Ngữ cảnh dự án, danh mục file, đối chiếu rule, báo cáo mô hình |

---

## 2. Chi tiết Audit từng file & các vấn đề phát hiện

### 2.1. `02_cleaning/missing_customers.py`
- **Chức năng thực tế:** Tách tập có `CustomerID` (`known = 406,829`) và thiếu `CustomerID` (`unidentified = 135,080`); gán `missing_reason` (`R1..R6`) và xuất `missing_customers_report.csv`.
- **Lỗi / Mâu thuẫn phát hiện:**
  1. **Xung đột `PADS` (Mức độ: Trung bình):** `NON_PRODUCT_CODES` chứa `"PADS"`, phân loại `PADS` là `R4_NON_PRODUCT_CODE` nếu thiếu `CustomerID`, mâu thuẫn với `special_stockcode.py` và `duplicate_consistency.py` (coi `PADS` là sản phẩm thật `SAN_PHAM_NGOAI_MAU`). Trên dữ liệu gốc cả 4 dòng `PADS` đều có `CustomerID`, nhưng rule vẫn cần thống nhất.
  2. **Thiếu chuẩn hóa chuỗi & `GIFT_*` (Mức độ: Thấp):** `StockCode` chỉ `.str.upper()` mà không `.str.strip()`; `InvoiceNo` không `.str.strip().str.upper()`; `NON_PRODUCT_CODES` không bắt tiền tố `GIFT_*`.
  3. **Thiếu `RowID` khi chạy độc lập (Mức độ: Trung bình):** Không sinh/giữ cột `RowID` (= `index + 2`) và `save_clean` / `save_unidentified` xuất CSV không có `utf-8-sig`.
- **Hướng khắc phục:** Chuẩn hóa chuỗi (`strip().upper()`), bỏ `PADS` khỏi `NON_PRODUCT_CODES`, hỗ trợ `GIFT_` prefix, bổ sung hàm `analyze_missing_customers(df)` trả về flags theo `RowID` mà không tự ý xóa dòng.
- **Trạng thái sau khi sửa:** Đã khắc phục trong Phase 3.

### 2.2. `02_cleaning/cancellation.py`
- **Chức năng thực tế:** Phân loại `Huy_Don_Hoan_Tra` (`C` và `Quantity < 0`), `Dieu_Chinh_Kho` (không `C` và `Quantity < 0`), `Mua_Hang_Hop_Le` (không `C` và `Quantity > 0`), và xuất `cancellation_report.csv`.
- **Lỗi / Mâu thuẫn phát hiện:**
  1. **Tự ý lọc bỏ dòng khi chạy pipeline nối tiếp (Mức độ: Cao):** `classify_and_filter_cancellations()` tự lọc DataFrame và không trả về `RowID`.
  2. **Chưa tách riêng hóa đơn điều chỉnh `A*` (Mức độ: Trung bình):** 3 dòng `A563185`, `A563186`, `A563187` (`StockCode = 'B'`, `Description = 'Adjust bad debt'`, `Quantity = 1`, `UnitPrice = ±11062.06`) có `Quantity > 0` và không bắt đầu bằng `C` nên bị phân loại nhầm là `Mua_Hang_Hop_Le` trong `cancellation.py`.
  3. **Chuẩn hóa `InvoiceNo` thiếu `.upper()` (Mức độ: Thấp).**
- **Hướng khắc phục:** Bổ sung `analyze_cancellations(df)` gắn `RowID` và các cờ `IsCancellation`, `IsAdjustmentInvoice`, `IsStockAdjustment`, `TransactionType` mà không làm mất dòng gốc; tách riêng hóa đơn `A*`.
- **Trạng thái sau khi sửa:** Đã khắc phục trong Phase 3.

### 2.3. `02_cleaning/price_quantity.py`
- **Chức năng thực tế:** Phân loại 10 nhóm giá/số lượng (`NEGATIVE_PRICE`, `ZERO_QTY`, `STOCK_ADJUSTMENT`, `FREE_GIFT`, `ZERO_PRICE_ENTRY`, `SPECIAL_CODE`, `EXTREME_QTY`, `CANCEL_RETURN`, `NEG_QTY_OTHER`, `NORMAL_SALE`), tính `TotalSpent`, `TotalSpent_capped`, các cờ `FLAG_*` và xuất `price_quantity_report.csv`.
- **Lỗi / Mâu thuẫn phát hiện:**
  1. **Xung đột `is_special_code` với `special_stockcode.py` (Mức độ: Cao):** Dùng regex `^\d{5}` nên coi cả `PADS` (4 dòng) và `DCGS*` (45 dòng) là `SPECIAL_CODE`, đồng thời có thể nhận nhầm mã bất kỳ bắt đầu bằng 5 chữ số.
  2. **Dead code ở `FREE_GIFT` (Mức độ: Thấp):** `ACTION["FREE_GIFT"]` bắt đầu bằng `"Loại"` nên bị xóa khỏi `df_clean`, khiến dòng xử lý `FREE_GIFT` trong `compute_total_spent()` không bao giờ chạy khi gọi qua `clean_price_quantity()`.
  3. **Nguy cơ Data Leakage ở ngưỡng thống kê (Mức độ: Cao):** `log_iqr_fence`, `winsor_q` (`TotalSpent_capped`) và `StockCode` median price (`FLAG_PRICE_SUSPECT`) được tính trên **toàn bộ dữ liệu** thay vì chỉ trên History Period (`<= cutoff`). Trên dữ liệu thực tế: `qty_extreme` trên toàn dataset là `14,641.0` trong khi chỉ trên History Period là `20,736.0`; `winsor_cap` thay đổi từ `834.74` thành `896.78`.
  4. **Không gắn `RowID` khi chạy độc lập (Mức độ: Trung bình).**
- **Hướng khắc phục:** Dùng bộ phân loại `StockCode` thống nhất từ `special_stockcode.py`; cho phép truyền `fit_mask` (chỉ History Period) khi tính ngưỡng `log_iqr_fence`, `spent_cap` và median price để chống Data Leakage; bổ sung hàm `analyze_price_quantity(df, ...)` giữ nguyên toàn bộ `RowID`.
- **Trạng thái sau khi sửa:** Đã khắc phục trong Phase 3 & Phase 5.

### 2.4. `02_cleaning/special_stockcode.py`
- **Chức năng thực tế:** Phân loại `StockCode` theo từ điển mã đặc biệt (`POST`, `DOT`, `C2`, `AMAZONFEE`, `BANK CHARGES`, `CRUK`, `D`, `M`, `B`, `S`, `PADS`), tiền tố (`GIFT_`, `DCGS`) và regex sản phẩm `^\d{5}[A-Z]{0,2}$`.
- **Lỗi / Mâu thuẫn phát hiện:**
  1. **Kiểm tra thực tế trên `Online Retail.xlsx`:** Tất cả 4 dòng `PADS` có mô tả `"PADS TO MATCH ALL CUSHIONS"` (đều có `CustomerID`, 3 dòng giá `0.001`, 1 dòng giá `0.000`); tất cả 45 dòng `DCGS*` là mã hàng hóa Dotcomgiftshop (như `BOYS PARTY BAG`, `GIRLS PARTY BAG`, `SUNJAR LED NIGHT LIGHT`, `BOXED GLASS ASHTRAY`...) nhưng `100% (45/45)` thiếu `CustomerID`. Do đó giữ `PADS` và `DCGS*` là `SAN_PHAM_NGOAI_MAU` là hợp lý về mặt nghiệp vụ.
  2. **Thiếu `RowID` và tham số chuẩn hóa khi tích hợp pipeline (Mức độ: Thấp).**
- **Hướng khắc phục:** Bổ sung `analyze_special_stockcodes(df)` bảo toàn `RowID` và xuất cờ `IsProduct`, `IsNonProductCode`, `StockCodeGroup`.
- **Trạng thái sau khi sửa:** Đã khắc phục trong Phase 3.

### 2.5. `02_cleaning/duplicate_consistency.py`
- **Chức năng thực tế:** Phát hiện exact duplicate theo 8 cột gốc (`keep=False`), tạo `DuplicateGroupID`, `RepeatCount`, `IsRepresentative`, và gắn cờ consistency (`MissingCustomer`, `Cancellation`, `NegativeQtyNonCancellation`, `InvalidPrice`, `SpecialCode`, `ExtremeQuantity`).
- **Lỗi / Mâu thuẫn phát hiện:**
  1. **Trùng lặp và lệch rule với `special_stockcode.py` (Mức độ: Trung bình):** Hardcode `GIFT_0001_10..50` thay vì kiểm tra tiền tố `GIFT_`, và tự viết lại `calculate_extreme_quantity_mask` (không loại hóa đơn `A*` khỏi `normal_base`).
  2. **Cảnh báo `FutureWarning` ở `fillna("<NA>")` (Mức độ: Thấp):** Pandas cảnh báo downcasting object dtype trên dòng 152.
- **Hướng khắc phục:** Dùng chung logic phân loại `StockCode` và loại trừ hóa đơn `A*` trong `normal_base`; sửa cách tạo key duplicate tránh `FutureWarning`; cung cấp hàm trả về đầy đủ flags theo `RowID` cho `main.py` sử dụng trực tiếp.
- **Trạng thái sau khi sửa:** Đã khắc phục trong Phase 3.

### 2.6. `main.py`
- **Chức năng thực tế:** Đọc `Online Retail.xlsx`, gán `RowID`, tính toán quy tắc ưu tiên để xuất `cleaned_transactions.csv`, `cleaning_before_after.csv`, `cleaning_removal_summary.csv`.
- **Lỗi / Mâu thuẫn phát hiện:**
  1. **Load module nhưng không dùng (`Dead imports`) (Mức độ: Nghiêm trọng về kiến trúc):** Dòng 32 (`m2 = cancellation.py`) và dòng 35 (`m5 = duplicate_consistency.py`) được load nhưng **không hề được gọi**; `main.py` tự viết lại logic duplicate và cancellation inline!
  2. **Thiếu thông tin truy vết Duplicate trong output (Mức độ: Cao):** Không lưu `DuplicateGroupID`, `RepeatCount`, `IsRepresentative` và không phân biệt `KEEP_AS_DUPLICATE_REPRESENTATIVE` / `REMOVE_AS_EXACT_DUPLICATE_EXTRA` / `KEEP_SEPARATELY` (cho khách vãng lai hợp lệ `R6_ANONYMOUS_SALE`).
  3. **Data Leakage khi tính ngưỡng trên toàn bộ 12 tháng (Mức độ: Nghiêm trọng):** `qty_extreme_thr`, `qty_high_thr`, `val_extreme_thr`, `spent_cap` (`TotalSpent_capped`) và `med_price` (`FLAG_PRICE_SUSPECT`) đều tính trên toàn bộ dữ liệu gồm cả Prediction Period (`> 2011-09-30`).
  4. **Thiếu schema check, logging, ghi file an toàn, validation tự động và thiếu các báo cáo bắt buộc (Mức độ: Cao):** Thiếu `04_processed/cleaning_summary.csv`, `04_processed/cleaning_audit.csv`, `03_reports/before_after_comparison.csv`, `03_reports/final_decision_summary.csv`.
- **Hướng khắc phục:** Refactor `main.py` thực sự gọi cả 5 module cleaning theo kiến trúc `RowID -> 5 Analysis Modules -> Merge Flags -> Final Rules (fit ngưỡng chỉ trên History Period) -> Validation -> Atomic Write`, bổ sung logging và đầy đủ báo cáo theo Phần 4 & 5.
- **Trạng thái sau khi sửa:** Đã khắc phục trong Phase 3 & Phase 4.

### 2.7. `05_feature_engineering/customer_features.py`
- **Chức năng thực tế:** Chia `cleaned_transactions.csv` theo `cutoff = 2011-09-30 23:59:59`, tính các đặc trưng mức khách hàng trong History Period và nhãn `Return` (0/1) trong Prediction Period.
- **Lỗi / Mâu thuẫn phát hiện:**
  1. **Thiếu `NumberOfInvoices` và phân tích trùng lặp/tương quan feature (Mức độ: Trung bình):** Phần 6 yêu cầu xem xét `NumberOfInvoices` và `Country`; `customer_features.py` mới có `Frequency` (số hóa đơn mua) mà chưa có `NumberOfInvoices` (tổng số hóa đơn cả mua và hủy).
  2. **Tên cột `ReturnCount` dễ gây nhầm lẫn với biến mục tiêu `Return` (Mức độ: Trung bình):** `ReturnCount` đang đếm số dòng giao dịch hủy (`hist_cancels` row count) trong History Period, dễ bị hiểu nhầm với target `Return` (mua lại ở tương lai).
  3. **Thiếu báo cáo định nghĩa nhãn, kiểm duyệt cuối kỳ (`2011-12-09 12:50:00`) và cohort bị loại (`35` khách hàng chỉ có đơn hủy ở History Period, `714` khách hàng mới ở Prediction Period) (Mức độ: Cao).**
  4. **Dùng `TotalSpent_capped` từ `main.py` vốn trước đây bị leak theo toàn bộ dataset (Mức độ: Cao):** Sau khi `main.py` tính `winsor_cap` chỉ trên History Period, `Monetary_capped` hết leakage.
- **Hướng khắc phục:** Bổ sung `NumberOfInvoices`, chuẩn hóa tài liệu `00_project_docs/FEATURE_DICTIONARY.md`, kiểm tra tương quan/VIF hoặc ma trận tương quan giữa các feature trùng thông tin, xuất báo cáo kiểm tra cohort & censoring.
- **Trạng thái sau khi sửa:** Đã khắc phục trong Phase 5.

### 2.8. `06_modeling/*` (`common.py`, `decision_tree.py`, `svm.py`, `evaluate_compare.py`) & `00_project_docs/MODEL_COMPARISON_REPORT.md`
- **Chức năng thực tế:** Chia train/test `80/20` (`stratify=y`, `random_state=42`), chạy 5-fold `GridSearchCV` (scoring `f1`) cho Decision Tree và `Pipeline(StandardScaler + SVC)`, xuất metrics, confusion matrix, rules, feature importance.
- **Lỗi / Mâu thuẫn phát hiện:**
  1. **Thiếu `Balanced Accuracy` và thời gian huấn luyện (`TrainTimeSec`) (Mức độ: Cao):** Bắt buộc trong Phần 9 & 10 nhưng `common.py` và `evaluate_compare.py` chưa tính.
  2. **Mâu thuẫn số liệu giữa `MODEL_COMPARISON_REPORT.md` và kết quả chạy thực tế (Mức độ: Cao):** `MODEL_COMPARISON_REPORT.md` ghi Decision Tree `Accuracy = 0.6777, F1 = 0.6714, ROC-AUC = 0.7400`, trong khi chạy thực tế trên `scikit-learn 1.10.0` cho `Accuracy = 0.6750, F1 = 0.6529, ROC-AUC = 0.7261`.
  3. **Thiếu báo cáo phân tích `Class Imbalance` và `00_project_docs/MODEL_EVALUATION.md` (Mức độ: Trung bình).**
  4. **Chưa có bộ unit tests tự động (Mức độ: Cao):** Chưa có thư mục `tests/` kiểm tra 12 hạng mục của Phần 12.
- **Hướng khắc phục:** Bổ sung `balanced_accuracy_score`, `TrainTimeSec`, kiểm tra phân bố lớp trước khi train, cập nhật `00_project_docs/MODEL_EVALUATION.md` và `MODEL_COMPARISON_REPORT.md` bằng số liệu chạy thực tế, viết bộ unit tests toàn diện.
- **Trạng thái sau khi sửa:** Đã khắc phục trong Phase 6, 7 & 9.

### 2.9. `README.md` và `00_project_docs/*`
- **Lỗi / Mâu thuẫn phát hiện:** `README.md` dài 1,286 dòng nhưng còn ở dạng bản ghi kế hoạch ban đầu trước khi có code hoàn chỉnh: Section XXVI đánh dấu `[ ] Viết main.py`, `[ ] Decision Tree`, `[ ] SVM` là chưa xong dù code đã tồn tại; mục `XXIV` và `XXV` cấu trúc thư mục chưa đồng bộ đầy đủ với `04_processed/*`, `05_feature_engineering/*`, `06_modeling/*`, `07_results/*`.
- **Hướng khắc phục:** Viết lại `README.md` chuẩn hóa theo cấu trúc 24 mục (Phần 11), đồng bộ tuyệt đối với code và kết quả chạy thực tế.
- **Trạng thái sau khi sửa:** Đã khắc phục trong Phase 8.
