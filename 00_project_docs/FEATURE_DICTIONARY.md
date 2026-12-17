# TỪ ĐIỂN ĐẶC TRƯNG & ĐỊNH NGHĨA NHÃN (FEATURE DICTIONARY)

**Nguồn dữ liệu:** `04_processed/cleaned_transactions.csv` (`399,655` dòng giao dịch sạch, `4,361` khách hàng).  
**Script tạo:** `05_feature_engineering/customer_features.py`  
**Output:** `05_feature_engineering/customer_dataset.csv` (`3,612` khách hàng × `17` cột), `feature_summary.csv`, `label_cohort_summary.csv`, `feature_correlation.csv`.

---

## 1. Thiết lập Temporal Split & Điều kiện Cohort (Chống Data Leakage)

| Khoảng thời gian | Mốc bắt đầu | Mốc kết thúc | Thời lượng | Số dòng | Vai trò |
|---|---|---|---|---|---|
| **History Period** | `2010-12-01 08:26:00` | `2011-09-30 23:59:59` | `303.65` ngày | `268,701` | Tính toàn bộ feature đầu vào + fit các ngưỡng làm sạch/winsorize |
| **Prediction Period** | `2011-10-01 00:00:00` | `2011-12-09 12:50:00` | `69.53` ngày | `130,954` | Chỉ dùng để gán nhãn mục tiêu `Return` (`0/1`) |

### Điều kiện lựa chọn Cohort (`3,612` khách hàng)
- **Được đưa vào tập mẫu (`3,612` khách hàng):** Khách hàng có **ít nhất 1 giao dịch mua hợp lệ** (`~IsCancellation`) trong History Period.
- **Loại khỏi tập mẫu:**
  - `35` khách hàng **chỉ có giao dịch hủy (`IsCancellation = True`) trong History Period** (0 đơn mua trong kỳ lịch sử → không xác định được `Recency` mua hàng, `Frequency = 0`, chia cho 0 ở `AverageOrderValue`).
  - `714` khách hàng **mới chỉ xuất hiện trong Prediction Period** (`> 2011-09-30`) → không có lịch sử giao dịch trước cutoff để dự đoán *quay lại*.

### Định nghĩa nhãn `Return` & Giới hạn (Right-Censoring)
- `Return = 1` (`1,837` khách hàng, `50.86%`): khách hàng thuộc cohort có ít nhất 1 giao dịch mua hợp lệ (`~IsCancellation`) trong Prediction Period.
- `Return = 0` (`1,775` khách hàng, `49.14%`): khách hàng thuộc cohort nhưng không phát sinh giao dịch mua hợp lệ trong Prediction Period.
- **Giới hạn nhãn (Right-censoring):** Ngày cuối cùng `2011-12-09` chỉ có dữ liệu đến **`12:50:00`** (`1,632` dòng trên dữ liệu gốc), không phải trọn vẹn hết ngày và không bao phủ phần còn lại của tháng 12 (mùa cao điểm Giáng sinh). Một số khách hàng gắn nhãn `Return = 0` thực tế có thể quay lại sau `2011-12-09 12:50:00`.

---

## 2. Danh sách các cột trong `customer_dataset.csv`

| Tên cột | Nhóm | Khoảng thời gian | Công thức / Ý nghĩa | Đưa vào Model (`FEATURE_COLS`) |
|---|---|---|---|---|
| `CustomerID` | Định danh | History | Mã định danh duy nhất của khách hàng | Không (ID) |
| `Recency` | RFM | History | `(cutoff - LastPurchaseDate)` tính theo ngày | **Có** |
| `Frequency` | RFM | History | Số hóa đơn mua hợp lệ (`~IsCancellation`) duy nhất | **Có** |
| `NumberOfInvoices` | Bổ sung | History | Tổng số hóa đơn duy nhất gồm cả mua và hủy (`Frequency + CancellationCount`) | Không (trùng lặp với `Frequency`, $r = 0.9850$) |
| `Monetary` | RFM | History | Doanh thu ròng = $\sum \text{TotalSpent}$ (gồm cả giao dịch mua dương và hủy âm; có `3` khách hàng $< 0$ do hủy vượt mua trong kỳ) | **Có** |
| `GrossMonetary` | Bổ sung | History | Tổng tiền từ các dòng mua hợp lệ (`~IsCancellation`) | Không (trùng lặp với `Monetary`, $r = 0.9980$) |
| `Monetary_capped` | Bổ sung | History | Tổng `TotalSpent_capped` (winsorize ở percentile 99.9% fit chỉ trên History Period: `900.88`) | Không (trùng lặp với `Monetary`, $r = 0.9799$) |
| `TotalQuantity` | Hành vi mua | History | Tổng số lượng sản phẩm mua hợp lệ | **Có** |
| `UniqueProducts` | Đa dạng giỏ hàng | History | Số mã `StockCode` khác nhau đã mua hợp lệ | **Có** |
| `AverageOrderValue` | Hành vi mua | History | `GrossMonetary / Frequency` | **Có** |
| `AverageQuantityPerInvoice` | Hành vi mua | History | `TotalQuantity / Frequency` | **Có** |
| `CustomerTenureDays` | Thời gian gắn bó | History | `(LastPurchaseDate - FirstPurchaseDate)` tính theo ngày | **Có** |
| `CancellationCount` | Hủy/Trả | History | Số hóa đơn hủy (`C*`) duy nhất trong History Period | **Có** |
| `ReturnCount` | Hủy/Trả | History | Số dòng sản phẩm trong các hóa đơn hủy ở History Period *(lưu ý: đây là feature lịch sử, **không** phải nhãn tương lai `Return`)* | **Có** |
| `IsUK` | Địa lý | History | `1` nếu quốc gia phổ biến nhất của khách hàng là `United Kingdom`, ngược lại `0` | **Có** |
| `PrimaryCountry` | Địa lý | History | Tên quốc gia phổ biến nhất trong History Period | Không (đã mã hóa qua `IsUK`) |
| `Return` | **Target** | **Prediction** | `1` nếu có mua hợp lệ ở Prediction Period, ngược lại `0` | **Target (`y`)** |

---

## 3. Kiểm tra Missing Values, Outliers & Feature trùng lặp thông tin

1. **Missing values:** `0` giá trị thiếu trên toàn bộ `3,612` dòng × `17` cột (`assert not cust.isna().any().any()`).
2. **Feature trùng lặp thông tin (từ `05_feature_engineering/feature_correlation.csv`):**
   - `Frequency ↔ NumberOfInvoices`: $r = 0.9850$ → chỉ giữ `Frequency` và `CancellationCount` để tách riêng mua vs hủy.
   - `Monetary ↔ GrossMonetary`: $r = 0.9980$; `Monetary ↔ Monetary_capped`: $r = 0.9799$ → giữ `Monetary` (phản ánh doanh thu ròng thực tế).
   - `Monetary ↔ TotalQuantity`: $r = 0.9126$ → giữ cả hai trong `FEATURE_COLS` vì `TotalQuantity` đo khối lượng đơn vị sản phẩm còn `Monetary` đo giá trị tiền tệ; với `SVM`, `StandardScaler` xử lý khác biệt thang đo trong `Pipeline`.
3. **Outliers:** Các giá trị cực đoan bất thường (`|Quantity| > 20,736`) đã được loại ở bước cleaning; phân phối lệch phải mạnh ở `Monetary`, `TotalQuantity`, `Frequency` được xử lý tự nhiên qua ranh giới chia trục của Decision Tree và `StandardScaler` (chỉ fit trên train set) của SVM.
