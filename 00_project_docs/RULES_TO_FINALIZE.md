# PHASE 2 – PHÂN TÍCH & CHỐT QUY TẮC LÀM SẠCH DỮ LIỆU (RULES TO FINALIZE)

Tài liệu này chốt toàn bộ quy tắc hợp nhất cho 5 module trong `02_cleaning/` và pipeline `main.py` trên dữ liệu gốc `01_data/raw/Online Retail.xlsx` (**541.909 dòng**, khoảng thời gian `2010-12-01 08:26:00` → `2011-12-09 12:50:00`).

---

## 1. Đối chiếu Code vs. Report của 5 module làm sạch

| Module | Script (`02_cleaning/`) | Report (`03_reports/`) | Tổng dòng vào | Số liệu đối chiếu |
|---|---|---|---|---|
| 1. Missing Customers | `missing_customers.py` | `missing_customers_report.csv` | 541.909 | `known = 406.829`, `unidentified = 135.080` (`R1`: 3, `R2`: 1.454, `R3`: 383, `R4`: 769, `R5`: 1.019, `R6`: 131.452) |
| 2. Cancellation | `cancellation.py` | `cancellation_report.csv` | 541.909 | `Mua_Hang_Hop_Le = 531.285`, `Huy_Don_Hoan_Tra = 9.288`, `Dieu_Chinh_Kho = 1.336` |
| 3. Price & Quantity | `price_quantity.py` | `price_quantity_report.csv` | 541.909 | `clean = 536.425`, `removed = 5.484` (bao gồm `FREE_GIFT = 40`) |
| 4. Special StockCode | `special_stockcode.py` | `special_stockcode_report.csv` | 541.909 | `IsProduct = 538.963` (`SAN_PHAM`: 538.914, `SAN_PHAM_NGOAI_MAU`: 49), `Non-product = 2.946`, `KHONG_XAC_DINH = 0` |
| 5. Duplicate Consistency | `duplicate_consistency.py` | `duplicate_consistency_report_enhanced.csv`, `duplicate_group_summary.csv` | 541.909 | `4.879` nhóm, `10.147` dòng trong nhóm, `5.268` bản sao dư (`4.808` nhóm pure, `71` nhóm có cờ khác) |

---

## 2. Giải quyết 6 xung đột & trường hợp nghiệp vụ biên

| # | Vấn đề | Bằng chứng từ dữ liệu gốc | Quyết định chuẩn hóa |
|---|---|---|---|
| **A** | **`PADS`** | `4` dòng (`RowID` 157197, 279047, 358657, 359873), mô tả `"PADS TO MATCH ALL CUSHIONS"`, đều có `CustomerID`, `Quantity = 1` (3 dòng giá `0.001`, 1 dòng giá `0.000`). | Thống nhất giữa `missing_customers.py`, `price_quantity.py`, `special_stockcode.py`, `duplicate_consistency.py`: **`PADS` là sản phẩm thật (`SAN_PHAM_NGOAI_MAU`)**. Dòng giá `0.000` bị loại ở rule `UnitPrice == 0`. |
| **B** | **`DCGS...`** | `45` dòng (`16` mã `DCGS*`, gồm `DCGS0003..0076`, `DCGSSBOY`, `DCGSSGIRL`), mô tả là hàng hóa thật (túi tiệc, vòng cổ, đèn ngủ...); **45/45 dòng thiếu `CustomerID`**. | Công nhận **`DCGS*` là `SAN_PHAM_NGOAI_MAU`** (không phân loại nhầm vì không khớp `^\d{5}`). Các dòng hợp lệ (`Quantity > 0, UnitPrice > 0`) được tách vào nhóm `KEEP_SEPARATELY` (khách vãng lai), các dòng lỗi (`Quantity < 0, UnitPrice == 0`) bị `REMOVE`. |
| **C** | **`Cancellation + SpecialCode`** | `584` dòng vừa là hóa đơn `C` (`Quantity < 0`) vừa có `StockCode` không phải sản phẩm (`POST`, `M`, `D`, `AMAZONFEE`, `BANK CHARGES`, `CRUK`, `S`, `C2`, `DOT`). | **Ưu tiên `REMOVE_NON_PRODUCT_CODE` trước `Cancellation`**, vì phí dịch vụ/vận chuyển/chiết khấu/mẫu không phải hành vi mua-trả hàng hóa của khách hàng. |
| **D** | **`Missing Customer + Cancellation`** | `383` dòng vừa thiếu `CustomerID` vừa là hóa đơn `C` (`R3_CANCELLED`). | Mỗi `RowID` chỉ nhận **1 `FinalDecision`** và **1 `FinalReason`** theo thứ tự ưu tiên, không loại lặp hai lần. |
| **E** | **`Duplicate + các lỗi khác`** | Trong `4.879` nhóm duplicate (`10.147` dòng): `5.268` bản sao dư; `71` nhóm đồng thời có cờ lỗi khác (`85` dòng thiếu `CustomerID`, `69` dòng `Cancellation`, `10` dòng `InvalidPrice`, `8` dòng `SpecialCode`). | Bước 1: Tất cả bản sao dư (`not IsRepresentative`) nhận `FinalDecision = REMOVE_AS_EXACT_DUPLICATE_EXTRA`. Bước 2: Dòng đại diện (`IsRepresentative = True`) tiếp tục đi qua toàn bộ rule nghiệp vụ bên dưới: nếu bị loại hoặc tách riêng sẽ nhận `REMOVE` / `KEEP_SEPARATELY`; chỉ dòng đại diện hợp lệ cho mô hình mới nhận `KEEP_AS_DUPLICATE_REPRESENTATIVE` và giữ `DuplicateGroupID`, `RepeatCount`. |
| **F** | **`Quantity`, `UnitPrice` & chống Leakage ngưỡng** | - `A563185..87` (`StockCode = 'B'`, `Adjust bad debt`): `3` dòng điều chỉnh nợ xấu.<br>- `Quantity < 0` không phải `C`: `1.336` dòng điều chỉnh kho/hỏng/mất.<br>- `FREE_GIFT` (`UnitPrice = 0`, `Quantity > 0`, có `CustomerID`): `40` dòng (gồm 1 dòng `12,540` sticker giá `0.00`).<br>- `Quantity > 10.000` hợp lệ giá: cặp `74.215/-74.215` (tháng 01/2011) và `80.995/-80.995` (ngày 09/12/2011). | - Hóa đơn `C` (`Quantity < 0`, sản phẩm thật, có `CustomerID`) **giữ lại** (`IsCancellation = True`) để tính doanh thu ròng và đặc trưng hủy đơn.<br>- `FREE_GIFT` (`UnitPrice = 0`, `40` dòng): ghi nhận là **trường hợp biên cần lưu ý** (có thể là hàng tặng/lỗi nhập giá), quyết định **loại khỏi tập giao dịch chuẩn (`REMOVE_ZERO_PRICE`)** để không tính đơn `0.00` thành 1 lần mua hợp lệ (`Frequency`).<br>- **Chống Data Leakage:** Mọi ngưỡng học từ dữ liệu (`qty_extreme_thr`, `qty_high_thr`, `val_extreme_thr`, `spent_cap` 99.9%, `StockCode` median price) **chỉ fit trên History Period (`InvoiceDate <= 2011-09-30 23:59:59`)**. |

---

## 3. Bảng quy tắc ưu tiên cuối cùng (trên từng `RowID`)

Mỗi dòng đều giữ đầy đủ các cờ boolean nguồn (`Flag_IsExactDuplicate`, `Flag_MissingCustomer`, `Flag_AdjustmentInvoice`, `Flag_NonProductCode`, `Flag_InvalidPriceOrZeroQty`, `Flag_StockAdjustment`, `Flag_ZeroPrice`, `Flag_ExtremeQty`, `Flag_Cancellation`, `DuplicateGroupID`, `RepeatCount`, `IsRepresentative`), sau đó nhận đúng **1 `FinalDecision`** và **1 `FinalReason`**:

| Thứ tự | Điều kiện | `FinalDecision` | `FinalReason` | Giải thích |
|---|---|---|---|---|
| 1 | `IsExactDuplicateExtra` (`RepeatCount > 1` và `not IsRepresentative`) | `REMOVE_AS_EXACT_DUPLICATE_EXTRA` | `REMOVE_EXACT_DUPLICATE_EXTRA` | Loại bản sao dư; giữ 1 dòng đại diện (`RowID` nhỏ nhất) |
| 2 | `InvoiceNo` bắt đầu bằng `A` | `REMOVE` | `REMOVE_ADJUSTMENT_INVOICE` | Bút toán điều chỉnh nợ xấu |
| 3 | `~IsProduct` (theo `special_stockcode.py`) | `REMOVE` | `REMOVE_NON_PRODUCT_CODE` | Phí vận chuyển/dịch vụ/chiết khấu/voucher/mẫu/điều chỉnh |
| 4 | `UnitPrice < 0` hoặc `Quantity == 0` | `REMOVE` | `REMOVE_INVALID_PRICE_OR_ZERO_QTY` | Giá âm hoặc số lượng bằng 0 |
| 5 | `Quantity < 0` và `InvoiceNo` không bắt đầu bằng `C` | `REMOVE` | `REMOVE_STOCK_ADJUSTMENT` | Điều chỉnh kho / thất lạc / hư hỏng |
| 6 | `UnitPrice == 0` (`Quantity > 0`) | `REMOVE` | `REMOVE_ZERO_PRICE` | Lỗi nhập giá 0 / hàng tặng 0 đồng (`FREE_GIFT` được đánh dấu cần xem xét) |
| 7 | `\|Quantity\| > qty_extreme_thr` (fit trên History Period) | `REMOVE` | `REMOVE_EXTREME_QUANTITY` | Đơn số lượng cực đoan (`74.215`, `80.995` và cặp hủy) |
| 8 | `CustomerID` bị thiếu và `IsCancellation` | `REMOVE` | `REMOVE_MISSING_CUSTOMER_CANCEL` | Hóa đơn hủy nhưng không xác định được khách hàng |
| 9 | `CustomerID` bị thiếu (bán hàng hợp lệ) | `KEEP_SEPARATELY` | `KEEP_SEPARATELY_ANONYMOUS_SALE` | Khách vãng lai hợp lệ; lưu riêng tại `anonymous_transactions.csv`, không đưa vào tập modeling mức khách hàng |
| 10 | `IsCancellation` (`C`, `Quantity < 0`, có `CustomerID`) | `KEEP_AS_DUPLICATE_REPRESENTATIVE` (nếu `IsDuplicateGroup`) hoặc `KEEP` | `KEEP_CANCEL_RETURN` | Giữ trong `cleaned_transactions.csv` với `IsCancellation = True` |
| 11 | Giao dịch bán hàng hợp lệ còn lại | `KEEP_AS_DUPLICATE_REPRESENTATIVE` (nếu `IsDuplicateGroup`) hoặc `KEEP` | `KEEP_NORMAL_SALE` | Giao dịch mua hợp lệ cho customer-level modeling |

### Phương trình cân bằng dữ liệu (Validation)
$$\text{Input Rows} = \underbrace{(\text{KEEP} + \text{KEEP\_AS\_DUPLICATE\_REPRESENTATIVE})}_{\text{Customer-level Kept}} + \underbrace{\text{KEEP\_SEPARATELY}}_{\text{Anonymous Sales}} + \underbrace{(\text{REMOVE} + \text{REMOVE\_AS\_EXACT\_DUPLICATE\_EXTRA})}_{\text{Removed}}$$

Không có dòng nào bị đếm hai lần hoặc bị bỏ sót.
