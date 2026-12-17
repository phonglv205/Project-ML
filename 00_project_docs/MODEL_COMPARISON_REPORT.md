# BÁO CÁO SO SÁNH MÔ HÌNH (MODEL COMPARISON REPORT)

> Tài liệu này được đồng bộ trực tiếp từ kết quả chạy thực tế trong `07_results/evaluation_results.csv` và chi tiết phân tích tại `00_project_docs/MODEL_EVALUATION.md`.

## 1. Thiết lập bài toán & Dữ liệu
- **Dữ liệu sạch (`04_processed/cleaned_transactions.csv`):** `399,655` dòng (`391,151` bán hợp lệ + `8,504` hủy đơn), `4,361` khách hàng, `21,781` hóa đơn (đã tách riêng `131,387` dòng bán vãng lai thiếu `CustomerID` tại `04_processed/anonymous_transactions.csv` và loại `10,867` dòng lỗi/bản sao dư gồm `5,268` exact duplicate extras).
- **Chống Data Leakage:**
  - Mọi ngưỡng làm sạch/winsorize (`qty_extreme = 20,736.0`, `spent_cap = 900.88`) chỉ fit trên History Period (`<= 2011-09-30 23:59:59`).
  - **History Period:** `2010-12-01 08:26:00` → `2011-09-30 23:59:59` (tính toàn bộ `11` đặc trưng đầu vào).
  - **Prediction Period:** `2011-10-01` → `2011-12-09 12:50:00` (chỉ dùng để gán nhãn `Return = 0/1`).
  - **Số mẫu:** `3,612` khách hàng (`Return = 1`: `1,837` [50.86%], `Return = 0`: `1,775` [49.14%]).
- **Chia Train/Test:** `80% / 20%` (`2,889` train / `723` test), `stratify=y`, `random_state=42`.

## 2. Bảng kết quả trên tập Test

| Model | Accuracy | Precision | Recall | F1 | Balanced Accuracy | ROC-AUC | Train F1 | Overfit Gap (F1) | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Decision Tree** | 0.6750 | 0.7152 | 0.6005 | 0.6529 | 0.6763 | 0.7261 | 0.6875 | +0.0346 | 12.79 |
| **SVM (`StandardScaler + SVC`)** | **0.7054** | **0.7460** | **0.6386** | **0.6881** | **0.7066** | **0.7554** | 0.6839 | **-0.0042** | **10.74** |

## 3. Tóm tắt kết luận
- **SVM** vượt trội toàn diện trên tập Test (`F1 = 0.6881`, `Balanced Accuracy = 0.7066`, `ROC-AUC = 0.7554`, `Overfit_Gap_F1 = -0.0042`).
- **Decision Tree** cung cấp luật phân tách minh bạch (`07_results/figures/decision_tree_rules.txt`) với `Frequency` (`0.4494`), `CustomerTenureDays` (`0.1411`), `UniqueProducts` (`0.1279`) và `Recency` (`0.1083`) là 4 đặc trưng quan trọng nhất.
