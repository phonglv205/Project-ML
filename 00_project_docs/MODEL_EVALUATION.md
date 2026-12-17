# ĐÁNH GIÁ & SO SÁNH MÔ HÌNH (MODEL EVALUATION)

**Nguồn dữ liệu:** `05_feature_engineering/customer_dataset.csv` (`3,612` khách hàng, `11` đặc trưng đầu vào trong `FEATURE_COLS`, mục tiêu `Return` 0/1).  
**Script chạy:** `06_modeling/evaluate_compare.py` (`scikit-learn`).

---

## 1. Phân bố lớp (Class Imbalance) & Thiết lập thực nghiệm

- **Toàn bộ cohort (`3,612` khách hàng):** `Return = 1`: `1,837` (`50.86%`) | `Return = 0`: `1,775` (`49.14%`).
- **Tập Train (`2,889` mẫu, 80% stratified):** `Return = 0`: `1,420` (`49.15%`) | `Return = 1`: `1,469` (`50.85%`).
- **Tập Test (`723` mẫu, 20% stratified):** `Return = 0`: `355` (`49.10%`) | `Return = 1`: `368` (`50.90%`).
- **Nhận xét Imbalance:** Tỷ lệ hai lớp gần như cân bằng (`~51% / 49%`). Không cần áp dụng SMOTE; cả hai mô hình đều thử `class_weight` trong `{None, "balanced"}` thông qua 5-fold `GridSearchCV` (chỉ chạy trên tập Train, tối ưu theo `F1`) và cả hai đều chọn `class_weight=None`.

### Chống Data Leakage trong Modeling
- `StandardScaler` của SVM được đặt bên trong `sklearn.pipeline.Pipeline`, chỉ `fit` trên từng fold train khi CV và trên `X_train` trước khi đánh giá `X_test`.
- Test set (`723` mẫu) không được dùng trong quá trình tìm siêu tham số hay chọn ngưỡng.

---

## 2. Kết quả định lượng trên tập Test (`07_results/evaluation_results.csv`)

| Model | Accuracy | Precision | Recall | F1 | Balanced Accuracy | ROC-AUC | Train F1 | Overfit Gap (F1) | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Decision Tree** | 0.6750 | 0.7152 | 0.6005 | 0.6529 | 0.6763 | 0.7261 | 0.6875 | +0.0346 | 12.79 |
| **SVM (`StandardScaler + SVC`)** | **0.7054** | **0.7460** | **0.6386** | **0.6881** | **0.7066** | **0.7554** | 0.6839 | **-0.0042** | **10.74** |

### Siêu tham số tối ưu (5-fold `GridSearchCV`, `scoring='f1'`)
- **Decision Tree:** `{'class_weight': None, 'max_depth': 6, 'min_samples_leaf': 5, 'min_samples_split': 20}` (`criterion='entropy'`, `random_state=42`).
- **SVM:** `{'svc__C': 10.0, 'svc__class_weight': None, 'svc__gamma': 'scale', 'svc__kernel': 'rbf'}`.

### Ma trận nhầm lẫn (Confusion Matrix – 723 mẫu Test)
- **Decision Tree (`07_results/confusion_matrix/decision_tree_cm.csv`):**
  - `TN = 267`, `FP = 88`, `FN = 147`, `TP = 221`
- **SVM (`07_results/confusion_matrix/svm_cm.csv`):**
  - `TN = 275`, `FP = 80`, `FN = 133`, `TP = 235`

---

## 3. So sánh chi tiết theo 8 tiêu chí

1. **Khả năng nhận diện khách hàng quay lại (`Recall` & `TP`):**
   - **SVM** nhận diện được `235/368` khách hàng quay lại (`Recall = 0.6386`), cao hơn **Decision Tree** (`221/368`, `Recall = 0.6005`, ít hơn `14` khách hàng).
2. **False Positive (`FP`):**
   - **SVM** có `80` FP (`Precision = 0.7460`), ít báo động nhầm hơn **Decision Tree** (`88` FP, `Precision = 0.7152`), giúp giảm lãng phí chi phí khuyến mãi cho khách hàng thực tế không quay lại.
3. **False Negative (`FN`):**
   - **SVM** bỏ sót `133` khách hàng quay lại, thấp hơn **Decision Tree** (`147` FN).
4. **Overfitting (`Train F1 - Test F1`):**
   - **SVM** có `Overfit_Gap_F1 = -0.0042` (`Train F1 = 0.6839`, `Test F1 = 0.6881`) → không bị overfit.
   - **Decision Tree** có `Overfit_Gap_F1 = +0.0346` (`Train F1 = 0.6875`, `Test F1 = 0.6529`) → kiểm soát tốt nhờ `max_depth=6, min_samples_leaf=5, min_samples_split=20`, nhưng chênh lệch train-test cao hơn SVM.
5. **Khả năng tổng quát hóa:**
   - **SVM (RBF kernel + StandardScaler)** tổng quát hóa tốt hơn trên mọi chỉ số (`Accuracy`: `+0.0304`, `F1`: `+0.0352`, `Balanced Accuracy`: `+0.0303`, `ROC-AUC`: `+0.0293`).
6. **Feature Importance & Khả năng giải thích (`07_results/figures/decision_tree_feature_importance.csv` & `decision_tree_rules.txt`):**
   - **Decision Tree** giải thích trực quan hành vi khách hàng:
     - `Frequency` (`0.4494`) là yếu tố phân nhánh gốc quan trọng nhất (`Frequency <= 4.50` vs `> 4.50`).
     - Tiếp theo là `CustomerTenureDays` (`0.1411`), `UniqueProducts` (`0.1279`), `Recency` (`0.1083`), `TotalQuantity` (`0.0530`), `AverageOrderValue` (`0.0405`), `AverageQuantityPerInvoice` (`0.0348`), `Monetary` (`0.0309`).
     - `CancellationCount` (`0.0077`), `ReturnCount` (`0.0064`), `IsUK` (`0.0000`) đóng góp rất ít.
   - **SVM (RBF kernel)** là mô hình phi tuyến dạng hộp đen nên khó diễn giải trực tiếp từng ngưỡng kinh doanh như Decision Tree.
7. **Thời gian huấn luyện (`GridSearchCV 5-fold`):**
   - **SVM** hoàn thành nhanh hơn (`10.74s` cho 18 tổ hợp siêu tham số) so với **Decision Tree** (`12.79s` cho 192 tổ hợp siêu tham số).
8. **Độ ổn định:**
   - Cả hai mô hình đều cố định `random_state=42`, dùng `stratify=y` và 5-fold CV; SVM ổn định hơn về sai số tổng quát (`gap = -0.0042`).

---

## 4. Kết luận

- Về **hiệu năng dự đoán tổng thể**, **SVM (`StandardScaler + SVC`, RBF kernel)** vượt trội hơn Decision Tree trên cả 6 chỉ số đánh giá (`Accuracy = 0.7054`, `Precision = 0.7460`, `Recall = 0.6386`, `F1 = 0.6881`, `Balanced Accuracy = 0.7066`, `ROC-AUC = 0.7554`) và không bị overfitting.
- Về **khả năng giải thích nghiệp vụ**, **Decision Tree** bổ trợ quan trọng khi chỉ ra `Frequency`, `CustomerTenureDays`, `UniqueProducts` và `Recency` là 4 động lực chính quyết định khả năng khách hàng quay lại mua hàng.
