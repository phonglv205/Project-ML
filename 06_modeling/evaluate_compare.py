from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

MODELING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(MODELING_DIR / "decision_tree"))
sys.path.insert(0, str(MODELING_DIR / "svm"))
sys.path.insert(0, str(MODELING_DIR))

from common import RESULTS_DIR, load_train_test, summarize_class_balance
from decision_tree import train_and_evaluate as run_dt
from svm import train_and_evaluate as run_svm


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = load_train_test()
    train_bal = summarize_class_balance(y_train)
    test_bal = summarize_class_balance(y_test)
    print("=== KIỂM TRA PHÂN BỐ LỚP (CLASS IMBALANCE) ===")
    print(f"Train ({train_bal['total']}): Return=0: {train_bal['return_0']} ({train_bal['pct_0']}%) | Return=1: {train_bal['return_1']} ({train_bal['pct_1']}%)")
    print(f"Test  ({test_bal['total']}): Return=0: {test_bal['return_0']} ({test_bal['pct_0']}%) | Return=1: {test_bal['return_1']} ({test_bal['pct_1']}%)\n")

    dt_res = run_dt()
    print()
    svm_res = run_svm()

    comp_df = pd.DataFrame([dt_res, svm_res])
    out_path = RESULTS_DIR / "evaluation_results.csv"
    comp_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("\n=== SO SÁNH HAI MÔ HÌNH (TEST SET) ===")
    display_cols = [
        "Model", "Accuracy", "Precision", "Recall", "F1",
        "Balanced_Accuracy", "ROC_AUC", "Train_F1", "Overfit_Gap_F1", "TrainTimeSec",
    ]
    print(comp_df[display_cols].to_string(index=False))
    print(f"\nĐã lưu kết quả tại: {out_path}")


if __name__ == "__main__":
    main()
