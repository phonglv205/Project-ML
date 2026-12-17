from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier, export_text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import (
    CM_DIR,
    FIG_DIR,
    FEATURE_COLS,
    compute_metrics,
    load_train_test,
    save_confusion_matrix,
)


def train_and_evaluate() -> dict:
    X_train, X_test, y_train, y_test = load_train_test()

    param_grid = {
        "max_depth": [3, 4, 5, 6, 8, 10],
        "min_samples_split": [2, 10, 20, 40],
        "min_samples_leaf": [1, 5, 10, 20],
        "class_weight": [None, "balanced"],
    }

    grid = GridSearchCV(
        DecisionTreeClassifier(criterion="entropy", random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    t0 = time.perf_counter()
    grid.fit(X_train, y_train)
    train_time = round(time.perf_counter() - t0, 2)
    best_model = grid.best_estimator_

    train_pred = best_model.predict(X_train)
    test_pred = best_model.predict(X_test)
    test_prob = best_model.predict_proba(X_test)[:, 1]

    train_metrics = compute_metrics(y_train, train_pred)
    test_metrics = compute_metrics(y_test, test_pred, test_prob)

    cm_df = save_confusion_matrix(y_test, test_pred, CM_DIR / "decision_tree_cm.csv")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fi_df = pd.DataFrame({
        "Feature": FEATURE_COLS,
        "Importance": best_model.feature_importances_.round(4),
    }).sort_values("Importance", ascending=False).reset_index(drop=True)
    fi_df.to_csv(FIG_DIR / "decision_tree_feature_importance.csv", index=False, encoding="utf-8-sig")

    rules_txt = export_text(best_model, feature_names=FEATURE_COLS, max_depth=3)
    (FIG_DIR / "decision_tree_rules.txt").write_text(rules_txt, encoding="utf-8")

    print("=== MÔ HÌNH 1: DECISION TREE ===")
    print("Tham số tối ưu:", grid.best_params_)
    print(f"Thời gian huấn luyện (GridSearchCV 5-fold): {train_time}s")
    print("Chỉ số tập Train:", train_metrics)
    print("Chỉ số tập Test :", test_metrics)
    print("\nMa trận nhầm lẫn (Test):")
    print(cm_df)
    print("\nĐộ quan trọng đặc trưng:")
    print(fi_df.to_string(index=False))

    return {
        "Model": "Decision Tree",
        **test_metrics,
        "Train_F1": train_metrics["F1"],
        "Overfit_Gap_F1": round(train_metrics["F1"] - test_metrics["F1"], 4),
        "TrainTimeSec": train_time,
        "BestParams": str(grid.best_params_),
    }


if __name__ == "__main__":
    train_and_evaluate()
