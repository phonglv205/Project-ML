from __future__ import annotations

import argparse
import importlib.util
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT_DIR / "01_data" / "raw" / "Online Retail.xlsx"
DEFAULT_OUTDIR = ROOT_DIR / "04_processed"
DEFAULT_REPORTS_DIR = ROOT_DIR / "03_reports"
DEFAULT_CUTOFF = "2011-09-30 23:59:59"

REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("cleaning_pipeline")


def _load_module(name: str, rel_path: str):
    path = ROOT_DIR / rel_path
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy module làm sạch: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _atomic_write_csv(df: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    try:
        df.to_csv(tmp_path, index=False, encoding="utf-8-sig")
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def validate_input_schema(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("Dataset đầu vào rỗng.")
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Thiếu các cột bắt buộc: {missing_cols}")

    validated = df.copy()
    validated["InvoiceDate"] = pd.to_datetime(validated["InvoiceDate"], errors="coerce")
    if validated["InvoiceDate"].isna().any():
        bad_count = int(validated["InvoiceDate"].isna().sum())
        raise ValueError(f"Có {bad_count} dòng không thể parse InvoiceDate sang datetime.")

    for num_col in ("Quantity", "UnitPrice"):
        validated[num_col] = pd.to_numeric(validated[num_col], errors="coerce")
        if validated[num_col].isna().any():
            bad_count = int(validated[num_col].isna().sum())
            raise ValueError(f"Có {bad_count} dòng lỗi kiểu số ở cột {num_col}.")

    return validated


def load_raw_dataset(input_path: Path) -> pd.DataFrame:
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu đầu vào: {input_path}")
    logger.info("Đang đọc dữ liệu gốc: %s", input_path)
    if input_path.suffix.lower() in {".xlsx", ".xls"}:
        df_raw = pd.read_excel(input_path)
    elif input_path.suffix.lower() == ".csv":
        df_raw = pd.read_csv(input_path, parse_dates=["InvoiceDate"])
    else:
        raise ValueError(f"Định dạng file không hỗ trợ: {input_path.suffix}")
    return validate_input_schema(df_raw)


def _merge_flag_table(base: pd.DataFrame, flags_df: pd.DataFrame, name: str) -> pd.DataFrame:
    if len(flags_df) != len(base):
        raise ValueError(f"Module {name} trả về {len(flags_df)} dòng (kỳ vọng {len(base)}).")
    if not flags_df["RowID"].is_unique:
        raise ValueError(f"Module {name} có RowID bị trùng lặp.")
    merged = base.merge(flags_df, on="RowID", how="left", validate="one_to_one")
    if len(merged) != len(base):
        raise ValueError(f"Merge module {name} làm thay đổi số dòng.")
    return merged


def build_cleaning_pipeline(
    input_path: Path = DEFAULT_INPUT,
    outdir: Path = DEFAULT_OUTDIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    cutoff_str: str | None = DEFAULT_CUTOFF,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    outdir = Path(outdir)
    reports_dir = Path(reports_dir)

    m1 = _load_module("m1_missing", "02_cleaning/missing_customers.py")
    m2 = _load_module("m2_cancel", "02_cleaning/cancellation.py")
    m3 = _load_module("m3_pq", "02_cleaning/price_quantity.py")
    m4 = _load_module("m4_stock", "02_cleaning/special_stockcode.py")
    m5 = _load_module("m5_dup", "02_cleaning/duplicate_consistency.py")

    df_raw = load_raw_dataset(input_path)
    df_base = df_raw.copy()
    df_base.insert(0, "RowID", df_base.index + 2)

    if cutoff_str and str(cutoff_str).lower() != "none":
        cutoff_ts = pd.Timestamp(cutoff_str)
        fit_mask = df_base["InvoiceDate"] <= cutoff_ts
        if not fit_mask.any():
            raise ValueError(f"Không có dữ liệu nào trước mốc cutoff={cutoff_ts} để fit ngưỡng.")
        logger.info(
            "Fit ngưỡng thống kê (log-IQR, Winsorize, median price) chỉ trên History Period <= %s (%s dòng).",
            cutoff_ts,
            f"{int(fit_mask.sum()):,}",
        )
    else:
        cutoff_ts = None
        fit_mask = pd.Series(True, index=df_base.index)
        logger.warning("Không áp dụng cutoff; các ngưỡng sẽ fit trên toàn bộ dataset.")

    # Chạy cả 5 module phân tích độc lập trên cùng df_base (giữ nguyên RowID)
    flags_m1 = m1.analyze_missing_customers(df_base)
    flags_m2 = m2.analyze_cancellations(df_base)
    flags_m3, pq_thr = m3.analyze_price_quantity(df_base, fit_mask=fit_mask)
    flags_m4 = m4.analyze_special_stockcodes(df_base)
    flags_m5, dup_stats = m5.analyze_duplicates(df_base, fit_mask=fit_mask)

    audit = df_base.copy()
    for name, fdf in [
        ("missing_customers", flags_m1),
        ("cancellation", flags_m2),
        ("price_quantity", flags_m3),
        ("special_stockcode", flags_m4),
        ("duplicate_consistency", flags_m5),
    ]:
        audit = _merge_flag_table(audit, fdf, name)

    # Quy tắc ưu tiên thống nhất (không double-count, mỗi RowID chỉ nhận 1 FinalDecision + 1 FinalReason)
    is_dup_extra = audit["Flag_IsExactDuplicateExtra"]
    is_dup_group = audit["Flag_IsDuplicateGroup"]
    is_adj_invoice = audit["Flag_AdjustmentInvoice"]
    is_non_product = audit["Flag_NonProductCode"]
    is_invalid_price_zero_qty = audit["Flag_InvalidPriceOrZeroQty"]
    is_stock_adj = audit["Flag_StockAdjustment"]
    is_zero_price = audit["Flag_ZeroPrice"]
    is_extreme_qty = audit["Flag_ExtremeQty"]
    is_missing_cust = audit["Flag_MissingCustomer"]
    is_cancel = audit["Flag_Cancellation"]

    reason_conditions = [
        is_dup_extra,
        is_adj_invoice,
        is_non_product,
        is_invalid_price_zero_qty,
        is_stock_adj,
        is_zero_price,
        is_extreme_qty,
        is_missing_cust & is_cancel,
        is_missing_cust,
        is_cancel,
    ]
    reason_labels = [
        "REMOVE_EXACT_DUPLICATE_EXTRA",
        "REMOVE_ADJUSTMENT_INVOICE",
        "REMOVE_NON_PRODUCT_CODE",
        "REMOVE_INVALID_PRICE_OR_ZERO_QTY",
        "REMOVE_STOCK_ADJUSTMENT",
        "REMOVE_ZERO_PRICE",
        "REMOVE_EXTREME_QUANTITY",
        "REMOVE_MISSING_CUSTOMER_CANCEL",
        "KEEP_SEPARATELY_ANONYMOUS_SALE",
        "KEEP_CANCEL_RETURN",
    ]
    audit["FinalReason"] = np.select(reason_conditions, reason_labels, default="KEEP_NORMAL_SALE")

    kept_modeling_mask = audit["FinalReason"].isin(["KEEP_NORMAL_SALE", "KEEP_CANCEL_RETURN"])
    kept_separate_mask = audit["FinalReason"].eq("KEEP_SEPARATELY_ANONYMOUS_SALE")

    decision_conditions = [
        is_dup_extra,
        kept_separate_mask,
        kept_modeling_mask & is_dup_group,
        kept_modeling_mask,
    ]
    decision_labels = [
        "REMOVE_AS_EXACT_DUPLICATE_EXTRA",
        "KEEP_SEPARATELY",
        "KEEP_AS_DUPLICATE_REPRESENTATIVE",
        "KEEP",
    ]
    audit["FinalDecision"] = np.select(decision_conditions, decision_labels, default="REMOVE")
    audit["IsCancellation"] = is_cancel

    # Tập dữ liệu sạch dùng cho customer-level modeling (KEEP + KEEP_AS_DUPLICATE_REPRESENTATIVE)
    df_clean = audit.loc[kept_modeling_mask].copy()
    df_clean["CustomerID"] = df_clean["CustomerID"].astype("int64").astype(str)
    df_clean["InvoiceNo"] = df_clean["InvoiceNo"].astype(str).str.strip()
    df_clean["StockCode"] = df_clean["StockCode"].astype(str).str.strip()
    df_clean["Description"] = df_clean["Description"].astype(str).str.strip()

    # Tính TotalSpent & Winsorize chỉ fit trên History Period (chống Data Leakage)
    clean_fit_mask = (
        pd.Series(True, index=df_clean.index)
        if cutoff_ts is None
        else (df_clean["InvoiceDate"] <= cutoff_ts)
    )
    df_clean = m3.compute_total_spent(df_clean, winsor_q=m3.WINSOR_Q, fit_mask=clean_fit_mask)
    spent_cap = df_clean.attrs.get("spent_cap", np.nan)

    # Cờ cảnh báo chất lượng trên tập sạch (median price & ngưỡng fit chỉ trên History Period)
    normal_mask = df_clean["FinalReason"] == "KEEP_NORMAL_SALE"
    fit_normal_df = df_clean.loc[normal_mask & clean_fit_mask]
    if fit_normal_df.empty:
        fit_normal_df = df_clean.loc[normal_mask]
    price_stats = fit_normal_df.groupby("StockCode")["UnitPrice"].agg(med="median", cnt="size")
    med_price = df_clean.loc[normal_mask, "StockCode"].map(price_stats["med"])
    cnt_price = df_clean.loc[normal_mask, "StockCode"].map(price_stats["cnt"]).fillna(0)
    ratio = (df_clean.loc[normal_mask, "UnitPrice"] / med_price).where(cnt_price >= m3.MIN_ROWS_PER_STOCK)

    df_clean["FLAG_HIGH_QTY"] = False
    df_clean["FLAG_PRICE_SUSPECT"] = False
    df_clean["FLAG_HIGH_VALUE"] = df_clean["TotalSpent"].abs() > pq_thr["value_extreme"]
    df_clean.loc[normal_mask, "FLAG_HIGH_QTY"] = df_clean.loc[normal_mask, "Quantity"] > pq_thr["qty_high"]
    df_clean.loc[normal_mask, "FLAG_PRICE_SUSPECT"] = (
        (ratio > m3.PRICE_RATIO_HIGH) | (ratio < m3.PRICE_RATIO_LOW)
    ).fillna(False)

    clean_cols = [
        "RowID", "InvoiceNo", "StockCode", "Description", "Quantity",
        "InvoiceDate", "UnitPrice", "CustomerID", "Country",
        "TotalSpent", "TotalSpent_capped", "IsCancellation",
        "StockCodeGroup", "DuplicateGroupID", "RepeatCount",
        "FLAG_HIGH_QTY", "FLAG_PRICE_SUSPECT", "FLAG_HIGH_VALUE",
        "FinalDecision", "FinalReason",
    ]
    df_clean = df_clean[clean_cols].reset_index(drop=True)

    # Tập giữ riêng: khách vãng lai hợp lệ (KEEP_SEPARATELY)
    df_anonymous = audit.loc[kept_separate_mask, [
        "RowID", "InvoiceNo", "StockCode", "Description", "Quantity",
        "InvoiceDate", "UnitPrice", "Country", "StockCodeGroup",
        "DuplicateGroupID", "RepeatCount", "FinalDecision", "FinalReason",
    ]].copy().reset_index(drop=True)
    df_anonymous["TotalSpent"] = (df_anonymous["Quantity"] * df_anonymous["UnitPrice"]).round(2)

    # Bảng tổng hợp theo FinalDecision + FinalReason
    summary_df = (
        audit.groupby(["FinalDecision", "FinalReason"])
        .size()
        .rename("RowCount")
        .reset_index()
        .sort_values(["FinalDecision", "RowCount"], ascending=[True, False])
        .reset_index(drop=True)
    )
    summary_df["Percentage_%"] = (summary_df["RowCount"] / len(audit) * 100).round(4)

    decision_summary_df = (
        audit.groupby("FinalDecision")
        .size()
        .rename("RowCount")
        .reset_index()
        .sort_values("RowCount", ascending=False)
        .reset_index(drop=True)
    )
    decision_summary_df["Percentage_%"] = (decision_summary_df["RowCount"] / len(audit) * 100).round(4)

    # Các trường hợp biên cần ghi nhận xem xét (vd: FREE_GIFT có CustomerID, UnitPrice=0)
    review_cases_df = audit.loc[
        audit["Flag_FreeGiftReview"] & (~audit["Flag_IsExactDuplicateExtra"]),
        [
            "RowID", "InvoiceNo", "StockCode", "Description", "Quantity",
            "InvoiceDate", "UnitPrice", "CustomerID", "Country",
            "FinalDecision", "FinalReason",
        ],
    ].copy().reset_index(drop=True)
    review_cases_df["ReviewNote"] = "UnitPrice = 0 với Quantity > 0 và có CustomerID (FREE_GIFT hoặc lỗi nhập giá 0); loại để tránh đếm đơn 0 đồng vào Frequency."

    # Validation sau cleaning (Phần 5: kiểm tra đầy đủ 14 chỉ tiêu)
    raw_invalid_qty = int((df_raw["Quantity"] == 0).sum() + ((~df_raw["InvoiceNo"].astype(str).str.strip().str.upper().str.startswith("C")) & (df_raw["Quantity"] < 0)).sum())
    clean_invalid_qty = int((df_clean["Quantity"] == 0).sum() + ((~df_clean["IsCancellation"]) & (df_clean["Quantity"] < 0)).sum())
    raw_invalid_price = int((df_raw["UnitPrice"] <= 0).sum())
    clean_invalid_price = int((df_clean["UnitPrice"] <= 0).sum())
    raw_non_prod = int(audit["Flag_NonProductCode"].sum())
    clean_non_prod = int((~df_clean["StockCodeGroup"].isin(m4.KEPT_GROUPS)).sum())
    raw_dups = int(audit["Flag_IsExactDuplicateExtra"].sum())
    clean_dups = int(df_clean.duplicated(subset=REQUIRED_COLUMNS).sum())
    raw_missing_cust = int(df_raw["CustomerID"].isna().sum())
    clean_missing_cust = int(df_clean["CustomerID"].isna().sum())

    kept_modeling_n = int(audit["FinalDecision"].isin(["KEEP", "KEEP_AS_DUPLICATE_REPRESENTATIVE"]).sum())
    kept_separate_n = int(audit["FinalDecision"].eq("KEEP_SEPARATELY").sum())
    removed_n = int(audit["FinalDecision"].isin(["REMOVE", "REMOVE_AS_EXACT_DUPLICATE_EXTRA"]).sum())
    balance_ok = (kept_modeling_n + kept_separate_n + removed_n) == len(df_raw)
    rowid_ok = (
        len(audit) == len(df_raw)
        and audit["RowID"].is_unique
        and df_clean["RowID"].is_unique
        and set(df_clean["RowID"]).issubset(set(audit["RowID"]))
    )

    if not balance_ok:
        raise AssertionError(
            f"Validation FAILED: {kept_modeling_n} + {kept_separate_n} + {removed_n} != {len(df_raw)}"
        )
    if not rowid_ok:
        raise AssertionError("Validation FAILED: RowID không toàn vẹn.")
    if clean_dups != 0 or clean_missing_cust != 0 or clean_invalid_qty != 0 or clean_invalid_price != 0 or clean_non_prod != 0:
        raise AssertionError("Validation FAILED: Tập sạch vẫn còn bản ghi vi phạm quy tắc.")

    raw_rev = round(float((df_raw["Quantity"] * df_raw["UnitPrice"]).sum()), 2)
    clean_rev = round(float(df_clean["TotalSpent"].sum()), 2)

    validation_rows = [
        ("Input Rows", len(df_raw), len(df_raw), "PASS" if len(audit) == len(df_raw) else "FAIL"),
        ("Kept Rows (Customer-level Modeling)", 0, kept_modeling_n, "PASS" if kept_modeling_n == len(df_clean) else "FAIL"),
        ("Kept Separately (Anonymous Sales)", 0, kept_separate_n, "PASS" if kept_separate_n == len(df_anonymous) else "FAIL"),
        ("Removed Rows (Total)", 0, removed_n, "PASS" if balance_ok else "FAIL"),
        ("RowID Count (Audit)", len(df_raw), int(audit["RowID"].nunique()), "PASS" if rowid_ok else "FAIL"),
        ("Exact Duplicate Extra Rows", raw_dups, clean_dups, "PASS" if clean_dups == 0 else "FAIL"),
        ("Missing CustomerID Rows", raw_missing_cust, clean_missing_cust, "PASS" if clean_missing_cust == 0 else "FAIL"),
        ("Invalid Quantity Rows (0 or Non-C < 0)", raw_invalid_qty, clean_invalid_qty, "PASS" if clean_invalid_qty == 0 else "FAIL"),
        ("Invalid UnitPrice Rows (<= 0)", raw_invalid_price, clean_invalid_price, "PASS" if clean_invalid_price == 0 else "FAIL"),
        ("Non-Product StockCode Rows", raw_non_prod, clean_non_prod, "PASS" if clean_non_prod == 0 else "FAIL"),
        ("Unique Customers", int(df_raw["CustomerID"].nunique()), int(df_clean["CustomerID"].nunique()), "INFO"),
        ("Unique Invoices", int(df_raw["InvoiceNo"].astype(str).nunique()), int(df_clean["InvoiceNo"].nunique()), "INFO"),
        ("Unique StockCodes", int(df_raw["StockCode"].astype(str).nunique()), int(df_clean["StockCode"].nunique()), "INFO"),
        ("Total Net Revenue (TotalSpent)", raw_rev, clean_rev, "INFO"),
    ]
    before_after_comparison = pd.DataFrame([
        {
            "Metric": m,
            "Before": b,
            "After": a,
            "Difference": round(a - b, 2) if isinstance(a, float) or isinstance(b, float) else a - b,
            "Status": st,
        }
        for m, b, a, st in validation_rows
    ])

    # Bảng cleaning_before_after.csv tương thích ngược
    cleaning_before_after = before_after_comparison[["Metric", "Before", "After", "Difference", "Status"]].copy()

    # Lưu đồng thời các file output khi validation đã PASS hoàn toàn
    audit_cols = [
        "RowID", *REQUIRED_COLUMNS,
        "DuplicateGroupID", "RepeatCount", "IsRepresentative",
        "Flag_IsDuplicateGroup", "Flag_IsExactDuplicateExtra",
        "Flag_MissingCustomer", "MissingCustomerReason",
        "Flag_AdjustmentInvoice", "Flag_Cancellation", "Flag_StockAdjustment", "TransactionType",
        "Flag_InvalidPriceOrZeroQty", "Flag_ZeroPrice", "Flag_FreeGiftReview", "Flag_ExtremeQty",
        "StockCodeGroup", "Flag_IsProductCode", "Flag_NonProductCode",
        "FinalDecision", "FinalReason",
    ]
    _atomic_write_csv(df_clean, outdir / "cleaned_transactions.csv")
    _atomic_write_csv(df_anonymous, outdir / "anonymous_transactions.csv")
    _atomic_write_csv(audit[audit_cols], outdir / "cleaning_audit.csv")
    _atomic_write_csv(summary_df, outdir / "cleaning_summary.csv")
    _atomic_write_csv(summary_df, outdir / "cleaning_removal_summary.csv")
    _atomic_write_csv(cleaning_before_after, outdir / "cleaning_before_after.csv")

    _atomic_write_csv(before_after_comparison, reports_dir / "before_after_comparison.csv")
    _atomic_write_csv(decision_summary_df, reports_dir / "final_decision_summary.csv")
    _atomic_write_csv(review_cases_df, reports_dir / "review_cases_report.csv")

    logger.info("Đã xuất dữ liệu sạch: %s (%s dòng)", outdir / "cleaned_transactions.csv", f"{len(df_clean):,}")
    logger.info("Đã xuất dữ liệu vãng lai tách riêng: %s (%s dòng)", outdir / "anonymous_transactions.csv", f"{len(df_anonymous):,}")
    logger.info("Ngưỡng History-only: qty_extreme=%.2f, qty_high=%.2f, val_extreme=%.2f, spent_cap=%.2f",
                pq_thr["qty_extreme"], pq_thr["qty_high"], pq_thr["value_extreme"], spent_cap)
    print("\n=== BẢNG VALIDATION BEFORE / AFTER ===")
    print(before_after_comparison.to_string(index=False))
    print("\n=== TỔNG HỢP FINAL DECISION & REASON ===")
    print(summary_df.to_string(index=False))

    return df_clean, before_after_comparison, summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy pipeline làm sạch dữ liệu Online Retail.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Đường dẫn file Online Retail.xlsx")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR, help="Thư mục xuất kết quả 04_processed")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR, help="Thư mục xuất báo cáo 03_reports")
    parser.add_argument("--cutoff", default=DEFAULT_CUTOFF, help="Mốc History Period để fit ngưỡng chống leakage (hoặc 'none')")
    args = parser.parse_args()
    build_cleaning_pipeline(
        input_path=args.input,
        outdir=args.outdir,
        reports_dir=args.reports_dir,
        cutoff_str=args.cutoff,
    )


if __name__ == "__main__":
    main()
