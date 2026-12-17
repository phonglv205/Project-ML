from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT_DIR / "04_processed" / "cleaned_transactions.csv"
DEFAULT_OUTDIR = ROOT_DIR / "05_feature_engineering"
DEFAULT_CUTOFF = "2011-09-30 23:59:59"


def build_customer_dataset(
    input_path: Path = DEFAULT_INPUT,
    outdir: Path = DEFAULT_OUTDIR,
    cutoff_str: str = DEFAULT_CUTOFF,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        input_path,
        parse_dates=["InvoiceDate"],
        dtype={"CustomerID": str, "InvoiceNo": str, "StockCode": str},
    )
    if df.empty:
        raise ValueError("Dataset đầu vào rỗng.")

    cutoff = pd.Timestamp(cutoff_str)
    min_date = df["InvoiceDate"].min()
    max_date = df["InvoiceDate"].max()
    if cutoff <= min_date or cutoff >= max_date:
        raise ValueError(f"Mốc cutoff={cutoff} phải nằm trong ({min_date}, {max_date}).")

    history_df = df[df["InvoiceDate"] <= cutoff].copy()
    future_df = df[df["InvoiceDate"] > cutoff].copy()

    hist_sales = history_df[~history_df["IsCancellation"]].copy()
    hist_cancels = history_df[history_df["IsCancellation"]].copy()
    fut_sales = future_df[~future_df["IsCancellation"]].copy()

    # Cohort eligibility: khách hàng có ít nhất 1 giao dịch mua hợp lệ trong History Period
    sales_agg = hist_sales.groupby("CustomerID").agg(
        FirstPurchaseDate=("InvoiceDate", "min"),
        LastPurchaseDate=("InvoiceDate", "max"),
        Frequency=("InvoiceNo", "nunique"),
        GrossMonetary=("TotalSpent", "sum"),
        Monetary_capped=("TotalSpent_capped", "sum"),
        TotalQuantity=("Quantity", "sum"),
        UniqueProducts=("StockCode", "nunique"),
        PrimaryCountry=("Country", lambda s: s.mode().iloc[0] if len(s) else "Unknown"),
    ).reset_index()

    net_agg = history_df.groupby("CustomerID").agg(
        Monetary=("TotalSpent", "sum"),
        NumberOfInvoices=("InvoiceNo", "nunique"),
    ).reset_index()

    cancel_agg = hist_cancels.groupby("CustomerID").agg(
        CancellationCount=("InvoiceNo", "nunique"),
        ReturnCount=("RowID", "size"),
    ).reset_index()

    cust = sales_agg.merge(net_agg, on="CustomerID", how="left")
    cust = cust.merge(cancel_agg, on="CustomerID", how="left")
    cust["CancellationCount"] = cust["CancellationCount"].fillna(0).astype(int)
    cust["ReturnCount"] = cust["ReturnCount"].fillna(0).astype(int)

    cust["Recency"] = (cutoff - cust["LastPurchaseDate"]).dt.total_seconds().div(86400.0).round(2)
    cust["CustomerTenureDays"] = (cust["LastPurchaseDate"] - cust["FirstPurchaseDate"]).dt.total_seconds().div(86400.0).round(2)
    cust["AverageOrderValue"] = (cust["GrossMonetary"] / cust["Frequency"]).round(2)
    cust["AverageQuantityPerInvoice"] = (cust["TotalQuantity"] / cust["Frequency"]).round(2)
    cust["Monetary"] = cust["Monetary"].round(2)
    cust["GrossMonetary"] = cust["GrossMonetary"].round(2)
    cust["Monetary_capped"] = cust["Monetary_capped"].round(2)
    cust["IsUK"] = (cust["PrimaryCountry"] == "United Kingdom").astype(int)

    # Nhãn Return chỉ xác định từ Prediction Period (> cutoff)
    returned_customers = set(fut_sales["CustomerID"].unique())
    cust["Return"] = cust["CustomerID"].isin(returned_customers).astype(int)

    feature_cols = [
        "CustomerID",
        "Recency",
        "Frequency",
        "NumberOfInvoices",
        "Monetary",
        "GrossMonetary",
        "Monetary_capped",
        "TotalQuantity",
        "UniqueProducts",
        "AverageOrderValue",
        "AverageQuantityPerInvoice",
        "CustomerTenureDays",
        "CancellationCount",
        "ReturnCount",
        "IsUK",
        "PrimaryCountry",
        "Return",
    ]
    cust = cust[feature_cols].sort_values("CustomerID").reset_index(drop=True)

    # Kiểm tra chất lượng dữ liệu mức khách hàng
    if not cust["CustomerID"].is_unique:
        raise AssertionError("CustomerID bị trùng lặp trong customer_dataset.csv")
    if cust.isna().any().any():
        na_cols = cust.columns[cust.isna().any()].tolist()
        raise AssertionError(f"Phát hiện missing values trong customer_dataset.csv: {na_cols}")

    num_cols = [
        "Recency", "Frequency", "NumberOfInvoices", "Monetary", "GrossMonetary",
        "Monetary_capped", "TotalQuantity", "UniqueProducts", "AverageOrderValue",
        "AverageQuantityPerInvoice", "CustomerTenureDays",
        "CancellationCount", "ReturnCount", "IsUK", "Return",
    ]
    summary = cust[num_cols].describe().T.reset_index().rename(columns={"index": "Feature"})
    summary["MissingCount"] = [int(cust[c].isna().sum()) for c in summary["Feature"]]

    # Thống kê cohort và giới hạn thời gian
    hist_all_cust = set(history_df["CustomerID"].unique())
    hist_buyer_cust = set(hist_sales["CustomerID"].unique())
    fut_all_cust = set(future_df["CustomerID"].unique())
    cohort_rows = [
        {"Item": "Dataset Min InvoiceDate", "Value": str(min_date)},
        {"Item": "Dataset Max InvoiceDate", "Value": str(max_date)},
        {"Item": "Cutoff (History Period End)", "Value": str(cutoff)},
        {"Item": "History Duration (Days)", "Value": round((cutoff - min_date).total_seconds() / 86400.0, 2)},
        {"Item": "Prediction Duration (Days, censored mid-day 12:50)", "Value": round((max_date - cutoff).total_seconds() / 86400.0, 2)},
        {"Item": "History Rows", "Value": len(history_df)},
        {"Item": "Prediction Rows", "Value": len(future_df)},
        {"Item": "Total Clean Customers", "Value": int(df["CustomerID"].nunique())},
        {"Item": "Eligible Cohort Customers (>=1 purchase in History)", "Value": len(cust)},
        {"Item": "Excluded Cancel-Only Customers in History", "Value": len(hist_all_cust - hist_buyer_cust)},
        {"Item": "Excluded New Customers (Prediction Period only)", "Value": len(fut_all_cust - hist_all_cust)},
        {"Item": "Return=1 Count", "Value": int((cust["Return"] == 1).sum())},
        {"Item": "Return=0 Count", "Value": int((cust["Return"] == 0).sum())},
        {"Item": "Negative Monetary Customers", "Value": int((cust["Monetary"] < 0).sum())},
    ]
    cohort_df = pd.DataFrame(cohort_rows)

    corr_cols = [c for c in num_cols if c != "Return"]
    corr_df = cust[corr_cols].corr().round(4)

    cust.to_csv(outdir / "customer_dataset.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(outdir / "feature_summary.csv", index=False, encoding="utf-8-sig")
    cohort_df.to_csv(outdir / "label_cohort_summary.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(outdir / "feature_correlation.csv", encoding="utf-8-sig")

    n_ret1 = int((cust["Return"] == 1).sum())
    n_ret0 = int((cust["Return"] == 0).sum())
    print(f"History Period   : {min_date} -> {cutoff}")
    print(f"Prediction Period: > {cutoff} -> {max_date}")
    print(f"Customer dataset : {outdir / 'customer_dataset.csv'} ({len(cust):,} khách hàng)")
    print(f"Excluded cohort  : {len(hist_all_cust - hist_buyer_cust)} cancel-only history | {len(fut_all_cust - hist_all_cust)} new prediction-only")
    print(f"Class balance    : Return=1: {n_ret1:,} ({n_ret1/len(cust)*100:.2f}%) | Return=0: {n_ret0:,} ({n_ret0/len(cust)*100:.2f}%)")
    return cust, summary


def main():
    parser = argparse.ArgumentParser(description="Tạo customer-level dataset cho dự đoán Return.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--cutoff", default=DEFAULT_CUTOFF)
    args = parser.parse_args()
    build_customer_dataset(input_path=args.input, outdir=args.outdir, cutoff_str=args.cutoff)


if __name__ == "__main__":
    main()
