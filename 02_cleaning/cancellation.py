from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def analyze_cancellations(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Return per-RowID cancellation, adjustment-invoice, and stock-adjustment flags without dropping rows."""
    df = raw_df.copy()
    if "RowID" not in df.columns:
        df.insert(0, "RowID", df.index + 2)
    inv = df["InvoiceNo"].astype(str).str.strip().str.upper()

    is_adj_inv = inv.str.startswith("A", na=False)
    is_cancel_code = inv.str.startswith("C", na=False)
    is_neg_qty = df["Quantity"] < 0
    is_pos_qty = df["Quantity"] > 0

    is_cancel = is_cancel_code & is_neg_qty
    is_stock_adj = (~is_cancel_code) & (~is_adj_inv) & is_neg_qty

    conditions = [
        is_adj_inv,
        is_cancel,
        is_stock_adj,
        (~is_cancel_code) & (~is_adj_inv) & is_pos_qty,
    ]
    labels = [
        "Dieu_Chinh_No_Xau",
        "Huy_Don_Hoan_Tra",
        "Dieu_Chinh_Kho",
        "Mua_Hang_Hop_Le",
    ]
    tx_type = np.select(conditions, labels, default="Bat_Thuong_Khac")

    return pd.DataFrame({
        "RowID": df["RowID"].to_numpy(),
        "Flag_AdjustmentInvoice": is_adj_inv.astype(bool).to_numpy(),
        "Flag_Cancellation": is_cancel.astype(bool).to_numpy(),
        "Flag_StockAdjustment": is_stock_adj.astype(bool).to_numpy(),
        "TransactionType": tx_type,
    }, index=df.index)


def classify_and_filter_cancellations(
    raw_df: pd.DataFrame,
    keep_cancellations_for_revenue: bool = True,
) -> pd.DataFrame:
    df = raw_df.copy()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()

    is_cancel_code = df["InvoiceNo"].str.upper().str.startswith("C", na=False)
    is_neg_qty = df["Quantity"] < 0
    is_pos_qty = df["Quantity"] > 0

    conditions = [
        is_cancel_code & is_neg_qty,
        (~is_cancel_code) & is_neg_qty,
        (~is_cancel_code) & is_pos_qty,
    ]
    labels = [
        "Huy_Don_Hoan_Tra",
        "Dieu_Chinh_Kho",
        "Mua_Hang_Hop_Le",
    ]

    df["TransactionType"] = np.select(conditions, labels, default="Bat_Thuong_Khac")
    df["IsValidOrder"] = np.where(df["TransactionType"] == "Mua_Hang_Hop_Le", 1, 0)

    if keep_cancellations_for_revenue:
        filtered = df[df["TransactionType"].isin(["Mua_Hang_Hop_Le", "Huy_Don_Hoan_Tra"])].copy()
    else:
        filtered = df[df["TransactionType"] == "Mua_Hang_Hop_Le"].copy()

    return filtered


def build_cancellation_report(
    input_path: str | Path,
    report_csv_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_df = pd.read_excel(input_path)

    temp_df = raw_df.copy()
    temp_df["InvoiceNoStr"] = temp_df["InvoiceNo"].astype(str).str.strip()
    temp_df["TotalAmount"] = temp_df["Quantity"] * temp_df["UnitPrice"]

    is_c_code = temp_df["InvoiceNoStr"].str.startswith("C", na=False)
    is_neg = temp_df["Quantity"] < 0
    is_pos = temp_df["Quantity"] > 0

    temp_df["TransactionGroup"] = np.select(
        [is_c_code & is_neg, (~is_c_code) & is_neg, (~is_c_code) & is_pos],
        [
            "Hủy đơn / Hoàn trả (Mã C, Qty < 0)",
            "Điều chỉnh kho / Lỗi (Không mã C, Qty < 0)",
            "Mua hàng hợp lệ (Qty > 0)",
        ],
        default="Bất thường khác (Mã C nhưng Qty >= 0 hoặc Qty = 0)",
    )

    purchases = temp_df[temp_df["TransactionGroup"] == "Mua hàng hợp lệ (Qty > 0)"].copy()
    cancellations = temp_df[temp_df["TransactionGroup"] == "Hủy đơn / Hoàn trả (Mã C, Qty < 0)"].copy()
    cancellations["AbsQuantity"] = cancellations["Quantity"].abs()

    matched = pd.merge(
        cancellations,
        purchases,
        left_on=["CustomerID", "StockCode", "AbsQuantity"],
        right_on=["CustomerID", "StockCode", "Quantity"],
        suffixes=("_cancel", "_purchase"),
        how="inner",
    )

    valid_matches = matched[matched["InvoiceDate_cancel"] >= matched["InvoiceDate_purchase"]]
    matched_cancel_rows = len(
        valid_matches[["InvoiceNoStr_cancel", "StockCode", "Quantity_cancel", "InvoiceDate_cancel"]].drop_duplicates()
    )

    report_rows = []
    total_rows = len(temp_df)

    for group_name, group_df in temp_df.groupby("TransactionGroup"):
        row_count = len(group_df)
        pct = round((row_count / total_rows) * 100, 4)
        unique_invoices = group_df["InvoiceNoStr"].nunique()
        with_customer = int(group_df["CustomerID"].notna().sum())
        missing_customer = int(group_df["CustomerID"].isna().sum())
        total_qty = int(group_df["Quantity"].sum())
        total_value = round(float(group_df["TotalAmount"].sum()), 2)

        if "Hủy đơn" in group_name:
            matched_count = matched_cancel_rows
            decision = "Giữ lại với nhãn Huy_Don_Hoan_Tra để tính doanh thu ròng"
        elif "Mua hàng" in group_name:
            matched_count = 0
            decision = "Giữ lại (Giao dịch mua hợp lệ)"
        else:
            matched_count = 0
            decision = "Loại bỏ (Không phải giao dịch khách hàng)"

        report_rows.append({
            "Phan_Loai_Giao_Dich": group_name,
            "So_Luong_Dong": row_count,
            "Ty_Le_Phan_Tram": pct,
            "So_Hoa_Don_Duy_Nhat": unique_invoices,
            "So_Dong_Co_CustomerID": with_customer,
            "So_Dong_Thieu_CustomerID": missing_customer,
            "So_Dong_Doi_Chieu_Duoc_Don_Goc": matched_count,
            "Tong_So_Luong_San_Pham": total_qty,
            "Tong_Gia_Tri_Giao_Dich": total_value,
            "Quy_Tac_Xu_Ly": decision,
        })

    report_df = pd.DataFrame(report_rows)
    report_csv_path = Path(report_csv_path)
    report_csv_path.parent.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(report_csv_path, index=False, encoding="utf-8-sig")

    cleaned_df = classify_and_filter_cancellations(raw_df, keep_cancellations_for_revenue=True)
    return report_df, cleaned_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Phân loại hủy đơn, hoàn trả và điều chỉnh kho - Online Retail.")
    parser.add_argument("--input", default="Online Retail.xlsx", help="Đường dẫn file Online Retail (.xlsx)")
    parser.add_argument("--report", default="cancellation_report.csv", help="Đường dẫn xuất báo cáo CSV")
    args = parser.parse_args()

    report_df, cleaned_df = build_cancellation_report(args.input, args.report)
    total_raw = len(pd.read_excel(args.input))
    print(report_df.to_string(index=False))
    print(f"Tổng số dòng ban đầu: {total_raw:,}")
    print(f"Tổng số dòng sau xử lý: {len(cleaned_df):,}")


if __name__ == "__main__":
    main()
