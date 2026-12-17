from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

GROUP_PRODUCT = "SAN_PHAM"
GROUP_PRODUCT_NON_STANDARD = "SAN_PHAM_NGOAI_MAU"
GROUP_SHIPPING_FEE = "PHI_VAN_CHUYEN"
GROUP_SERVICE_FEE = "PHI_DICH_VU"
GROUP_DISCOUNT = "CHIET_KHAU"
GROUP_MANUAL_ADJUSTMENT = "DIEU_CHINH_THU_CONG"
GROUP_SAMPLE = "HANG_MAU"
GROUP_VOUCHER = "VOUCHER"
GROUP_UNKNOWN = "KHONG_XAC_DINH"

PRODUCT_CODE_PATTERN = re.compile(r"^\d{5}[A-Z]{0,2}$")

SPECIAL_CODE_GROUPS = {
    "POST": GROUP_SHIPPING_FEE,
    "DOT": GROUP_SHIPPING_FEE,
    "C2": GROUP_SHIPPING_FEE,
    "AMAZONFEE": GROUP_SERVICE_FEE,
    "BANK CHARGES": GROUP_SERVICE_FEE,
    "CRUK": GROUP_SERVICE_FEE,
    "D": GROUP_DISCOUNT,
    "M": GROUP_MANUAL_ADJUSTMENT,
    "B": GROUP_MANUAL_ADJUSTMENT,
    "S": GROUP_SAMPLE,
    "PADS": GROUP_PRODUCT_NON_STANDARD,
}

PREFIX_GROUPS = {
    "GIFT_": GROUP_VOUCHER,
    "DCGS": GROUP_PRODUCT_NON_STANDARD,
}

KEPT_GROUPS = {GROUP_PRODUCT, GROUP_PRODUCT_NON_STANDARD}

GROUP_DESCRIPTIONS = {
    GROUP_PRODUCT: "Sản phẩm bán thật, mã theo mẫu 5 chữ số kèm chữ cái",
    GROUP_PRODUCT_NON_STANDARD: "Sản phẩm thật nhưng mã không theo mẫu chuẩn (PADS, DCGS...)",
    GROUP_SHIPPING_FEE: "Phí vận chuyển, không phản ánh sản phẩm khách chọn mua",
    GROUP_SERVICE_FEE: "Phí ngân hàng, hoa hồng, phí sàn Amazon, là chi phí của cửa hàng",
    GROUP_DISCOUNT: "Chiết khấu, luôn nằm trong hóa đơn hủy với số lượng âm",
    GROUP_MANUAL_ADJUSTMENT: "Điều chỉnh kế toán thủ công (Manual, nợ xấu), đơn giá rất lớn",
    GROUP_SAMPLE: "Hàng mẫu (Samples), số lượng 1 hoặc -1",
    GROUP_VOUCHER: "Phiếu quà tặng Dotcomgiftshop, không phải hàng hóa",
    GROUP_UNKNOWN: "Mã không khớp mẫu nào, cần kiểm tra thủ công",
}

RULE_KEEP = "GIU"
RULE_REMOVE = "LOAI"


def normalize_stock_code(stock_code) -> str:
    return str(stock_code).strip().upper()


def classify_stock_code(stock_code) -> str:
    code = normalize_stock_code(stock_code)
    if code in SPECIAL_CODE_GROUPS:
        return SPECIAL_CODE_GROUPS[code]
    for prefix, group in PREFIX_GROUPS.items():
        if code.startswith(prefix):
            return group
    if PRODUCT_CODE_PATTERN.match(code):
        return GROUP_PRODUCT
    return GROUP_UNKNOWN


def assign_stock_code_groups(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    if "RowID" not in result.columns:
        result.insert(0, "RowID", result.index + 2)
    group_map = {code: classify_stock_code(code) for code in result["StockCode"].unique()}
    result["StockCodeGroup"] = result["StockCode"].map(group_map)
    result["IsProduct"] = result["StockCodeGroup"].isin(KEPT_GROUPS)
    return result


def analyze_special_stockcodes(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-RowID StockCode classification flags without dropping any rows."""
    grouped_df = assign_stock_code_groups(df)
    return pd.DataFrame({
        "RowID": grouped_df["RowID"].to_numpy(),
        "StockCodeGroup": grouped_df["StockCodeGroup"].to_numpy(),
        "Flag_IsProductCode": grouped_df["IsProduct"].astype(bool).to_numpy(),
        "Flag_NonProductCode": (~grouped_df["IsProduct"]).astype(bool).to_numpy(),
    }, index=grouped_df.index)


def summarize_special_stock_codes(df: pd.DataFrame) -> pd.DataFrame:
    grouped_df = assign_stock_code_groups(df)
    special_df = grouped_df[grouped_df["StockCodeGroup"] != GROUP_PRODUCT].copy()
    special_df["NormalizedCode"] = special_df["StockCode"].map(normalize_stock_code)
    special_df["LineTotal"] = special_df["Quantity"] * special_df["UnitPrice"]
    special_df["IsCancelInvoice"] = special_df["InvoiceNo"].astype(str).str.startswith("C")
    special_df["IsMissingCustomer"] = special_df["CustomerID"].isna()

    def top_description(series: pd.Series) -> str:
        values = series.dropna().astype(str).str.strip()
        return values.value_counts().index[0] if len(values) else ""

    summary = (
        special_df.groupby("NormalizedCode")
        .agg(
            NhomMa=("StockCodeGroup", "first"),
            MoTaPhoBien=("Description", top_description),
            SoDong=("StockCode", "size"),
            SoHoaDon=("InvoiceNo", "nunique"),
            SoDongHoaDonHuy=("IsCancelInvoice", "sum"),
            SoDongThieuKhachHang=("IsMissingCustomer", "sum"),
            SoLuongNhoNhat=("Quantity", "min"),
            SoLuongLonNhat=("Quantity", "max"),
            DonGiaNhoNhat=("UnitPrice", "min"),
            DonGiaLonNhat=("UnitPrice", "max"),
            TongTien=("LineTotal", "sum"),
        )
        .reset_index()
        .rename(columns={"NormalizedCode": "MaSanPham"})
    )

    summary["QuyTac"] = summary["NhomMa"].map(
        lambda group: RULE_KEEP if group in KEPT_GROUPS else RULE_REMOVE
    )
    summary["YNghiaNhom"] = summary["NhomMa"].map(GROUP_DESCRIPTIONS)
    summary["TongTien"] = summary["TongTien"].round(2)
    return summary.sort_values(["SoDong"], ascending=False).reset_index(drop=True)


def summarize_before_after(before_df: pd.DataFrame, after_df: pd.DataFrame) -> pd.DataFrame:
    def _summary(table: pd.DataFrame) -> dict:
        products = table[table["StockCode"].map(classify_stock_code).isin(KEPT_GROUPS)]
        return {
            "SoDong": len(table),
            "SoHoaDon": table["InvoiceNo"].nunique(),
            "SoMaSanPhamKhacNhau": products["StockCode"].map(normalize_stock_code).nunique(),
            "SoKhachHang": table["CustomerID"].nunique(),
            "TongSoLuong": int(table["Quantity"].sum()),
            "TongTien": round(float((table["Quantity"] * table["UnitPrice"]).sum()), 2),
        }

    before_stats = _summary(before_df)
    after_stats = _summary(after_df)
    comparison = pd.DataFrame({
        "ChiSo": list(before_stats),
        "Truoc": list(before_stats.values()),
        "Sau": list(after_stats.values()),
    })
    comparison["ChenhLech"] = comparison["Sau"] - comparison["Truoc"]
    return comparison


def filter_product_stock_codes(df: pd.DataFrame, keep_helper_cols: bool = False) -> pd.DataFrame:
    grouped_df = assign_stock_code_groups(df)
    cleaned = grouped_df[grouped_df["IsProduct"]]
    if not keep_helper_cols:
        cleaned = cleaned.drop(columns=["StockCodeGroup", "IsProduct"])
    return cleaned.reset_index(drop=True)


def compute_product_features(df: pd.DataFrame) -> pd.DataFrame:
    grouped_df = assign_stock_code_groups(df)
    products = grouped_df[grouped_df["IsProduct"] & grouped_df["CustomerID"].notna()].copy()
    products["NormalizedCode"] = products["StockCode"].map(normalize_stock_code)
    products["LineTotal"] = products["Quantity"] * products["UnitPrice"]
    return products.groupby("CustomerID").agg(
        SoSanPhamKhacNhau=("NormalizedCode", "nunique"),
        TongSoLuong=("Quantity", "sum"),
        TongChiTieu=("LineTotal", "sum"),
    ).reset_index()


def load_raw_data(input_path: str | Path) -> pd.DataFrame:
    return pd.read_excel(input_path, dtype={"InvoiceNo": str, "StockCode": str})


def run_special_stockcode_pipeline(
    input_path: str | Path,
    outdir: str | Path,
) -> pd.DataFrame:
    outdir_path = Path(outdir)
    outdir_path.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data(input_path)
    cleaned_df = filter_product_stock_codes(raw_df)

    report_df = summarize_special_stock_codes(raw_df)
    report_df.to_csv(outdir_path / "special_stockcode_report.csv", index=False, encoding="utf-8-sig")

    before_after_df = summarize_before_after(raw_df, cleaned_df)
    before_after_df.to_csv(outdir_path / "special_stockcode_before_after.csv", index=False, encoding="utf-8-sig")

    print(f"Số dòng trước xử lý: {len(raw_df):,}")
    print(f"Số dòng sau xử lý:   {len(cleaned_df):,}")
    print(f"Số dòng bị loại:     {len(raw_df) - len(cleaned_df):,}")
    print()
    print(before_after_df.to_string(index=False))
    print()
    print(report_df[["MaSanPham", "NhomMa", "SoDong", "QuyTac"]].to_string(index=False))
    return cleaned_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Phân loại StockCode sản phẩm thật và mã đặc biệt - Online Retail.")
    parser.add_argument("input", nargs="?", default="Online Retail.xlsx", help="Đường dẫn file Online Retail (.xlsx)")
    parser.add_argument("outdir", nargs="?", default="output", help="Thư mục xuất kết quả")
    args = parser.parse_args()
    run_special_stockcode_pipeline(args.input, args.outdir)


if __name__ == "__main__":
    main()
