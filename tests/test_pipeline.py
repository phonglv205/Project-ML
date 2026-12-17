from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent


def _load(rel_path: str, name: str):
    path = ROOT_DIR / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m_missing = _load("02_cleaning/missing_customers.py", "missing_customers")
m_cancel = _load("02_cleaning/cancellation.py", "cancellation")
m_pq = _load("02_cleaning/price_quantity.py", "price_quantity")
m_stock = _load("02_cleaning/special_stockcode.py", "special_stockcode")
m_dup = _load("02_cleaning/duplicate_consistency.py", "duplicate_consistency")
m_main = _load("main.py", "main_pipeline")
m_fe = _load("05_feature_engineering/customer_features.py", "customer_features")
m_common = _load("06_modeling/common.py", "modeling_common")


def _make_sample_raw() -> pd.DataFrame:
    return pd.DataFrame([
        # RowID 2 & 3: exact duplicate valid sale (History) -> rep KEEP_AS_DUPLICATE_REPRESENTATIVE, extra REMOVE_AS_EXACT_DUPLICATE_EXTRA
        {"InvoiceNo": "536365", "StockCode": "85123A", "Description": "ITEM A", "Quantity": 2, "InvoiceDate": "2011-05-01 10:00:00", "UnitPrice": 5.0, "CustomerID": 10001.0, "Country": "United Kingdom"},
        {"InvoiceNo": "536365", "StockCode": "85123A", "Description": "ITEM A", "Quantity": 2, "InvoiceDate": "2011-05-01 10:00:00", "UnitPrice": 5.0, "CustomerID": 10001.0, "Country": "United Kingdom"},
        # RowID 4: normal sale for customer 10001 in Prediction Period -> Return=1
        {"InvoiceNo": "570001", "StockCode": "85123A", "Description": "ITEM A", "Quantity": 3, "InvoiceDate": "2011-11-01 10:00:00", "UnitPrice": 5.0, "CustomerID": 10001.0, "Country": "United Kingdom"},
        # RowID 5: normal sale for customer 10002 in History only -> Return=0
        {"InvoiceNo": "536366", "StockCode": "22423", "Description": "ITEM B", "Quantity": 4, "InvoiceDate": "2011-06-01 10:00:00", "UnitPrice": 10.0, "CustomerID": 10002.0, "Country": "France"},
        # RowID 6: valid cancellation for customer 10002 in History -> KEEP
        {"InvoiceNo": "C536367", "StockCode": "22423", "Description": "ITEM B", "Quantity": -1, "InvoiceDate": "2011-06-02 10:00:00", "UnitPrice": 10.0, "CustomerID": 10002.0, "Country": "France"},
        # RowID 7: cancellation + non-product POST -> REMOVE_NON_PRODUCT_CODE (priority over Cancellation)
        {"InvoiceNo": "C536368", "StockCode": "POST", "Description": "POSTAGE", "Quantity": -1, "InvoiceDate": "2011-06-03 10:00:00", "UnitPrice": 15.0, "CustomerID": 10002.0, "Country": "France"},
        # RowID 8: PADS with CustomerID -> real product (SAN_PHAM_NGOAI_MAU), KEEP
        {"InvoiceNo": "536369", "StockCode": "PADS", "Description": "PADS TO MATCH ALL CUSHIONS", "Quantity": 1, "InvoiceDate": "2011-06-04 10:00:00", "UnitPrice": 0.001, "CustomerID": 10002.0, "Country": "France"},
        # RowID 9: DCGS* missing CustomerID valid price -> KEEP_SEPARATELY
        {"InvoiceNo": "536370", "StockCode": "DCGS0076", "Description": "SUNJAR LED NIGHT LIGHT", "Quantity": 1, "InvoiceDate": "2011-06-05 10:00:00", "UnitPrice": 16.13, "CustomerID": np.nan, "Country": "United Kingdom"},
        # RowID 10: Anonymous sale valid product -> KEEP_SEPARATELY
        {"InvoiceNo": "536371", "StockCode": "85123A", "Description": "ITEM A", "Quantity": 2, "InvoiceDate": "2011-06-06 10:00:00", "UnitPrice": 5.0, "CustomerID": np.nan, "Country": "United Kingdom"},
        # RowID 11: Missing CustomerID + Cancellation -> REMOVE_MISSING_CUSTOMER_CANCEL
        {"InvoiceNo": "C536372", "StockCode": "85123A", "Description": "ITEM A", "Quantity": -1, "InvoiceDate": "2011-06-07 10:00:00", "UnitPrice": 5.0, "CustomerID": np.nan, "Country": "United Kingdom"},
        # RowID 12: Stock adjustment (Quantity < 0, non-C) -> REMOVE_STOCK_ADJUSTMENT
        {"InvoiceNo": "536373", "StockCode": "85123A", "Description": "damaged", "Quantity": -5, "InvoiceDate": "2011-06-08 10:00:00", "UnitPrice": 0.0, "CustomerID": np.nan, "Country": "United Kingdom"},
        # RowID 13: Adjustment invoice A* -> REMOVE_ADJUSTMENT_INVOICE
        {"InvoiceNo": "A563185", "StockCode": "B", "Description": "Adjust bad debt", "Quantity": 1, "InvoiceDate": "2011-08-12 14:50:00", "UnitPrice": -100.0, "CustomerID": np.nan, "Country": "United Kingdom"},
        # RowID 14: FREE_GIFT (CustomerID present, UnitPrice=0) -> REMOVE_ZERO_PRICE
        {"InvoiceNo": "536374", "StockCode": "22423", "Description": "ITEM B", "Quantity": 1, "InvoiceDate": "2011-06-09 10:00:00", "UnitPrice": 0.0, "CustomerID": 10001.0, "Country": "United Kingdom"},
        # RowID 15: New customer appearing ONLY in Prediction Period -> excluded from customer cohort
        {"InvoiceNo": "570002", "StockCode": "22423", "Description": "ITEM B", "Quantity": 2, "InvoiceDate": "2011-11-15 10:00:00", "UnitPrice": 10.0, "CustomerID": 10003.0, "Country": "United Kingdom"},
        # RowID 16: Cancel-only customer in History -> excluded from customer cohort
        {"InvoiceNo": "C536375", "StockCode": "22423", "Description": "ITEM B", "Quantity": -1, "InvoiceDate": "2011-06-10 10:00:00", "UnitPrice": 10.0, "CustomerID": 10004.0, "Country": "United Kingdom"},
    ])


class ProjectPipelineTests(unittest.TestCase):
    def setUp(self):
        self.raw = _make_sample_raw()
        self.raw["InvoiceDate"] = pd.to_datetime(self.raw["InvoiceDate"])
        self.raw_with_id = self.raw.copy()
        self.raw_with_id.insert(0, "RowID", self.raw_with_id.index + 2)

    def test_01_missing_customers_and_pads_consistency(self):
        self.assertNotIn("PADS", m_missing.NON_PRODUCT_CODES)
        df_test = pd.DataFrame([
            {"InvoiceNo": "500001", "StockCode": "PADS", "Description": "PADS", "Quantity": 1, "InvoiceDate": pd.Timestamp("2011-06-01"), "UnitPrice": 1.0, "CustomerID": np.nan, "Country": "UK"},
            {"InvoiceNo": "500002", "StockCode": "GIFT_0001_10", "Description": "GIFT", "Quantity": 1, "InvoiceDate": pd.Timestamp("2011-06-01"), "UnitPrice": 10.0, "CustomerID": np.nan, "Country": "UK"},
        ])
        flags = m_missing.analyze_missing_customers(df_test)
        self.assertEqual(flags.loc[0, "MissingCustomerReason"], "R6_ANONYMOUS_SALE")
        self.assertEqual(flags.loc[1, "MissingCustomerReason"], "R4_NON_PRODUCT_CODE")

    def test_02_cancellation_flags(self):
        flags = m_cancel.analyze_cancellations(self.raw_with_id)
        self.assertEqual(len(flags), len(self.raw_with_id))
        self.assertTrue(flags.loc[4, "Flag_Cancellation"])
        self.assertTrue(flags.loc[10, "Flag_StockAdjustment"])
        self.assertTrue(flags.loc[11, "Flag_AdjustmentInvoice"])

    def test_03_special_stockcode_classification(self):
        self.assertEqual(m_stock.classify_stock_code("85123A"), m_stock.GROUP_PRODUCT)
        self.assertEqual(m_stock.classify_stock_code("PADS"), m_stock.GROUP_PRODUCT_NON_STANDARD)
        self.assertEqual(m_stock.classify_stock_code("DCGS0076"), m_stock.GROUP_PRODUCT_NON_STANDARD)
        self.assertEqual(m_stock.classify_stock_code("GIFT_0001_20"), m_stock.GROUP_VOUCHER)
        self.assertEqual(m_stock.classify_stock_code("POST"), m_stock.GROUP_SHIPPING_FEE)
        flags = m_stock.analyze_special_stockcodes(self.raw_with_id)
        self.assertTrue(flags.loc[6, "Flag_IsProductCode"])
        self.assertTrue(flags.loc[7, "Flag_IsProductCode"])
        self.assertTrue(flags.loc[5, "Flag_NonProductCode"])

    def test_04_price_quantity_and_fit_mask_no_leakage(self):
        fit_mask = self.raw_with_id["InvoiceDate"] <= pd.Timestamp("2011-09-30 23:59:59")
        flags_hist, thr_hist = m_pq.analyze_price_quantity(self.raw_with_id, fit_mask=fit_mask)
        self.assertFalse(m_pq.is_special_code(pd.Series(["PADS", "DCGS0076"])).any())
        self.assertTrue(flags_hist.loc[12, "Flag_FreeGiftReview"])

        # Modifying future rows must not change History-fitted thresholds
        future_tampered = self.raw_with_id.copy()
        future_tampered.loc[future_tampered["InvoiceDate"] > pd.Timestamp("2011-09-30 23:59:59"), "Quantity"] = 999999
        _, thr_tampered = m_pq.analyze_price_quantity(future_tampered, fit_mask=fit_mask)
        self.assertAlmostEqual(thr_hist["qty_extreme"], thr_tampered["qty_extreme"])
        self.assertAlmostEqual(thr_hist["qty_high"], thr_tampered["qty_high"])
        self.assertAlmostEqual(thr_hist["value_extreme"], thr_tampered["value_extreme"])

    def test_05_duplicate_consistency_tracking(self):
        flags, stats = m_dup.analyze_duplicates(self.raw_with_id)
        self.assertEqual(stats["duplicate_groups"], 1)
        self.assertEqual(stats["duplicate_extra_rows"], 1)
        self.assertTrue(flags.loc[0, "IsRepresentative"])
        self.assertFalse(flags.loc[1, "IsRepresentative"])
        self.assertTrue(flags.loc[1, "Flag_IsExactDuplicateExtra"])
        self.assertEqual(flags.loc[0, "RepeatCount"], 2)

    def test_06_full_cleaning_pipeline_decisions_and_rowid_balance(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_csv = tmp_path / "raw.csv"
            outdir = tmp_path / "processed"
            repdir = tmp_path / "reports"
            self.raw.to_csv(raw_csv, index=False)

            df_clean, ba_df, sum_df = m_main.build_cleaning_pipeline(
                input_path=raw_csv,
                outdir=outdir,
                reports_dir=repdir,
                cutoff_str="2011-09-30 23:59:59",
            )

            audit = pd.read_csv(outdir / "cleaning_audit.csv")
            anon = pd.read_csv(outdir / "anonymous_transactions.csv")

            # Verify exact balance equation
            kept_n = int(audit["FinalDecision"].isin(["KEEP", "KEEP_AS_DUPLICATE_REPRESENTATIVE"]).sum())
            sep_n = int(audit["FinalDecision"].eq("KEEP_SEPARATELY").sum())
            rem_n = int(audit["FinalDecision"].isin(["REMOVE", "REMOVE_AS_EXACT_DUPLICATE_EXTRA"]).sum())
            self.assertEqual(kept_n + sep_n + rem_n, len(self.raw))
            self.assertEqual(len(df_clean), kept_n)
            self.assertEqual(len(anon), sep_n)
            self.assertTrue(audit["RowID"].is_unique)

            # Check conflict resolutions on specific RowIDs (RowID = index + 2)
            by_id = audit.set_index("RowID")
            self.assertEqual(by_id.loc[2, "FinalDecision"], "KEEP_AS_DUPLICATE_REPRESENTATIVE")
            self.assertEqual(by_id.loc[3, "FinalDecision"], "REMOVE_AS_EXACT_DUPLICATE_EXTRA")
            self.assertEqual(by_id.loc[7, "FinalReason"], "REMOVE_NON_PRODUCT_CODE")  # Cancel + POST
            self.assertEqual(by_id.loc[8, "FinalReason"], "KEEP_NORMAL_SALE")        # PADS kept
            self.assertEqual(by_id.loc[9, "FinalDecision"], "KEEP_SEPARATELY")       # DCGS0076 anonymous
            self.assertEqual(by_id.loc[11, "FinalReason"], "REMOVE_MISSING_CUSTOMER_CANCEL")
            self.assertEqual(by_id.loc[14, "FinalReason"], "REMOVE_ZERO_PRICE")      # FREE_GIFT

            # All validation PASS rows
            pass_rows = ba_df[ba_df["Status"] != "INFO"]
            self.assertTrue((pass_rows["Status"] == "PASS").all())

    def test_07_schema_validation_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            m_main.validate_input_schema(pd.DataFrame({"InvoiceNo": ["1"]}))
        with self.assertRaises(ValueError):
            m_main.validate_input_schema(pd.DataFrame())

    def test_08_customer_aggregation_return_label_and_no_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_csv = tmp_path / "raw.csv"
            outdir = tmp_path / "processed"
            repdir = tmp_path / "reports"
            fedir = tmp_path / "fe"
            self.raw.to_csv(raw_csv, index=False)

            m_main.build_cleaning_pipeline(raw_csv, outdir, repdir, cutoff_str="2011-09-30 23:59:59")
            cust, _ = m_fe.build_customer_dataset(
                input_path=outdir / "cleaned_transactions.csv",
                outdir=fedir,
                cutoff_str="2011-09-30 23:59:59",
            )

            # Eligible cohort = 10001 and 10002 (10003 prediction-only & 10004 cancel-only excluded)
            self.assertEqual(set(cust["CustomerID"]), {"10001", "10002"})
            c1 = cust[cust["CustomerID"] == "10001"].iloc[0]
            c2 = cust[cust["CustomerID"] == "10002"].iloc[0]
            self.assertEqual(c1["Return"], 1)
            self.assertEqual(c2["Return"], 0)
            # Customer 10001 history: 1 invoice (536365), qty=2, monetary=10.0 (FREE_GIFT excluded, dup extra excluded)
            self.assertEqual(c1["Frequency"], 1)
            self.assertAlmostEqual(c1["Monetary"], 10.0)
            # Customer 10002 history: 2 purchase invoices (536366 + 536369 PADS), 1 cancel invoice (C536367) -> NumberOfInvoices = 3
            self.assertEqual(c2["Frequency"], 2)
            self.assertEqual(c2["CancellationCount"], 1)
            self.assertEqual(c2["NumberOfInvoices"], 3)
            self.assertFalse(cust.isna().any().any())

    def test_09_model_pipeline_and_metrics(self):
        rng = np.random.default_rng(42)
        n = 60
        X = pd.DataFrame({col: rng.normal(size=n) for col in m_common.FEATURE_COLS})
        y = pd.Series(([0, 1] * (n // 2)))

        dt = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X, y)
        svm_pipe = Pipeline([("scaler", StandardScaler()), ("svc", SVC(kernel="rbf", random_state=42))]).fit(X, y)

        dt_metrics = m_common.compute_metrics(y, dt.predict(X), dt.predict_proba(X)[:, 1])
        svm_metrics = m_common.compute_metrics(y, svm_pipe.predict(X), svm_pipe.decision_function(X))

        for m in (dt_metrics, svm_metrics):
            for key in ("Accuracy", "Precision", "Recall", "F1", "Balanced_Accuracy", "ROC_AUC"):
                self.assertIn(key, m)
                self.assertGreaterEqual(m[key], 0.0)
                self.assertLessEqual(m[key], 1.0)


if __name__ == "__main__":
    unittest.main()
