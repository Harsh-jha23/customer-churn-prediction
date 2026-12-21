"""Tests for exploratory data analysis summaries and figure generation."""

import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from churn_prediction import eda


def make_eda_frame() -> pd.DataFrame:
    """Return a small deterministic Telco-like frame with both target classes."""
    contracts = ["Month-to-month", "One year", "Two year"]
    internet_services = ["Fiber optic", "DSL", "No"]
    payments = [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    rows = []
    for i in range(48):
        contract = contracts[i % 3]
        service = internet_services[(i // 3) % 3]
        tenure = [0, 3, 9, 18, 30, 60][i % 6]
        monthly_charges = round(20.0 + (i % 10) * 5.5, 2)
        has_internet = service != "No"
        rows.append(
            {
                "customerID": f"{i:04d}-TEST",
                "gender": "Female" if i % 2 == 0 else "Male",
                "SeniorCitizen": int(i % 4 == 0),
                "Partner": "Yes" if i % 2 == 0 else "No",
                "Dependents": "Yes" if i % 5 == 0 else "No",
                "tenure": tenure,
                "PhoneService": "Yes" if i % 7 else "No",
                "MultipleLines": (
                    "No phone service"
                    if i % 7 == 0
                    else ("Yes" if i % 2 else "No")
                ),
                "InternetService": service,
                "OnlineSecurity": (
                    "No internet service"
                    if not has_internet
                    else ("Yes" if i % 2 else "No")
                ),
                "OnlineBackup": (
                    "No internet service"
                    if not has_internet
                    else ("Yes" if i % 3 == 0 else "No")
                ),
                "DeviceProtection": (
                    "No internet service"
                    if not has_internet
                    else ("Yes" if i % 3 == 1 else "No")
                ),
                "TechSupport": (
                    "No internet service"
                    if not has_internet
                    else ("Yes" if i % 4 == 0 else "No")
                ),
                "StreamingTV": (
                    "No internet service"
                    if not has_internet
                    else ("Yes" if i % 5 == 0 else "No")
                ),
                "StreamingMovies": (
                    "No internet service"
                    if not has_internet
                    else ("Yes" if i % 5 == 1 else "No")
                ),
                "Contract": contract,
                "PaperlessBilling": "Yes" if i % 2 else "No",
                "PaymentMethod": payments[i % 4],
                "MonthlyCharges": monthly_charges,
                "TotalCharges": tenure * monthly_charges,
                "Churn": (
                    "Yes"
                    if (contract == "Month-to-month" and i % 2 == 0) or i % 9 == 0
                    else "No"
                ),
            }
        )
    return pd.DataFrame(rows)


class TestTargetSummary(unittest.TestCase):
    def test_counts_percentages_and_order(self) -> None:
        df = pd.DataFrame({"Churn": ["Yes", "No", "No", "No"]})
        summary = eda.target_summary(df)

        self.assertEqual(list(summary.index), ["No", "Yes"])
        self.assertEqual(summary.loc["No", "count"], 3)
        self.assertEqual(summary.loc["Yes", "count"], 1)
        self.assertAlmostEqual(summary.loc["No", "percent"], 75.0)
        self.assertAlmostEqual(summary.loc["Yes", "percent"], 25.0)


class TestNumericSummary(unittest.TestCase):
    def test_flags_iqr_and_zscore_outliers(self) -> None:
        df = pd.DataFrame({"value": [0.0] * 10 + [100.0]})
        summary = eda.numeric_summary(df, columns=["value"])

        self.assertEqual(summary.loc["value", "count"], 11)
        self.assertEqual(summary.loc["value", "missing"], 0)
        self.assertEqual(summary.loc["value", "iqr_outliers"], 1)
        self.assertEqual(summary.loc["value", "zscore_outliers"], 1)
        self.assertAlmostEqual(summary.loc["value", "median"], 0.0)
        self.assertAlmostEqual(summary.loc["value", "max"], 100.0)

    def test_deterministic_frame_summary_is_complete(self) -> None:
        summary = eda.numeric_summary(make_eda_frame())

        self.assertEqual(list(summary.index), list(eda.NUMERIC_COLUMNS))
        self.assertTrue((summary["missing"] == 0).all())
        self.assertTrue((summary["count"] == 48).all())
        self.assertTrue((summary["iqr_outliers"] >= 0).all())
        self.assertTrue((summary["zscore_outliers"] >= 0).all())


class TestCategoricalSummaries(unittest.TestCase):
    def test_categorical_churn_summary_sorted_by_rate(self) -> None:
        df = pd.DataFrame(
            {
                "Contract": ["Month-to-month", "Month-to-month", "One year", "Two year"],
                "Churn": ["Yes", "No", "Yes", "No"],
            }
        )
        summary = eda.categorical_churn_summary(df, "Contract")

        self.assertEqual(list(summary.index), ["One year", "Month-to-month", "Two year"])
        self.assertEqual(summary.loc["One year", "churners"], 1)
        self.assertEqual(summary.loc["Month-to-month", "count"], 2)
        self.assertAlmostEqual(summary.loc["Month-to-month", "churn_rate_pct"], 50.0)
        self.assertAlmostEqual(summary.loc["Two year", "churn_rate_pct"], 0.0)

    def test_tenure_bucket_churn_summary_preserves_bucket_order(self) -> None:
        df = pd.DataFrame(
            {
                "tenure": [0, 6, 7, 12, 13, 24, 25, 48, 49, 72],
                "Churn": ["Yes", "No", "Yes", "No", "Yes", "No", "Yes", "No", "Yes", "No"],
            }
        )
        summary = eda.tenure_bucket_churn_summary(df)

        self.assertEqual(list(summary.index), list(eda.TENURE_BIN_LABELS))
        self.assertEqual(int(summary["count"].sum()), 10)
        self.assertTrue((summary["count"] == 2).all())
        self.assertTrue((summary["churn_rate_pct"] == 50.0).all())


class TestAssociationSummary(unittest.TestCase):
    def test_ranks_all_features_with_bounded_effect_sizes(self) -> None:
        df = make_eda_frame()
        summary = eda.feature_association_summary(df)

        expected_features = set(eda.CATEGORICAL_COLUMNS) | set(eda.NUMERIC_COLUMNS)
        self.assertEqual(set(summary["feature"]), expected_features)
        self.assertTrue(summary["strength"].between(0, 1).all())
        self.assertTrue(summary["p_value"].between(0, 1).all())
        self.assertTrue(summary["strength"].is_monotonic_decreasing)
        numeric_rows = summary.loc[summary["kind"] == "numeric", "feature"]
        self.assertEqual(set(numeric_rows), set(eda.NUMERIC_COLUMNS))

    def test_numeric_churn_summary_has_one_row_per_numeric_feature(self) -> None:
        summary = eda.numeric_churn_summary(make_eda_frame())

        self.assertEqual(list(summary.index), list(eda.NUMERIC_COLUMNS))
        self.assertTrue(
            {
                "no_mean",
                "yes_mean",
                "no_median",
                "yes_median",
                "mannwhitney_p",
                "rank_biserial_r",
            }.issubset(summary.columns)
        )

    def test_numeric_correlation_matrix_includes_churn_indicator(self) -> None:
        correlation = eda.numeric_correlation_matrix(make_eda_frame())

        self.assertIn("Churn (Yes=1)", correlation.columns)
        self.assertIn("SeniorCitizen", correlation.index)
        self.assertAlmostEqual(correlation.loc["Churn (Yes=1)", "Churn (Yes=1)"], 1.0)


class TestRiskSegments(unittest.TestCase):
    def test_segment_counts_rates_and_shares(self) -> None:
        df = make_eda_frame()
        summary = eda.risk_segment_summary(df)
        mask = df["Contract"].eq("Month-to-month")
        expected_rate = round(df.loc[mask, "Churn"].eq("Yes").mean() * 100, 2)

        self.assertIn("Two year + No internet", summary.index)
        self.assertEqual(summary.loc["Month-to-month", "count"], int(mask.sum()))
        self.assertAlmostEqual(
            summary.loc["Month-to-month", "churn_rate_pct"], expected_rate
        )
        self.assertAlmostEqual(
            summary.loc["Month-to-month", "share_pct"],
            round(mask.mean() * 100, 2),
        )
        self.assertIn("churn_rate_pct", summary.columns)


class TestGenerateEdaFigures(unittest.TestCase):
    def test_generates_all_expected_figures(self) -> None:
        df = make_eda_frame()
        with tempfile.TemporaryDirectory() as tmp_dir:
            paths = eda.generate_eda_figures(df, tmp_dir)

            self.assertEqual(
                [path.name for path in paths], list(eda.EXPECTED_FIGURE_FILES)
            )
            for path in paths:
                with self.subTest(path=path.name):
                    self.assertTrue(path.is_file())
                    self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
