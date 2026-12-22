"""Tests for dashboard risk bands, history persistence, and helper logic."""

import sys
import tempfile
import unittest
from datetime import UTC
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from churn_prediction.dashboard import (
    HISTORY_COLUMNS,
    _history_date_filter,
    add_risk_columns,
    append_prediction_history,
    build_history_records,
    classify_risk,
    load_prediction_history,
)


class TestRiskBands(unittest.TestCase):
    def test_classifies_probability_boundaries(self) -> None:
        cases = {
            0.0: "Low",
            0.2499: "Low",
            0.25: "Moderate",
            0.4999: "Moderate",
            0.50: "High",
            0.7499: "High",
            0.75: "Critical",
            1.0: "Critical",
        }
        for probability, expected in cases.items():
            with self.subTest(probability=probability):
                self.assertEqual(classify_risk(probability), expected)

    def test_rejects_invalid_probabilities(self) -> None:
        with self.assertRaisesRegex(TypeError, "numeric"):
            classify_risk("0.5")
        with self.assertRaisesRegex(TypeError, "numeric"):
            classify_risk(True)
        for value in (-0.01, 1.01, float("nan"), float("inf")):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "between 0 and 1"),
            ):
                classify_risk(value)

    def test_add_risk_columns_preserves_predictions(self) -> None:
        predictions = pd.DataFrame(
            {
                "churn_probability": [0.12, 0.62, 0.91],
                "churn_label": ["No", "Yes", "Yes"],
            }
        )
        result = add_risk_columns(predictions)
        self.assertEqual(
            result["risk_category"].tolist(),
            ["Low", "High", "Critical"],
        )
        self.assertEqual(result["churn_label"].tolist(), ["No", "Yes", "Yes"])
        self.assertNotIn("risk_category", predictions.columns)

    def test_add_risk_columns_validates_input(self) -> None:
        with self.assertRaisesRegex(TypeError, "DataFrame"):
            add_risk_columns([])
        with self.assertRaisesRegex(ValueError, "churn_probability"):
            add_risk_columns(pd.DataFrame({"churn_label": ["No"]}))
        with self.assertRaisesRegex(ValueError, "non-numeric"):
            add_risk_columns(pd.DataFrame({"churn_probability": ["bad"]}))


class TestPredictionHistory(unittest.TestCase):
    def test_missing_history_returns_empty_typed_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "missing.csv"
            history = load_prediction_history(path)
        self.assertTrue(history.empty)
        self.assertEqual(list(history.columns), list(HISTORY_COLUMNS))

    def test_append_and_reload_preserves_details_and_risk(self) -> None:
        predictions = pd.DataFrame(
            {
                "customerID": ["A-001", "B-002"],
                "churn_probability": [0.08, 0.88],
                "churn_label": ["No", "Yes"],
            }
        )
        details = pd.DataFrame(
            {
                "Contract": ["One year", "Two year"],
                "tenure": [12, 48],
                "MonthlyCharges": [55.0, 92.5],
                "TotalCharges": [660.0, 4440.0],
            }
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "history.csv"
            append_prediction_history(
                predictions,
                source="Unit test",
                customer_details=details,
                path=path,
            )
            history = load_prediction_history(path)

        self.assertEqual(len(history), 2)
        self.assertEqual(history["customerID"].tolist(), ["A-001", "B-002"])
        self.assertEqual(history["risk_category"].tolist(), ["Low", "Critical"])
        self.assertEqual(history["source"].unique().tolist(), ["Unit test"])
        self.assertEqual(history["contract"].tolist(), ["One year", "Two year"])
        self.assertEqual(history["tenure"].tolist(), [12, 48])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(history["timestamp"]))
        self.assertEqual(history["decision_threshold"].tolist(), [0.5, 0.5])

    def test_build_records_generates_ids_and_appends(self) -> None:
        predictions = pd.DataFrame(
            {
                "churn_probability": [0.31],
                "churn_label": ["No"],
            }
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "history.csv"
            append_prediction_history(predictions, source="Batch upload", path=path)
            append_prediction_history(predictions, source="Batch upload", path=path)
            history = load_prediction_history(path)

        self.assertEqual(len(history), 2)
        self.assertEqual(history["customerID"].tolist(), ["row-1", "row-1"])
        self.assertEqual(history["risk_category"].tolist(), ["Moderate", "Moderate"])

    def test_history_date_filter_returns_utc_day_bounds(self) -> None:
        history = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(
                    ["2026-01-02T03:04:05Z", "2026-01-04T22:00:00Z"], utc=True
                )
            }
        )
        minimum, maximum = _history_date_filter(history)
        self.assertEqual(minimum, pd.Timestamp("2026-01-02", tz="UTC"))
        self.assertEqual(maximum, pd.Timestamp("2026-01-04", tz="UTC"))
        empty_minimum, empty_maximum = _history_date_filter(
            pd.DataFrame({"timestamp": pd.Series([pd.NaT], dtype="datetime64[ns, UTC]")})
        )
        self.assertEqual(empty_minimum, empty_maximum)
        self.assertEqual(empty_minimum.tz, UTC)

    def test_build_records_validates_inputs(self) -> None:
        valid = pd.DataFrame({"churn_probability": [0.5], "churn_label": ["Yes"]})
        with self.assertRaisesRegex(ValueError, "at least one row"):
            build_history_records(valid.iloc[0:0], source="Test")
        with self.assertRaisesRegex(ValueError, "source"):
            build_history_records(valid, source=" ")
        with self.assertRaisesRegex(ValueError, "decision_threshold"):
            build_history_records(valid, source="Test", decision_threshold=1.0)
        with self.assertRaisesRegex(ValueError, "same number of rows"):
            build_history_records(
                valid,
                source="Test",
                customer_details=pd.DataFrame({"Contract": ["One year", "Two year"]}),
            )


if __name__ == "__main__":
    unittest.main()
