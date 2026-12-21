"""Tests for loading, validating, and typing the Telco churn dataset."""

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from churn_prediction.config import RAW_DATA_FILE, RAW_DATA_PATH, TARGET_COLUMN  # noqa: E402
from churn_prediction.data import (  # noqa: E402
    EXPECTED_COLUMNS,
    clean_telco_churn,
    load_raw_data,
    validate_telco_churn,
)


def make_raw_frame() -> pd.DataFrame:
    """Return a small valid raw-like frame with one zero-tenure blank charge."""
    return pd.DataFrame(
        [
            {
                "customerID": "0001-AAAAA",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": "29.85",
                "Churn": "No",
            },
            {
                "customerID": "0002-BBBBB",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 55.20,
                "TotalCharges": " ",
                "Churn": "Yes",
            },
        ]
    )


class TestLoadRawData(unittest.TestCase):
    def test_constants_point_to_ibm_dataset(self) -> None:
        self.assertEqual(RAW_DATA_FILE, "Telco-Customer-Churn.csv")
        self.assertEqual(RAW_DATA_PATH.name, "Telco-Customer-Churn.csv")
        self.assertEqual(TARGET_COLUMN, "Churn")

    def test_loads_csv_with_expected_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "telco_sample.csv"
            make_raw_frame().to_csv(csv_path, index=False)
            loaded = load_raw_data(csv_path)

        self.assertEqual(loaded.shape, (2, len(EXPECTED_COLUMNS)))
        self.assertEqual(list(loaded.columns), list(EXPECTED_COLUMNS))
        self.assertEqual(loaded.loc[1, "customerID"], "0002-BBBBB")
        self.assertFalse(pd.api.types.is_numeric_dtype(loaded["TotalCharges"]))
        self.assertEqual(loaded.loc[1, "TotalCharges"], " ")

    def test_missing_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_path = Path(tmp_dir) / "missing.csv"
            with self.assertRaises(FileNotFoundError):
                load_raw_data(missing_path)


class TestValidateTelcoChurn(unittest.TestCase):
    def test_accepts_valid_frame(self) -> None:
        validate_telco_churn(make_raw_frame())

    def test_rejects_missing_column(self) -> None:
        df = make_raw_frame().drop(columns=["Churn"])
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            validate_telco_churn(df)

    def test_rejects_duplicate_customer_id(self) -> None:
        df = make_raw_frame()
        df.loc[1, "customerID"] = df.loc[0, "customerID"]
        with self.assertRaisesRegex(ValueError, "Duplicate customerID"):
            validate_telco_churn(df)

    def test_rejects_unexpected_target_label(self) -> None:
        df = make_raw_frame()
        df.loc[0, "Churn"] = "Maybe"
        with self.assertRaisesRegex(ValueError, "Unexpected Churn labels"):
            validate_telco_churn(df)

    def test_rejects_missing_target_value(self) -> None:
        df = make_raw_frame()
        df.loc[0, "Churn"] = None
        with self.assertRaisesRegex(ValueError, "missing values"):
            validate_telco_churn(df)


class TestCleanTelcoChurn(unittest.TestCase):
    def test_converts_total_charges_and_maps_zero_tenure_blank_to_zero(self) -> None:
        raw = make_raw_frame()
        cleaned = clean_telco_churn(raw)

        self.assertTrue(pd.api.types.is_float_dtype(cleaned["TotalCharges"]))
        self.assertAlmostEqual(cleaned.loc[0, "TotalCharges"], 29.85)
        self.assertEqual(cleaned.loc[1, "TotalCharges"], 0.0)
        self.assertFalse(cleaned["TotalCharges"].isna().any())
        self.assertEqual(raw.loc[1, "TotalCharges"], " ")

    def test_rejects_blank_total_charges_for_nonzero_tenure(self) -> None:
        df = make_raw_frame()
        df.loc[0, "TotalCharges"] = " "
        with self.assertRaisesRegex(ValueError, "non-zero tenure"):
            clean_telco_churn(df)

    def test_rejects_non_numeric_total_charges(self) -> None:
        df = make_raw_frame()
        df.loc[0, "TotalCharges"] = "not-a-number"
        with self.assertRaisesRegex(ValueError, "Non-numeric TotalCharges"):
            clean_telco_churn(df)


if __name__ == "__main__":
    unittest.main()
