"""Tests for leakage-safe splitting and preprocessing pipelines."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from churn_prediction import features
from churn_prediction.config import ID_COLUMN, TARGET_COLUMN


def make_model_frame(n_rows: int = 100) -> pd.DataFrame:
    """Return a small, complete Telco-like frame with 25% churners."""
    rows = []
    for index in range(n_rows):
        rows.append(
            {
                "customerID": f"{index:04d}-TEST",
                "gender": "Female" if index % 2 == 0 else "Male",
                "SeniorCitizen": int(index % 5 == 0),
                "Partner": "Yes" if index % 2 == 0 else "No",
                "Dependents": "Yes" if index % 3 == 0 else "No",
                "tenure": index % 72,
                "PhoneService": "Yes" if index % 2 == 0 else "No",
                "MultipleLines": ["No", "Yes", "No phone service"][index % 3],
                "InternetService": ["DSL", "Fiber optic", "No"][index % 3],
                "OnlineSecurity": ["No", "Yes", "No internet service"][index % 3],
                "OnlineBackup": ["No", "Yes", "No internet service"][index % 3],
                "DeviceProtection": ["No", "Yes", "No internet service"][index % 3],
                "TechSupport": ["No", "Yes", "No internet service"][index % 3],
                "StreamingTV": ["No", "Yes", "No internet service"][index % 3],
                "StreamingMovies": ["No", "Yes", "No internet service"][index % 3],
                "Contract": ["Month-to-month", "One year", "Two year"][index % 3],
                "PaperlessBilling": "Yes" if index % 2 == 0 else "No",
                "PaymentMethod": [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ][index % 4],
                "MonthlyCharges": 20.0 + (index % 10) * 9.5,
                "TotalCharges": 40.0 + index * 7.25,
                "Churn": "Yes" if index % 4 == 0 else "No",
            }
        )
    return pd.DataFrame(rows)


class TestFeatureConstants(unittest.TestCase):
    def test_feature_lists_match_dataset_roles(self) -> None:
        self.assertEqual(
            list(features.NUMERIC_FEATURES),
            ["tenure", "MonthlyCharges", "TotalCharges"],
        )
        self.assertEqual(len(features.CATEGORICAL_FEATURES), 16)
        self.assertIn("SeniorCitizen", features.CATEGORICAL_FEATURES)
        self.assertEqual(
            set(features.FEATURE_COLUMNS),
            set(features.NUMERIC_FEATURES) | set(features.CATEGORICAL_FEATURES),
        )
        self.assertNotIn(ID_COLUMN, features.FEATURE_COLUMNS)
        self.assertNotIn(TARGET_COLUMN, features.FEATURE_COLUMNS)


class TestSplitFeaturesTarget(unittest.TestCase):
    def test_drops_identifier_and_target_without_mutating_input(self) -> None:
        frame = make_model_frame()
        original = frame.copy(deep=True)

        x_data, y_data = features.split_features_target(frame)

        self.assertEqual(set(x_data.columns), set(features.FEATURE_COLUMNS))
        self.assertNotIn(ID_COLUMN, x_data.columns)
        self.assertNotIn(TARGET_COLUMN, x_data.columns)
        self.assertEqual(y_data.name, TARGET_COLUMN)
        self.assertTrue(y_data.equals(frame[TARGET_COLUMN]))
        x_data.loc[x_data.index[0], "tenure"] = -1
        pd.testing.assert_frame_equal(frame, original)

    def test_supports_additional_drop_columns(self) -> None:
        frame = make_model_frame()
        x_data, _ = features.split_features_target(frame, drop_columns=["gender"])
        self.assertNotIn("gender", x_data.columns)

    def test_missing_target_column_raises(self) -> None:
        frame = make_model_frame().drop(columns=[TARGET_COLUMN])
        with self.assertRaisesRegex(KeyError, "Target column 'Churn'"):
            features.split_features_target(frame)


class TestEncodeTarget(unittest.TestCase):
    def test_maps_no_to_zero_and_yes_to_one(self) -> None:
        y_data = pd.Series(["No", "Yes", "Yes", "No"], index=[10, 20, 30, 40], name="Churn")
        encoded = features.encode_target(y_data)

        self.assertEqual(encoded.tolist(), [0, 1, 1, 0])
        self.assertEqual(str(encoded.dtype), "int8")
        self.assertEqual(encoded.name, "Churn")
        self.assertEqual(encoded.index.tolist(), [10, 20, 30, 40])

    def test_rejects_unexpected_and_missing_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "unexpected labels"):
            features.encode_target(pd.Series(["No", "Maybe"], name="Churn"))
        with self.assertRaisesRegex(ValueError, "missing labels"):
            features.encode_target(pd.Series(["No", None], name="Churn"))


class TestSplitTrainTest(unittest.TestCase):
    def test_stratified_split_is_disjoint_and_reproducible(self) -> None:
        frame = make_model_frame()
        original = frame.copy(deep=True)

        first = features.split_train_test(frame, test_size=0.2, random_state=42)
        second = features.split_train_test(frame, test_size=0.2, random_state=42)
        x_train, x_test, y_train, y_test = first

        self.assertEqual(len(x_train), 80)
        self.assertEqual(len(x_test), 20)
        self.assertEqual(len(x_train) + len(x_test), len(frame))
        self.assertEqual(len(y_train), 80)
        self.assertEqual(len(y_test), 20)
        self.assertTrue(x_train.index.is_unique)
        self.assertTrue(x_test.index.is_unique)
        self.assertTrue(x_train.index.intersection(x_test.index).empty)
        self.assertNotIn(ID_COLUMN, x_train.columns)
        self.assertNotIn(TARGET_COLUMN, x_train.columns)
        self.assertNotIn(ID_COLUMN, x_test.columns)
        self.assertNotIn(TARGET_COLUMN, x_test.columns)

        # 100 rows with 25 Yes labels -> 80 train rows with 20 Yes and 20 test rows with 5 Yes.
        self.assertEqual(int(y_train.sum()), 20)
        self.assertEqual(int(y_test.sum()), 5)
        self.assertAlmostEqual(float(y_train.mean()), 0.25)
        self.assertAlmostEqual(float(y_test.mean()), 0.25)

        pd.testing.assert_frame_equal(first[0], second[0])
        pd.testing.assert_series_equal(first[2], second[2])
        pd.testing.assert_frame_equal(frame, original)

    def test_non_stratified_option_is_supported(self) -> None:
        frame = make_model_frame()
        x_train, x_test, y_train, y_test = features.split_train_test(
            frame, test_size=0.2, random_state=7, stratify=False
        )
        self.assertEqual(len(x_train), 80)
        self.assertEqual(len(x_test), 20)
        self.assertTrue(x_train.index.intersection(x_test.index).empty)
        self.assertEqual(len(y_train), len(x_train))
        self.assertEqual(len(y_test), len(x_test))


class TestBuildPreprocessor(unittest.TestCase):
    def test_handles_missing_values_and_scales_numeric_features(self) -> None:
        train = pd.DataFrame(
            {
                "tenure": [1.0, 2.0, np.nan, 4.0],
                "MonthlyCharges": [10.0, np.nan, 30.0, 40.0],
                "Contract": ["Month-to-month", None, "Two year", "Month-to-month"],
            }
        )
        test = pd.DataFrame(
            {
                "tenure": [np.nan, 10.0],
                "MonthlyCharges": [np.nan, 100.0],
                "Contract": [None, "Unseen contract"],
            }
        )
        preprocessor = features.build_preprocessor(
            numeric_features=["tenure", "MonthlyCharges"],
            categorical_features=["Contract"],
        )

        transformed_train = preprocessor.fit_transform(train)
        self.assertEqual(transformed_train.shape, (4, 4))
        self.assertFalse(np.isnan(transformed_train).any())

        numeric_pipeline = preprocessor.named_transformers_["num"]
        categorical_pipeline = preprocessor.named_transformers_["cat"]
        numeric_imputer = numeric_pipeline.named_steps["imputer"]
        categorical_imputer = categorical_pipeline.named_steps["imputer"]
        encoder = categorical_pipeline.named_steps["encoder"]
        scaler = numeric_pipeline.named_steps["scaler"]

        # Statistics come from the training fold only: tenure median=2,
        # MonthlyCharges median=30, Contract mode=Month-to-month.
        np.testing.assert_allclose(numeric_imputer.statistics_, [2.0, 30.0])
        self.assertEqual(categorical_imputer.statistics_[0], "Month-to-month")
        self.assertEqual(encoder.categories_[0].tolist(), ["Month-to-month", "Two year"])

        # Filled training values are [1, 2, 2, 4] and [10, 30, 30, 40].
        np.testing.assert_allclose(scaler.mean_, [2.25, 27.5])
        self.assertEqual(
            list(preprocessor.get_feature_names_out()),
            [
                "num__tenure",
                "num__MonthlyCharges",
                "cat__Contract_Month-to-month",
                "cat__Contract_Two year",
            ],
        )

        fitted_mean = scaler.mean_.copy()
        fitted_scale = scaler.scale_.copy()
        transformed_test = preprocessor.transform(test)
        self.assertEqual(transformed_test.shape, (2, 4))
        self.assertFalse(np.isnan(transformed_test).any())
        np.testing.assert_allclose(scaler.mean_, fitted_mean)
        np.testing.assert_allclose(scaler.scale_, fitted_scale)

        # Test missing values use training statistics, not test statistics.
        expected_numeric = (np.array([2.0, 30.0]) - fitted_mean) / fitted_scale
        np.testing.assert_allclose(transformed_test[0, :2], expected_numeric)

        # Missing category -> training mode; unseen category -> all-zero block.
        np.testing.assert_allclose(transformed_test[0, 2:], [1.0, 0.0])
        np.testing.assert_allclose(transformed_test[1, 2:], [0.0, 0.0])

    def test_default_pipeline_handles_full_telco_features(self) -> None:
        frame = make_model_frame()
        x_data, _ = features.split_features_target(frame)
        x_data.loc[x_data.index[0], "tenure"] = np.nan
        x_data.loc[x_data.index[1], "MonthlyCharges"] = np.nan
        x_data.loc[x_data.index[2], "Contract"] = None
        x_data.loc[x_data.index[3], "SeniorCitizen"] = np.nan

        preprocessor = features.build_preprocessor()
        transformed = preprocessor.fit_transform(x_data)

        self.assertEqual(transformed.shape, (100, 46))
        self.assertFalse(np.isnan(transformed).any())
        self.assertEqual(len(preprocessor.get_feature_names_out()), 46)

    def test_rejects_empty_or_overlapping_feature_lists(self) -> None:
        with self.assertRaisesRegex(ValueError, "At least one"):
            features.build_preprocessor(numeric_features=[], categorical_features=[])
        with self.assertRaisesRegex(ValueError, "both numeric and categorical"):
            features.build_preprocessor(
                numeric_features=["tenure"], categorical_features=["tenure"]
            )


class TestBuildModelPipeline(unittest.TestCase):
    def test_fits_and_predicts_inside_single_pipeline(self) -> None:
        frame = make_model_frame()
        x_train, x_test, y_train, y_test = features.split_train_test(frame)
        x_test = x_test.copy()
        x_test.loc[x_test.index[0], "Contract"] = "Unknown contract"
        x_test.loc[x_test.index[1], "MonthlyCharges"] = np.nan

        pipeline = features.build_model_pipeline(LogisticRegression(max_iter=1000, random_state=0))
        self.assertIn("preprocessor", pipeline.named_steps)
        self.assertIn("model", pipeline.named_steps)

        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        probabilities = pipeline.predict_proba(x_test)

        self.assertEqual(predictions.shape, (len(x_test),))
        self.assertTrue(set(predictions).issubset({0, 1}))
        self.assertEqual(probabilities.shape, (len(x_test), 2))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertEqual(len(y_test), len(x_test))


if __name__ == "__main__":
    unittest.main()
