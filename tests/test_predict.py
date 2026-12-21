"""Tests for inference helpers in ``churn_prediction.predict``."""

import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from churn_prediction.config import DEFAULT_DECISION_THRESHOLD
from churn_prediction.features import FEATURE_COLUMNS, build_model_pipeline
from churn_prediction.predict import PredictionError, load_model, predict_churn
from tests.helpers import make_customer_frame


class FakeModel:
    """Deterministic model returning configured class probabilities."""

    def __init__(self, probabilities: object) -> None:
        self.probabilities = probabilities
        self.seen_columns: list[str] | None = None

    def predict_proba(self, customers: pd.DataFrame) -> np.ndarray:
        self.seen_columns = list(customers.columns)
        return np.asarray(self.probabilities)

    def predict(self, customers: pd.DataFrame) -> np.ndarray:
        return np.argmax(self.predict_proba(customers), axis=1)


class FailingModel:
    """Model that raises during prediction."""

    def predict_proba(self, customers: pd.DataFrame) -> np.ndarray:
        raise RuntimeError("inference exploded")


class WrongClassesModel:
    """Model with an unexpected class ordering for load_model validation."""

    def __init__(self) -> None:
        self.classes_ = [1, 0]

    def predict_proba(self, customers: pd.DataFrame) -> np.ndarray:
        return np.ones((len(customers), 2)) / 2


class NoPredictProbaModel:
    """Serializable object that does not implement predict_proba."""


class TestLoadModel(unittest.TestCase):
    def test_loads_fitted_pipeline_and_scores_customers(self) -> None:
        frame = make_customer_frame(n_rows=40, include_target=True)
        features = frame.drop(columns=["customerID", "Churn"])
        target = frame["Churn"].map({"No": 0, "Yes": 1})
        pipeline = build_model_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"))
        pipeline.fit(features, target)

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "model.joblib"
            joblib.dump(pipeline, model_path)
            loaded = load_model(model_path)

        scores = predict_churn(loaded, features.head(4))
        self.assertEqual(len(scores), 4)
        self.assertTrue(scores["churn_probability"].between(0, 1).all())

    def test_rejects_missing_or_invalid_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            with self.assertRaisesRegex(FileNotFoundError, "not found"):
                load_model(root / "missing.joblib")

            no_proba_path = root / "no_proba.joblib"
            joblib.dump(NoPredictProbaModel(), no_proba_path)
            with self.assertRaisesRegex(TypeError, "predict_proba"):
                load_model(no_proba_path)

            wrong_classes_path = root / "wrong_classes.joblib"
            joblib.dump(WrongClassesModel(), wrong_classes_path)
            with self.assertRaisesRegex(ValueError, "classes"):
                load_model(wrong_classes_path)

        with self.assertRaisesRegex(TypeError, "model_path"):
            load_model(123)


class TestPredictChurn(unittest.TestCase):
    def test_returns_probability_label_and_preserves_identifier(self) -> None:
        frame = make_customer_frame(n_rows=2)
        frame.index = [10, 20]
        model = FakeModel([[0.4, 0.6], [0.9, 0.1]])

        result = predict_churn(model, frame)

        self.assertEqual(list(result.index), [10, 20])
        self.assertEqual(
            list(result.columns),
            [
                "customerID",
                "churn_probability",
                "churn_prediction",
                "churn_label",
            ],
        )
        np.testing.assert_allclose(result["churn_probability"], [0.6, 0.1])
        self.assertEqual(result["churn_prediction"].tolist(), [True, False])
        self.assertEqual(result["churn_label"].tolist(), ["Yes", "No"])
        self.assertEqual(result["customerID"].tolist(), ["0000-TEST", "0001-TEST"])
        self.assertEqual(model.seen_columns, list(FEATURE_COLUMNS))

    def test_threshold_controls_binary_prediction(self) -> None:
        frame = make_customer_frame(n_rows=1)
        model = FakeModel([[0.5, 0.5]])

        default = predict_churn(model, frame)
        above = predict_churn(model, frame, threshold=0.51)

        self.assertEqual(default["churn_prediction"].tolist(), [True])
        self.assertEqual(above["churn_prediction"].tolist(), [False])

    def test_default_threshold_is_point_five(self) -> None:
        self.assertEqual(DEFAULT_DECISION_THRESHOLD, 0.5)

    def test_omits_identifier_when_absent_and_ignores_extra_columns(self) -> None:
        frame = make_customer_frame(n_rows=1, include_id=False)
        frame["ignored_column"] = "value"
        model = FakeModel([[0.2, 0.8]])

        result = predict_churn(model, frame)

        self.assertNotIn("customerID", result.columns)
        self.assertEqual(model.seen_columns, list(FEATURE_COLUMNS))

    def test_validates_inputs(self) -> None:
        valid = make_customer_frame(n_rows=1)
        model = FakeModel([[0.5, 0.5]])

        with self.assertRaisesRegex(TypeError, "DataFrame"):
            predict_churn(model, [])
        with self.assertRaisesRegex(ValueError, "at least one row"):
            predict_churn(model, valid.iloc[0:0])
        with self.assertRaisesRegex(ValueError, "Missing required feature columns"):
            predict_churn(model, valid.drop(columns=["tenure"]))
        with self.assertRaisesRegex(TypeError, "numeric"):
            predict_churn(model, valid, threshold="0.5")
        with self.assertRaisesRegex(TypeError, "numeric"):
            predict_churn(model, valid, threshold=True)
        for bad_threshold in (0, 1, -0.1, 1.5):
            with (
                self.subTest(threshold=bad_threshold),
                self.assertRaisesRegex(ValueError, "between 0 and 1"),
            ):
                predict_churn(model, valid, threshold=bad_threshold)
        with self.assertRaisesRegex(TypeError, "predict_proba"):
            predict_churn(NoPredictProbaModel(), valid)

    def test_wraps_model_failures_and_invalid_outputs(self) -> None:
        frame = make_customer_frame(n_rows=2)
        bad_outputs = [
            [[0.4, 0.6]],
            [[0.4, 0.6, 0.0], [0.2, 0.8, 0.0]],
            [[0.4], [0.2]],
            [[0.4, np.nan], [0.2, 0.8]],
            [[0.4, -0.1], [0.2, 0.8]],
            [[0.4, 1.2], [0.2, 0.8]],
        ]
        with self.assertRaisesRegex(PredictionError, "failed to generate"):
            predict_churn(FailingModel(), frame)
        for index, bad_output in enumerate(bad_outputs):
            with self.subTest(case=index), self.assertRaises(PredictionError):
                predict_churn(FakeModel(bad_output), frame)


if __name__ == "__main__":
    unittest.main()
