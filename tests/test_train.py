"""Tests for baseline model training, selection, and persistence."""

import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from churn_prediction import train


def make_training_frame(n_rows: int = 100) -> pd.DataFrame:
    """Return a small, complete Telco-like frame with 25% churners."""
    index = np.arange(n_rows)
    return pd.DataFrame(
        {
            "customerID": [f"{value:04d}-TEST" for value in index],
            "gender": np.where(index % 2 == 0, "Female", "Male"),
            "SeniorCitizen": (index % 5 == 0).astype(int),
            "Partner": np.where(index % 2 == 0, "Yes", "No"),
            "Dependents": np.where(index % 3 == 0, "Yes", "No"),
            "tenure": index % 72,
            "PhoneService": np.where(index % 2 == 0, "Yes", "No"),
            "MultipleLines": np.array(["No", "Yes", "No phone service"])[index % 3],
            "InternetService": np.array(["DSL", "Fiber optic", "No"])[index % 3],
            "OnlineSecurity": np.array(["No", "Yes", "No internet service"])[index % 3],
            "OnlineBackup": np.array(["No", "Yes", "No internet service"])[index % 3],
            "DeviceProtection": np.array(["No", "Yes", "No internet service"])[index % 3],
            "TechSupport": np.array(["No", "Yes", "No internet service"])[index % 3],
            "StreamingTV": np.array(["No", "Yes", "No internet service"])[index % 3],
            "StreamingMovies": np.array(["No", "Yes", "No internet service"])[index % 3],
            "Contract": np.array(["Month-to-month", "One year", "Two year"])[index % 3],
            "PaperlessBilling": np.where(index % 2 == 0, "Yes", "No"),
            "PaymentMethod": np.array(
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ]
            )[index % 4],
            "MonthlyCharges": 20.0 + (index % 10) * 9.5,
            "TotalCharges": 40.0 + index * 7.25,
            "Churn": np.where(index % 4 == 0, "Yes", "No"),
        }
    )


class TestBuildCandidateModels(unittest.TestCase):
    def test_returns_three_configured_pipelines(self) -> None:
        candidates = train.build_candidate_models(random_state=42)

        self.assertEqual(list(candidates), list(train.MODEL_NAMES))
        for pipeline in candidates.values():
            self.assertIsInstance(pipeline, Pipeline)
            self.assertIn("preprocessor", pipeline.named_steps)
            self.assertIn("model", pipeline.named_steps)
            estimator = pipeline.named_steps["model"]
            self.assertEqual(estimator.class_weight, "balanced")
            self.assertEqual(estimator.random_state, 42)

    def test_uses_expected_estimator_classes(self) -> None:
        candidates = train.build_candidate_models()
        estimator_names = {
            name: type(pipeline.named_steps["model"]).__name__
            for name, pipeline in candidates.items()
        }

        self.assertEqual(
            estimator_names,
            {
                "Logistic Regression": "LogisticRegression",
                "Decision Tree": "DecisionTreeClassifier",
                "Random Forest": "RandomForestClassifier",
            },
        )


class TestTrainAndCompareModels(unittest.TestCase):
    def test_returns_metric_table_and_fitted_pipelines(self) -> None:
        frame = make_training_frame()

        results, fitted_models = train.train_and_compare_models(frame)

        self.assertEqual(list(results.index), list(train.MODEL_NAMES))
        self.assertEqual(list(results.columns), ["precision", "recall", "f1", "roc_auc"])
        self.assertEqual(set(fitted_models), set(train.MODEL_NAMES))
        self.assertFalse(results.isna().any().any())
        for metric in results.columns:
            self.assertTrue(results[metric].between(0.0, 1.0).all())
        for pipeline in fitted_models.values():
            self.assertIsInstance(pipeline, Pipeline)
            probabilities = pipeline.predict_proba(
                frame.drop(columns=["customerID", "Churn"]).head(5)
            )
            self.assertEqual(probabilities.shape, (5, 2))
            self.assertTrue(np.isfinite(probabilities).all())

    def test_split_and_training_are_reproducible(self) -> None:
        frame = make_training_frame()
        first_results, _ = train.train_and_compare_models(frame, random_state=42)
        second_results, _ = train.train_and_compare_models(frame, random_state=42)
        pd.testing.assert_frame_equal(first_results, second_results)


class TestModelSelectionAndPersistence(unittest.TestCase):
    def test_select_best_model_uses_requested_metric(self) -> None:
        results = pd.DataFrame(
            {
                "precision": [0.60, 0.50],
                "recall": [0.50, 0.70],
                "f1": [0.55, 0.60],
                "roc_auc": [0.82, 0.85],
            },
            index=["Model A", "Model B"],
        )

        self.assertEqual(train.select_best_model(results, metric="precision"), "Model A")
        self.assertEqual(train.select_best_model(results, metric="f1"), "Model B")
        self.assertEqual(train.select_best_model(results, metric="roc_auc"), "Model B")

    def test_select_best_model_validates_inputs(self) -> None:
        results = pd.DataFrame(
            {"precision": [0.5]},
            index=["Model A"],
        )
        with self.assertRaisesRegex(KeyError, "Metric 'missing'"):
            train.select_best_model(results, metric="missing")
        with self.assertRaisesRegex(ValueError, "empty results"):
            train.select_best_model(results.iloc[0:0], metric="precision")

    def test_train_model_saves_loadable_best_pipeline(self) -> None:
        frame = make_training_frame()
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_path = train.train_model(
                frame,
                models_dir=Path(tmp_dir),
                random_state=42,
            )

            self.assertEqual(artifact_path, Path(tmp_dir) / train.MODEL_ARTIFACT_NAME)
            self.assertTrue(artifact_path.is_file())
            loaded_pipeline = joblib.load(artifact_path)
            self.assertIsInstance(loaded_pipeline, Pipeline)
            predictions = loaded_pipeline.predict(
                frame.drop(columns=["customerID", "Churn"]).head(5)
            )
            self.assertEqual(len(predictions), 5)
            self.assertTrue(set(predictions).issubset({0, 1}))

    def test_save_model_creates_parent_directory(self) -> None:
        frame = make_training_frame()
        pipeline = train.build_candidate_models()["Logistic Regression"]
        pipeline.fit(
            frame.drop(columns=["customerID", "Churn"]),
            frame["Churn"].map({"No": 0, "Yes": 1}),
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            destination = Path(tmp_dir) / "nested" / "model.joblib"
            saved = train.save_model(pipeline, destination)

            self.assertEqual(saved, destination)
            self.assertTrue(destination.is_file())


if __name__ == "__main__":
    unittest.main()
