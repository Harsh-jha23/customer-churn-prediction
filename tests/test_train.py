"""Tests for tuned model training, selection, and persistence."""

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

from churn_prediction import evaluate, train

COMPACT_GRIDS = {
    "Logistic Regression": {"model__alpha": [0.1, 1.0]},
    "Decision Tree": {
        "model__max_depth": [4, 8],
        "model__min_samples_leaf": [10, 20],
    },
    "Random Forest": {
        "model__max_depth": [4, 8],
        "model__min_samples_leaf": [2],
    },
    "XGBoost": {
        "model__max_depth": [2, 4],
        "model__n_estimators": [20, 40],
    },
}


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
    def test_returns_four_configured_pipelines(self) -> None:
        candidates = train.build_candidate_models(
            random_state=42,
            scale_pos_weight=3.5,
        )

        self.assertEqual(list(candidates), list(train.MODEL_NAMES))
        for model_name, pipeline in candidates.items():
            with self.subTest(model_name=model_name):
                self.assertIsInstance(pipeline, Pipeline)
                self.assertIn("preprocessor", pipeline.named_steps)
                self.assertIn("model", pipeline.named_steps)
                estimator = pipeline.named_steps["model"]
                self.assertEqual(estimator.random_state, 42)
        for model_name in ("Logistic Regression", "Decision Tree", "Random Forest"):
            estimator = candidates[model_name].named_steps["model"]
            self.assertEqual(estimator.class_weight, "balanced")
        xgboost_estimator = candidates["XGBoost"].named_steps["model"]
        self.assertEqual(xgboost_estimator.scale_pos_weight, 3.5)
        self.assertEqual(xgboost_estimator.eval_metric, "logloss")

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
                "XGBoost": "XGBClassifier",
            },
        )


class TestScalePosWeight(unittest.TestCase):
    def test_computes_negative_to_positive_ratio(self) -> None:
        self.assertEqual(
            train.compute_scale_pos_weight(pd.Series([0, 0, 0, 1])),
            3.0,
        )

    def test_rejects_single_class_or_invalid_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "Both binary classes"):
            train.compute_scale_pos_weight(pd.Series([0, 0, 0]))
        with self.assertRaisesRegex(ValueError, "Both binary classes"):
            train.compute_scale_pos_weight(pd.Series([0, 1, 2]))


class TestParamGrids(unittest.TestCase):
    def test_every_candidate_has_a_non_empty_model_grid(self) -> None:
        grids = train.build_param_grids()

        self.assertEqual(set(grids), set(train.MODEL_NAMES))
        for model_name, grid in grids.items():
            with self.subTest(model_name=model_name):
                self.assertTrue(grid)
                for parameter, values in grid.items():
                    self.assertTrue(parameter.startswith("model__"))
                    self.assertTrue(values)
        self.assertIn("model__alpha", grids["Logistic Regression"])
        self.assertIn("model__max_depth", grids["XGBoost"])


class TestTrainAndCompareModels(unittest.TestCase):
    def test_returns_cv_and_test_tables_with_fitted_pipelines(self) -> None:
        frame = make_training_frame()

        cv_results, test_results, fitted_models, best_params = train.train_and_compare_models(
            frame,
            cv_folds=2,
            param_grids=COMPACT_GRIDS,
            random_state=42,
        )

        self.assertEqual(list(cv_results.index), list(train.MODEL_NAMES))
        self.assertEqual(list(test_results.index), list(train.MODEL_NAMES))
        self.assertEqual(list(test_results.columns), list(evaluate.METRIC_NAMES))
        for metric in evaluate.METRIC_NAMES:
            self.assertIn(metric, cv_results.columns)
            self.assertIn(f"{metric}_std", cv_results.columns)
            self.assertFalse(cv_results[metric].isna().any())
            self.assertFalse(test_results[metric].isna().any())
            self.assertTrue(cv_results[metric].between(0.0, 1.0).all())
            self.assertTrue(test_results[metric].between(0.0, 1.0).all())
        self.assertEqual(set(fitted_models), set(train.MODEL_NAMES))
        self.assertEqual(set(best_params), set(train.MODEL_NAMES))
        for model_name, pipeline in fitted_models.items():
            self.assertIsInstance(pipeline, Pipeline)
            for parameter, value in best_params[model_name].items():
                self.assertIn(parameter, COMPACT_GRIDS[model_name])
                self.assertIn(value, COMPACT_GRIDS[model_name][parameter])
            probabilities = pipeline.predict_proba(
                frame.drop(columns=["customerID", "Churn"]).head(5)
            )
            self.assertEqual(probabilities.shape, (5, 2))
            self.assertTrue(np.isfinite(probabilities).all())

    def test_split_and_tuning_are_reproducible(self) -> None:
        frame = make_training_frame()
        first = train.train_and_compare_models(
            frame,
            cv_folds=2,
            param_grids=COMPACT_GRIDS,
            random_state=42,
        )
        second = train.train_and_compare_models(
            frame,
            cv_folds=2,
            param_grids=COMPACT_GRIDS,
            random_state=42,
        )

        pd.testing.assert_frame_equal(first[0], second[0])
        pd.testing.assert_frame_equal(first[1], second[1])
        self.assertEqual(first[3], second[3])

    def test_rejects_missing_parameter_grid(self) -> None:
        frame = make_training_frame()
        incomplete_grids = dict(COMPACT_GRIDS)
        del incomplete_grids["XGBoost"]
        with self.assertRaisesRegex(KeyError, "Missing parameter grids"):
            train.train_and_compare_models(
                frame,
                cv_folds=2,
                param_grids=incomplete_grids,
            )


class TestModelSelectionAndPersistence(unittest.TestCase):
    def test_select_best_model_uses_requested_metric(self) -> None:
        results = pd.DataFrame(
            {
                "precision": [0.60, 0.50],
                "recall": [0.50, 0.70],
                "f1": [0.55, 0.60],
                "average_precision": [0.65, 0.67],
                "roc_auc": [0.82, 0.85],
            },
            index=["Model A", "Model B"],
        )

        self.assertEqual(train.select_best_model(results, metric="precision"), "Model A")
        self.assertEqual(train.select_best_model(results, metric="f1"), "Model B")
        self.assertEqual(
            train.select_best_model(results, metric="average_precision"),
            "Model B",
        )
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
                cv_folds=2,
                param_grids=COMPACT_GRIDS,
                track_mlflow=False,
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
