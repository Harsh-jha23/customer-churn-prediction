"""Tests for SHAP global and individual explainability helpers."""

import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from churn_prediction import explain, features, train


def make_explainability_frame(n_rows: int = 120) -> pd.DataFrame:
    """Return a small, complete Telco-like frame with 25% churners."""
    index = np.arange(n_rows)
    return pd.DataFrame(
        {
            "customerID": [f"{value:04d}-EXPL" for value in index],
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


class TestShapExplanation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        frame = make_explainability_frame()
        cls.x_data = frame.drop(columns=["customerID", "Churn"])
        cls.y_data = frame["Churn"].map({"No": 0, "Yes": 1})
        pipeline = train.build_candidate_models(scale_pos_weight=3.0)["XGBoost"]
        pipeline.set_params(model__n_estimators=20)
        pipeline.fit(cls.x_data, cls.y_data)
        cls.pipeline = pipeline
        cls.sample = cls.x_data.head(12)
        cls.explanation = explain.compute_shap_explanation(
            pipeline,
            cls.sample,
            instance_names=[f"customer-{value}" for value in range(12)],
        )

    def test_groups_processed_columns_back_to_original_features(self) -> None:
        self.assertEqual(
            list(self.explanation.feature_names),
            list(features.FEATURE_COLUMNS),
        )
        self.assertEqual(self.explanation.values.shape, (12, 19))
        self.assertEqual(self.explanation.data.shape, (12, 19))
        self.assertEqual(
            list(self.explanation.instance_names),
            [f"customer-{value}" for value in range(12)],
        )
        self.assertEqual(self.explanation.output_names, "Churn log-odds")
        expected_data = self.sample.loc[:, list(features.FEATURE_COLUMNS)]
        self.assertEqual(self.explanation.data[0, 0], expected_data.iloc[0, 0])
        self.assertEqual(self.explanation.data[0, 3], expected_data.iloc[0, 3])

    def test_grouped_shap_values_are_additive_in_log_odds(self) -> None:
        preprocessor = self.pipeline.named_steps["preprocessor"]
        model = self.pipeline.named_steps["model"]
        transformed = preprocessor.transform(self.sample)
        margins = np.asarray(model.predict(transformed, output_margin=True), dtype=float)

        reconstructed = np.asarray(self.explanation.base_values) + self.explanation.values.sum(
            axis=1
        )
        np.testing.assert_allclose(reconstructed, margins, atol=1e-5)
        probabilities = self.pipeline.predict_proba(self.sample)[:, 1]
        np.testing.assert_allclose(
            probabilities,
            1.0 / (1.0 + np.exp(-margins)),
            atol=1e-5,
        )
        self.assertEqual(self.explanation.base_values.shape, (12,))
        self.assertTrue(np.allclose(self.explanation.base_values, self.explanation.base_values[0]))

    def test_global_feature_importance_is_sorted_and_aggregated(self) -> None:
        importance = explain.global_feature_importance(self.explanation)

        self.assertEqual(
            list(importance.columns),
            ["feature", "mean_abs_shap", "mean_signed_shap"],
        )
        self.assertEqual(
            set(importance["feature"]),
            set(features.FEATURE_COLUMNS),
        )
        self.assertTrue(
            importance["mean_abs_shap"].is_monotonic_decreasing,
        )
        self.assertTrue((importance["mean_abs_shap"] >= 0).all())
        by_feature = importance.set_index("feature")
        tenure_values = self.explanation.values[
            :, list(self.explanation.feature_names).index("tenure")
        ]
        self.assertAlmostEqual(
            float(by_feature.loc["tenure", "mean_abs_shap"]),
            float(np.mean(np.abs(tenure_values))),
        )
        self.assertAlmostEqual(
            float(by_feature.loc["tenure", "mean_signed_shap"]),
            float(np.mean(tenure_values)),
        )

    def test_individual_contributions_are_sorted_with_direction(self) -> None:
        contributions = explain.individual_contributions(self.explanation, row_position=2)

        self.assertEqual(
            list(contributions.columns),
            [
                "feature",
                "value",
                "shap_value",
                "abs_shap_value",
                "direction",
            ],
        )
        self.assertTrue(contributions["abs_shap_value"].is_monotonic_decreasing)
        self.assertTrue((contributions["abs_shap_value"] >= 0).all())
        expected_sum = float(np.sum(self.explanation.values[2]))
        self.assertAlmostEqual(float(contributions["shap_value"].sum()), expected_sum)
        for shap_value, direction in zip(
            contributions["shap_value"],
            contributions["direction"],
            strict=True,
        ):
            expected = (
                "increases churn"
                if shap_value > 0
                else "decreases churn"
                if shap_value < 0
                else "neutral"
            )
            self.assertEqual(direction, expected)

    def test_individual_contributions_supports_top_n_and_validation(self) -> None:
        top_five = explain.individual_contributions(
            self.explanation,
            row_position=1,
            top_n=5,
        )
        self.assertEqual(len(top_five), 5)
        self.assertEqual(
            list(top_five["feature"]),
            list(explain.individual_contributions(self.explanation, 1)["feature"].head(5)),
        )
        with self.assertRaises(ValueError):
            explain.individual_contributions(self.explanation, row_position=0, top_n=0)
        with self.assertRaises(IndexError):
            explain.individual_contributions(self.explanation, row_position=12)

    def test_explain_customer_returns_probability_and_contributions(self) -> None:
        customer = self.sample.iloc[[3]]
        result = explain.explain_customer(self.pipeline, customer)

        expected_probability = float(self.pipeline.predict_proba(customer)[0, 1])
        self.assertEqual(result["predicted_label"], int(self.pipeline.predict(customer)[0]))
        self.assertAlmostEqual(result["predicted_probability"], expected_probability)
        self.assertGreaterEqual(result["predicted_probability"], 0.0)
        self.assertLessEqual(result["predicted_probability"], 1.0)
        contributions = result["contributions"]
        self.assertIsInstance(contributions, pd.DataFrame)
        self.assertEqual(len(contributions), 19)
        self.assertAlmostEqual(
            float(result["prediction_log_odds"]),
            float(result["base_log_odds"]) + float(contributions["shap_value"].sum()),
            places=5,
        )

    def test_explain_customer_validates_single_row_frame(self) -> None:
        with self.assertRaises(TypeError):
            explain.explain_customer(self.pipeline, ["not", "a", "frame"])
        with self.assertRaisesRegex(ValueError, "exactly one row"):
            explain.explain_customer(self.pipeline, self.sample.head(2))
        with self.assertRaisesRegex(ValueError, "exactly one row"):
            explain.explain_customer(self.pipeline, self.sample.iloc[0:0])

    def test_compute_shap_explanation_validates_inputs(self) -> None:
        with self.assertRaises(TypeError):
            explain.compute_shap_explanation(self.pipeline, ["not", "a", "frame"])
        with self.assertRaisesRegex(ValueError, "at least one customer row"):
            explain.compute_shap_explanation(self.pipeline, self.sample.iloc[0:0])
        with self.assertRaisesRegex(ValueError, "Missing required feature columns"):
            explain.compute_shap_explanation(
                self.pipeline,
                self.sample.drop(columns=["Contract"]),
            )
        with self.assertRaisesRegex(ValueError, "number of customer rows"):
            explain.compute_shap_explanation(
                self.pipeline,
                self.sample.head(3),
                instance_names=["one"],
            )

    def test_compute_shap_explanation_requires_xgboost_pipeline(self) -> None:
        non_xgb_pipeline = Pipeline(
            steps=[
                ("preprocessor", features.build_preprocessor()),
                ("model", LogisticRegression()),
            ]
        )
        with self.assertRaisesRegex(TypeError, "XGBoost"):
            explain.compute_shap_explanation(non_xgb_pipeline, self.sample)
        with self.assertRaises(TypeError):
            explain.compute_shap_explanation({"not": "a pipeline"}, self.sample)
        incomplete = Pipeline(steps=[("preprocessor", features.build_preprocessor())])
        with self.assertRaisesRegex(ValueError, "preprocessor.*model"):
            explain.compute_shap_explanation(incomplete, self.sample)


class TestShapPlotsAndArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        frame = make_explainability_frame()
        cls.x_data = frame.drop(columns=["customerID", "Churn"])
        cls.y_data = frame["Churn"].map({"No": 0, "Yes": 1})
        pipeline = train.build_candidate_models(scale_pos_weight=3.0)["XGBoost"]
        pipeline.set_params(model__n_estimators=20)
        pipeline.fit(cls.x_data, cls.y_data)
        cls.pipeline = pipeline
        cls.sample = cls.x_data.head(15)
        cls.explanation = explain.compute_shap_explanation(pipeline, cls.sample)
        cls.importance = explain.global_feature_importance(cls.explanation)

    def test_saves_shap_figures_as_png(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            directory = Path(tmp_dir)
            paths = {
                "importance": explain.plot_global_importance(
                    self.importance,
                    directory / "importance.png",
                    max_features=6,
                ),
                "beeswarm": explain.plot_global_beeswarm(
                    self.explanation,
                    directory / "beeswarm.png",
                    max_display=8,
                ),
                "waterfall": explain.plot_customer_waterfall(
                    self.explanation,
                    row_position=0,
                    output_path=directory / "waterfall.png",
                    title="Customer explanation",
                    max_display=8,
                ),
            }
            for name, path in paths.items():
                with self.subTest(name=name):
                    self.assertTrue(path.is_file())
                    self.assertGreater(path.stat().st_size, 0)
                    self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_plot_helpers_validate_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            directory = Path(tmp_dir)
            with self.assertRaisesRegex(ValueError, "Missing columns"):
                explain.plot_global_importance(
                    self.importance.drop(columns=["mean_abs_shap"]),
                    directory / "bad.png",
                )
            with self.assertRaisesRegex(ValueError, "empty feature importance"):
                explain.plot_global_importance(
                    self.importance.iloc[0:0],
                    directory / "bad.png",
                )
            with self.assertRaisesRegex(ValueError, "max_features"):
                explain.plot_global_importance(
                    self.importance,
                    directory / "bad.png",
                    max_features=0,
                )
            with self.assertRaisesRegex(ValueError, "empty SHAP explanation"):
                explain.plot_global_beeswarm(
                    self.explanation[0:0],
                    directory / "bad.png",
                )
            with self.assertRaises(IndexError):
                explain.plot_customer_waterfall(
                    self.explanation,
                    row_position=99,
                    output_path=directory / "bad.png",
                )

    def test_generates_all_artifacts_with_individual_examples(self) -> None:
        customers = self.sample.copy()
        customers.index = pd.Index(
            [f"cust-{value}" for value in range(len(customers))],
            name="customerID",
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifacts = explain.generate_explainability_artifacts(
                self.pipeline,
                customers,
                y_data=self.y_data.iloc[: len(customers)],
                figures_dir=tmp_dir,
            )

            explanation = artifacts["explanation"]
            importance = artifacts["importance"]
            probabilities = artifacts["probabilities"]
            high_risk = artifacts["high_risk"]
            low_risk = artifacts["low_risk"]

            self.assertIsInstance(explanation, shap.Explanation)
            self.assertIsInstance(importance, pd.DataFrame)
            self.assertIsInstance(probabilities, np.ndarray)
            self.assertEqual(probabilities.shape, (len(customers),))
            self.assertEqual(high_risk["instance"], f"cust-{int(np.argmax(probabilities))}")
            self.assertEqual(low_risk["instance"], f"cust-{int(np.argmin(probabilities))}")
            self.assertEqual(
                high_risk["actual_label"], int(self.y_data.iloc[high_risk["row_position"]])
            )
            self.assertEqual(
                low_risk["actual_label"], int(self.y_data.iloc[low_risk["row_position"]])
            )
            self.assertEqual(
                set(artifacts["figure_paths"]),
                {
                    "global_importance",
                    "summary_beeswarm",
                    "high_risk_waterfall",
                    "low_risk_waterfall",
                },
            )
            for path in artifacts["figure_paths"].values():
                self.assertTrue(Path(path).is_file())
                self.assertEqual(Path(path).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_generates_artifacts_without_actual_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifacts = explain.generate_explainability_artifacts(
                self.pipeline,
                self.sample.head(6),
                figures_dir=tmp_dir,
            )
            self.assertIsNone(artifacts["high_risk"]["actual_label"])
            self.assertIsNone(artifacts["low_risk"]["actual_label"])

    def test_generates_artifacts_validates_target_length(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            self.assertRaisesRegex(ValueError, "aligned with x_data"),
        ):
            explain.generate_explainability_artifacts(
                self.pipeline,
                self.sample.head(6),
                y_data=self.y_data.head(5),
                figures_dir=tmp_dir,
            )


if __name__ == "__main__":
    unittest.main()
