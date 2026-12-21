"""Tests for evaluation metrics and reporting helpers."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from churn_prediction import evaluate


class FixedPredictionModel:
    """Small classifier stub with deterministic scores for metric checks."""

    def predict(self, x_data: object) -> np.ndarray:
        return np.array([1, 1, 0, 0])

    def predict_proba(self, x_data: object) -> np.ndarray:
        return np.array(
            [
                [0.1, 0.9],
                [0.2, 0.8],
                [0.7, 0.3],
                [0.9, 0.1],
            ]
        )


class DecisionOnlyModel:
    """Classifier stub with only decision scores (no probabilities)."""

    def predict(self, x_data: object) -> np.ndarray:
        return np.array([1, 0, 1, 0])

    def decision_function(self, x_data: object) -> np.ndarray:
        return np.array([0.9, 0.8, 0.7, 0.1])


class NoScoreModel:
    """Classifier stub that cannot produce ranking scores."""

    def predict(self, x_data: object) -> np.ndarray:
        return np.array([0, 1, 0, 1])


class TestEvaluateModel(unittest.TestCase):
    def test_computes_metrics_for_churn_class(self) -> None:
        y_true = pd.Series([1, 0, 1, 0])
        metrics = evaluate.evaluate_model(FixedPredictionModel(), None, y_true)

        self.assertEqual(list(metrics), list(evaluate.METRIC_NAMES))
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)
        self.assertAlmostEqual(metrics["average_precision"], 0.8333333333333333)
        self.assertAlmostEqual(metrics["roc_auc"], 0.75)

    def test_uses_decision_function_when_probabilities_are_absent(self) -> None:
        y_true = pd.Series([1, 0, 1, 0])
        metrics = evaluate.evaluate_model(DecisionOnlyModel(), None, y_true)

        self.assertAlmostEqual(metrics["precision"], 1.0)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["f1"], 1.0)
        self.assertAlmostEqual(metrics["average_precision"], 0.8333333333333333)
        self.assertAlmostEqual(metrics["roc_auc"], 0.75)

    def test_zero_division_returns_zero_metrics(self) -> None:
        class AllNegativeModel:
            def predict(self, x_data: object) -> np.ndarray:
                return np.zeros(4, dtype=int)

            def predict_proba(self, x_data: object) -> np.ndarray:
                return np.tile([0.9, 0.1], (4, 1))

        metrics = evaluate.evaluate_model(AllNegativeModel(), None, pd.Series([1, 0, 1, 0]))

        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["f1"], 0.0)
        self.assertAlmostEqual(metrics["average_precision"], 0.5)
        self.assertEqual(metrics["roc_auc"], 0.5)

    def test_requires_probability_or_decision_scores(self) -> None:
        with self.assertRaisesRegex(ValueError, "predict_proba or decision_function"):
            evaluate.evaluate_model(NoScoreModel(), None, pd.Series([1, 0, 1, 0]))


class TestPlotModelComparison(unittest.TestCase):
    def setUp(self) -> None:
        self.results = pd.DataFrame(
            {
                "precision": [0.50, 0.60],
                "recall": [0.80, 0.70],
                "f1": [0.61, 0.65],
                "average_precision": [0.72, 0.70],
                "roc_auc": [0.84, 0.83],
            },
            index=["Model A", "Model B"],
        )

    def test_saves_png_chart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "comparison.png"
            saved_path = evaluate.plot_model_comparison(self.results, output_path)

            self.assertEqual(saved_path, output_path)
            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)
            self.assertEqual(output_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_rejects_missing_metric_columns(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            self.assertRaisesRegex(ValueError, "Missing metric columns"),
        ):
            evaluate.plot_model_comparison(
                self.results.drop(columns=["roc_auc"]),
                Path(tmp_dir) / "comparison.png",
            )


if __name__ == "__main__":
    unittest.main()
