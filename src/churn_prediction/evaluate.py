"""Evaluation metrics and reporting helpers."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

METRIC_NAMES = ("precision", "recall", "f1", "average_precision", "roc_auc")
METRIC_LABELS = {
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "average_precision": "PR-AUC",
    "roc_auc": "ROC-AUC",
}
METRIC_COLORS = {
    "precision": "#4C78A8",
    "recall": "#F58518",
    "f1": "#54A24B",
    "average_precision": "#E45756",
    "roc_auc": "#B279A2",
}


def _positive_class_scores(model: object, x_test: object) -> np.ndarray:
    """Return churn-class scores for ROC-AUC and PR-AUC computation."""
    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(x_test))
        if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
            return probabilities[:, 1]
        raise ValueError(
            "predict_proba must return a 2D array with probabilities for both classes."
        )
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(x_test))
    raise ValueError("Model must implement predict_proba or decision_function to compute ROC-AUC.")


def evaluate_model(model: object, x_test: object, y_test: object) -> dict[str, float]:
    """Compute churn-class metrics for a fitted binary classifier.

    Precision, recall, and F1-score are computed for the positive class
    (``y = 1``, churn) at the model's default decision threshold. PR-AUC
    (average precision) and ROC-AUC use the predicted churn probability or
    decision score.

    Args:
        model: Fitted classifier or pipeline implementing ``predict`` and
            ``predict_proba`` (or ``decision_function``).
        x_test: Held-out feature rows.
        y_test: Held-out binary target values where ``1`` means churn.

    Returns:
        Dictionary with ``precision``, ``recall``, ``f1``,
        ``average_precision``, and ``roc_auc``.
    """
    y_pred = np.asarray(model.predict(x_test))
    y_true = np.asarray(y_test)
    y_score = _positive_class_scores(model, x_test)

    return {
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }


def plot_model_comparison(results: pd.DataFrame, output_path: str | Path) -> Path:
    """Save a grouped bar chart comparing model metrics.

    Args:
        results: DataFrame indexed by model name with the columns in
            ``METRIC_NAMES``.
        output_path: Destination path for the PNG chart.

    Returns:
        The saved chart path.

    Raises:
        ValueError: If any required metric column is missing.
    """
    missing = [metric for metric in METRIC_NAMES if metric not in results.columns]
    if missing:
        raise ValueError(f"Missing metric columns for plot: {missing}")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(11, 5.5))
    x_positions = np.arange(len(results.index))
    bar_width = 0.16

    for index, metric in enumerate(METRIC_NAMES):
        offset = (index - (len(METRIC_NAMES) - 1) / 2) * bar_width
        bars = axis.bar(
            x_positions + offset,
            results[metric].to_numpy(),
            bar_width,
            label=METRIC_LABELS[metric],
            color=METRIC_COLORS[metric],
        )
        axis.bar_label(bars, fmt="%.3f", padding=2, fontsize=7.5)

    axis.set_xticks(x_positions, labels=results.index)
    axis.set_ylim(0.0, 1.08)
    axis.set_ylabel("Held-out test score (positive class = Churn)")
    axis.set_title("Tuned model comparison on the held-out test set")
    axis.grid(axis="y", alpha=0.3)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        ncol=len(METRIC_NAMES),
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
    )

    figure.tight_layout()
    figure.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return destination
