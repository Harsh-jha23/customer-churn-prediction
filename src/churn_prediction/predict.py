"""Inference helpers for scoring new customer records."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import DEFAULT_DECISION_THRESHOLD, DEFAULT_MODEL_PATH, ID_COLUMN
from .features import FEATURE_COLUMNS

CHURN_PROBABILITY_COLUMN = "churn_probability"
CHURN_PREDICTION_COLUMN = "churn_prediction"
CHURN_LABEL_COLUMN = "churn_label"


class PredictionError(RuntimeError):
    """Raised when a loaded model cannot produce valid churn predictions."""


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> object:
    """Load and validate a saved churn model artifact.

    Joblib deserialization can execute arbitrary Python code. Only load
    artifacts produced by your own training pipeline or another trusted source;
    treat ``CHURN_MODEL_PATH`` and the mounted ``models/`` directory as a trust
    boundary and restrict who can write to them.

    Args:
        model_path: Path to a joblib-serialized preprocessing + estimator
            pipeline. Defaults to ``models/churn_model.joblib``.

    Returns:
        The loaded model object.

    Raises:
        FileNotFoundError: If the artifact path does not exist or is not a file.
        TypeError: If the loaded object does not implement ``predict_proba``.
        ValueError: If the loaded classifier's classes are not ``[0, 1]``.
    """
    if not isinstance(model_path, (str, Path)):
        raise TypeError("model_path must be a string or pathlib.Path.")
    path = Path(model_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found at {path}.")
    model = joblib.load(path)
    if not callable(getattr(model, "predict_proba", None)):
        raise TypeError("Loaded model must implement predict_proba().")
    classes = getattr(model, "classes_", None)
    if classes is not None and list(classes) != [0, 1]:
        raise ValueError(f"Loaded model classes must be [0, 1], got {list(classes)!r}.")
    return model


def predict_churn(
    model: object,
    customers: pd.DataFrame,
    threshold: float = DEFAULT_DECISION_THRESHOLD,
) -> pd.DataFrame:
    """Score customer records and return churn probabilities and labels.

    Preprocessing is part of the loaded pipeline, so this function accepts raw
    Telco customer feature columns. The target and any extra columns are ignored.
    A ``customerID`` column is preserved in the output when present so batch
    predictions can be joined back to CRM records.

    Args:
        model: Fitted classifier or pipeline implementing ``predict_proba``.
        customers: DataFrame with at least the 19 raw customer feature columns.
        threshold: Probability threshold used to convert churn probabilities into
            binary predictions. Must be strictly between 0 and 1.

    Returns:
        A DataFrame aligned to ``customers.index`` with columns
        ``churn_probability`` (class-1 probability), ``churn_prediction``
        (boolean), and ``churn_label`` (``Yes``/``No``), plus ``customerID``
        when that column was provided.

    Raises:
        TypeError: If inputs have the wrong types or the model lacks
            ``predict_proba``.
        ValueError: If the frame is empty, required feature columns are missing,
            or ``threshold`` is outside ``(0, 1)``.
        PredictionError: If the model raises an error or returns malformed or
            out-of-range probabilities.
    """
    if not isinstance(customers, pd.DataFrame):
        raise TypeError("customers must be a pandas DataFrame.")
    if customers.empty:
        raise ValueError("customers must contain at least one row.")
    missing = [column for column in FEATURE_COLUMNS if column not in customers.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("threshold must be a numeric value.")
    threshold_value = float(threshold)
    if not 0 < threshold_value < 1:
        raise ValueError("threshold must be strictly between 0 and 1.")

    predict_proba = getattr(model, "predict_proba", None)
    if not callable(predict_proba):
        raise TypeError("model must implement predict_proba().")

    features = customers.loc[:, list(FEATURE_COLUMNS)].copy()
    try:
        probabilities = np.asarray(predict_proba(features), dtype=float)
    except Exception as exc:
        raise PredictionError("Model failed to generate churn probabilities.") from exc

    if probabilities.ndim != 2 or probabilities.shape != (len(features), 2):
        raise PredictionError(
            "Model predict_proba output must have shape "
            f"({len(features)}, 2), got {probabilities.shape}."
        )
    churn_probability = probabilities[:, 1]
    if (
        not np.all(np.isfinite(churn_probability))
        or np.any(churn_probability < 0)
        or np.any(churn_probability > 1)
    ):
        raise PredictionError("Model returned churn probabilities outside [0, 1].")

    predicted = churn_probability >= threshold_value
    output = pd.DataFrame(index=customers.index)
    if ID_COLUMN in customers.columns:
        output[ID_COLUMN] = customers[ID_COLUMN].to_numpy()
    output[CHURN_PROBABILITY_COLUMN] = churn_probability
    output[CHURN_PREDICTION_COLUMN] = predicted
    output[CHURN_LABEL_COLUMN] = np.where(predicted, "Yes", "No")
    return output
