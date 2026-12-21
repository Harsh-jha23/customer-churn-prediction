"""Inference helpers for scoring new customer records."""

from pathlib import Path

import pandas as pd


def load_model(model_path: Path) -> object:
    """Load a saved model artifact from ``model_path``.

    TODO: Load the fitted preprocessing + model pipeline with joblib.
    """
    raise NotImplementedError("Model loading has not been implemented yet.")


def predict_churn(model: object, customers: pd.DataFrame) -> pd.DataFrame:
    """Score customer records and return churn probabilities and/or labels.

    TODO: Preserve a customer identifier column in the output so predictions
    can be joined back to CRM records.
    """
    raise NotImplementedError("Batch prediction has not been implemented yet.")
