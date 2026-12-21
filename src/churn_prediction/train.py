"""Model training entry points."""

from pathlib import Path

import pandas as pd

from .config import MODELS_DIR, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE


def train_model(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
    models_dir: Path = MODELS_DIR,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Path:
    """Train and save the churn model, returning the saved artifact path.

    TODO:
    1. Split features and target with ``features.split_features_target``.
    2. Create a stratified train/test split.
    3. Fit preprocessing and a baseline classifier inside one scikit-learn Pipeline.
    4. Evaluate on the test set with ``evaluate``.
    5. Persist the fitted pipeline to ``models_dir`` (for example with joblib).
    """
    raise NotImplementedError("Model training has not been implemented yet.")
