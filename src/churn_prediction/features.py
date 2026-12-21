"""Feature engineering and preprocessing helpers."""

import pandas as pd

from .config import TARGET_COLUMN


def split_features_target(
    df: pd.DataFrame, target: str = TARGET_COLUMN
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned dataframe into feature matrix ``X`` and target series ``y``.

    TODO: Drop dataset-specific identifier or leakage columns before splitting.
    """
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' was not found in the dataframe.")
    return df.drop(columns=[target]), df[target]
