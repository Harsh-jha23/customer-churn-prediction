"""Data loading and validation helpers."""

from pathlib import Path

import pandas as pd

from .config import RAW_DATA_DIR


def load_raw_data(path: Path | None = None) -> pd.DataFrame:
    """Load the raw churn dataset from ``path`` or the default raw data directory.

    TODO:
    - Set the actual raw file name/path once the dataset is added.
    - Validate required columns and target values.
    - Confirm the target encoding and handle duplicates and missing values.
    """
    data_path = path or RAW_DATA_DIR / "churn.csv"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {data_path}. "
            "Place the dataset in data/raw/ or pass an explicit path."
        )
    return pd.read_csv(data_path)
