"""Loading, validation, and typing for the IBM Telco Customer Churn dataset."""

from pathlib import Path

import pandas as pd

from .config import (
    ID_COLUMN,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TARGET_NEGATIVE_LABEL,
    TARGET_POSITIVE_LABEL,
)

EXPECTED_COLUMNS = (
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
)
TARGET_LABELS = (TARGET_NEGATIVE_LABEL, TARGET_POSITIVE_LABEL)


def load_raw_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw IBM Telco Customer Churn CSV with pandas.

    Args:
        path: Optional path to the CSV file. Defaults to
            ``data/raw/Telco-Customer-Churn.csv`` in the project root.

    Returns:
        The raw DataFrame as parsed by ``pandas.read_csv``.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
    """
    data_path = Path(path) if path is not None else RAW_DATA_PATH
    if not data_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {data_path}. "
            "Download the IBM Telco Customer Churn CSV into data/raw/ or pass an explicit path."
        )
    return pd.read_csv(data_path)


def validate_telco_churn(df: pd.DataFrame) -> None:
    """Validate the raw IBM Telco Customer Churn schema and key data rules.

    Checks required columns, non-empty data, non-null cells, non-blank and unique
    customer IDs, and binary ``Churn`` labels (``Yes``/``No``).

    Raises:
        ValueError: If any validation rule fails.
    """
    if df.empty:
        raise ValueError("Dataset is empty.")

    missing_columns = [column for column in EXPECTED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    missing_cells = df[list(EXPECTED_COLUMNS)].isna().sum()
    missing_cells = missing_cells[missing_cells > 0]
    if not missing_cells.empty:
        details = ", ".join(f"{column}={int(count)}" for column, count in missing_cells.items())
        raise ValueError(f"Dataset contains missing values: {details}")

    customer_ids = df[ID_COLUMN].astype("string").str.strip()
    blank_ids = customer_ids == ""
    if blank_ids.any():
        raise ValueError(f"Dataset contains {int(blank_ids.sum())} blank customerID values.")

    duplicate_ids = customer_ids.duplicated()
    if duplicate_ids.any():
        examples = customer_ids[duplicate_ids].head(5).tolist()
        raise ValueError(
            f"Duplicate {ID_COLUMN} values found ({int(duplicate_ids.sum())}), "
            f"for example: {examples}"
        )

    observed_labels = set(df[TARGET_COLUMN].astype("string").str.strip().unique())
    unexpected_labels = sorted(observed_labels - set(TARGET_LABELS))
    if unexpected_labels:
        raise ValueError(
            f"Unexpected {TARGET_COLUMN} labels {unexpected_labels}; "
            f"expected {list(TARGET_LABELS)}."
        )


def clean_telco_churn(df: pd.DataFrame) -> pd.DataFrame:
    """Return a typed copy of the churn data without changing the raw file.

    The only raw type correction currently required is ``TotalCharges``: it is
    read as text because 11 customers with ``tenure == 0`` have a single-space
    value. This function validates the frame, converts ``TotalCharges`` to
    ``float64``, and maps those zero-tenure blanks to ``0.0``.

    Args:
        df: Raw DataFrame returned by :func:`load_raw_data`.

    Returns:
        A copy of ``df`` with ``TotalCharges`` as ``float64``.

    Raises:
        ValueError: If schema validation fails, a ``TotalCharges`` value cannot
            be parsed, or a blank occurs for a customer with non-zero tenure.
    """
    validate_telco_churn(df)
    cleaned = df.copy()

    raw_text = cleaned["TotalCharges"].astype("string").str.strip()
    blank_mask = raw_text.isna() | (raw_text.fillna("") == "")
    parsed = pd.to_numeric(raw_text, errors="coerce")

    invalid_mask = parsed.isna() & ~blank_mask
    if invalid_mask.any():
        examples = cleaned.loc[invalid_mask, ID_COLUMN].head(5).tolist()
        raise ValueError(
            f"Non-numeric TotalCharges values found for {int(invalid_mask.sum())} rows, "
            f"for example: {examples}"
        )

    blank_nonzero = blank_mask & cleaned["tenure"].ne(0)
    if blank_nonzero.any():
        examples = cleaned.loc[blank_nonzero, ID_COLUMN].head(5).tolist()
        raise ValueError(
            "Blank TotalCharges found for customers with non-zero tenure, "
            f"for example: {examples}"
        )

    cleaned["TotalCharges"] = parsed.fillna(0.0).astype(float)
    return cleaned
