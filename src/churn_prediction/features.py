"""Leakage-safe feature splitting and preprocessing for the churn dataset."""

from collections.abc import Iterable, Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    ID_COLUMN,
    RANDOM_STATE,
    TARGET_COLUMN,
    TARGET_NEGATIVE_LABEL,
    TARGET_POSITIVE_LABEL,
    TEST_SIZE,
)

NUMERIC_FEATURES = ("tenure", "MonthlyCharges", "TotalCharges")
CATEGORICAL_FEATURES = (
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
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
)
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_MAPPING = {
    TARGET_NEGATIVE_LABEL: 0,
    TARGET_POSITIVE_LABEL: 1,
}


def split_features_target(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
    drop_columns: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned dataframe into feature matrix ``X`` and target series ``y``.

    The target and ``customerID`` are always excluded from ``X``. ``customerID``
    is a unique identifier with no predictive meaning and keeping it would risk
    adding noise or leaking customer identity into the model.

    Args:
        df: Cleaned customer-level dataframe.
        target: Name of the binary churn target column.
        drop_columns: Optional additional columns to exclude from ``X``.

    Returns:
        A tuple ``(X, y)`` where ``X`` contains model input columns only and
        ``y`` is a copy of the target series with labels still in their original
        ``Yes``/``No`` form.

    Raises:
        KeyError: If ``target`` is not present in ``df``.
    """
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' was not found in the dataframe.")

    excluded = {target, ID_COLUMN}
    if drop_columns is not None:
        excluded.update(drop_columns)
    columns_to_drop = [column for column in df.columns if column in excluded]

    features = df.drop(columns=columns_to_drop).copy()
    target_series = df[target].copy()
    return features, target_series


def encode_target(y: pd.Series) -> pd.Series:
    """Encode churn labels as ``No -> 0`` and ``Yes -> 1``.

    Args:
        y: Series containing only ``No``/``Yes`` churn labels.

    Returns:
        An integer series (``int8``) with the same index and name as ``y``.

    Raises:
        ValueError: If labels are missing or contain values other than
            ``TARGET_NEGATIVE_LABEL`` and ``TARGET_POSITIVE_LABEL``.
    """
    if not isinstance(y, pd.Series):
        y = pd.Series(y, name=TARGET_COLUMN)

    encoded = y.map(TARGET_MAPPING)
    missing_count = int(y.isna().sum())
    invalid_values = sorted({str(value) for value in y.loc[encoded.isna() & y.notna()].unique()})
    if missing_count or invalid_values:
        details = []
        if missing_count:
            details.append(f"{missing_count} missing labels")
        if invalid_values:
            details.append(f"unexpected labels {invalid_values}")
        raise ValueError(
            f"Invalid {y.name or 'target'} labels ({', '.join(details)}); "
            f"expected {TARGET_NEGATIVE_LABEL!r} or {TARGET_POSITIVE_LABEL!r}."
        )

    return encoded.astype("int8").rename(y.name)


def split_train_test(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int | None = RANDOM_STATE,
    stratify: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a reproducible, stratified train/test split.

    The split happens before any imputation, encoding, or scaling, so the test
    set remains untouched during preprocessing. Target labels are encoded to
    ``0``/``1`` after the feature/target split.

    Args:
        df: Cleaned customer-level dataframe.
        target: Name of the binary churn target column.
        test_size: Fraction or absolute number of rows assigned to the test set.
        random_state: Seed controlling the split.
        stratify: Keep the churn class proportions in both partitions when
            ``True`` (the default).

    Returns:
        ``(X_train, X_test, y_train, y_test)`` with ``X`` dataframes containing
        model features only and ``y`` series encoded as integers.
    """
    features, target_series = split_features_target(df, target=target)
    encoded_target = encode_target(target_series)
    train_features, test_features, train_target, test_target = train_test_split(
        features,
        encoded_target,
        test_size=test_size,
        random_state=random_state,
        stratify=encoded_target if stratify else None,
    )
    return train_features, test_features, train_target, test_target


def build_numeric_preprocessor() -> Pipeline:
    """Return the median-imputation and standard-scaling numeric pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def build_categorical_preprocessor() -> Pipeline:
    """Return the most-frequent-imputation and one-hot-encoding pipeline.

    ``handle_unknown="ignore"`` encodes categories unseen during fitting as
    all-zero indicator columns instead of failing at inference time.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )


def build_preprocessor(
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Build the unfitted numeric and categorical preprocessing transformer.

    Fit this transformer on ``X_train`` only and call ``transform`` on
    ``X_test`` (or on inference data). Fitting on the full dataset before
    splitting would leak test statistics into imputer and scaler parameters.

    Args:
        numeric_features: Columns imputed with the training median and scaled.
        categorical_features: Columns imputed with the training mode and
            one-hot encoded.

    Returns:
        An unfitted ``ColumnTransformer`` with ``num`` and ``cat`` branches.

    Raises:
        ValueError: If no features are supplied or a column appears in both
            feature lists.
    """
    numeric_list = list(numeric_features)
    categorical_list = list(categorical_features)
    if not numeric_list and not categorical_list:
        raise ValueError("At least one numeric or categorical feature is required.")

    overlap = sorted(set(numeric_list) & set(categorical_list))
    if overlap:
        raise ValueError(f"Features cannot be both numeric and categorical: {overlap}")

    transformers = []
    if numeric_list:
        transformers.append(("num", build_numeric_preprocessor(), numeric_list))
    if categorical_list:
        transformers.append(("cat", build_categorical_preprocessor(), categorical_list))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_model_pipeline(
    estimator: object,
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> Pipeline:
    """Combine preprocessing and an estimator in one leak-free pipeline.

    Fitting the returned pipeline on ``X_train`` fits every imputer, encoder,
    and scaler on that training fold only. This also keeps preprocessing inside
    cross-validation folds.
    """
    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    numeric_features=numeric_features,
                    categorical_features=categorical_features,
                ),
            ),
            ("model", estimator),
        ]
    )
