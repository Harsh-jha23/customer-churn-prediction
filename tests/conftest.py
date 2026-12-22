"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import joblib
import pytest
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from churn_prediction.features import build_model_pipeline
from churn_prediction.storage import PredictionStore
from tests.helpers import make_customer_frame


@pytest.fixture(scope="session")
def fitted_pipeline():
    """Return a fast fitted preprocessing + classifier pipeline."""
    frame = make_customer_frame(n_rows=120, include_target=True)
    features = frame.drop(columns=["customerID", "Churn"])
    target = frame["Churn"].map({"No": 0, "Yes": 1})
    pipeline = build_model_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    )
    pipeline.fit(features, target)
    return pipeline


@pytest.fixture(scope="session")
def fitted_model_path(tmp_path_factory, fitted_pipeline) -> Path:
    """Serialize the fitted test pipeline to a temporary joblib artifact."""
    path = tmp_path_factory.mktemp("model") / "churn_model.joblib"
    joblib.dump(fitted_pipeline, path)
    return path


@pytest.fixture
def reference_profile() -> dict[str, object]:
    """Return a baseline drift profile built from synthetic reference customers."""
    from churn_prediction.monitoring import build_reference_profile

    return build_reference_profile(make_customer_frame(n_rows=120))


@pytest.fixture
def sqlite_store(tmp_path) -> Iterator[PredictionStore]:
    """Yield an isolated SQLite-backed prediction store for tests."""
    store = PredictionStore(f"sqlite:///{(tmp_path / 'predictions.db').as_posix()}")
    try:
        yield store
    finally:
        store.close()
