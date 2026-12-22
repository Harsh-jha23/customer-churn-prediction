"""Fast unit tests for storage helpers, configuration, and PostgreSQL DDL."""

from __future__ import annotations

import uuid

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from churn_prediction.config import DATABASE_URL_ENV_VAR, DEFAULT_DATABASE_URL
from churn_prediction.storage import (
    HISTORY_COLUMNS,
    Base,
    PredictionStore,
    PredictionStoreError,
    add_risk_columns,
    build_history_records,
    classify_risk,
    create_database_engine,
    resolve_database_url,
)
from tests.helpers import make_customer_frame

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.0, "Low"),
        (0.2499, "Low"),
        (0.25, "Moderate"),
        (0.4999, "Moderate"),
        (0.50, "High"),
        (0.7499, "High"),
        (0.75, "Critical"),
        (1.0, "Critical"),
        (np.float32(0.6), "High"),
    ],
)
def test_classify_risk_boundaries(probability: float, expected: str) -> None:
    assert classify_risk(probability) == expected


@pytest.mark.parametrize("probability", ["0.5", True, None])
def test_classify_risk_rejects_non_numeric_values(probability: object) -> None:
    with pytest.raises(TypeError, match="numeric"):
        classify_risk(probability)


@pytest.mark.parametrize("probability", [-0.01, 1.01, float("nan"), float("inf")])
def test_classify_risk_rejects_out_of_range_values(probability: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        classify_risk(probability)


def test_add_risk_columns_returns_copy_with_risk_band() -> None:
    predictions = pd.DataFrame(
        {
            "churn_probability": [0.12, 0.62, 0.91],
            "churn_label": ["No", "Yes", "Yes"],
        }
    )

    result = add_risk_columns(predictions)

    assert result["risk_category"].tolist() == ["Low", "High", "Critical"]
    assert result["churn_label"].tolist() == ["No", "Yes", "Yes"]
    assert "risk_category" not in predictions.columns


@pytest.mark.parametrize(
    ("frame", "error", "match"),
    [
        ([], TypeError, "DataFrame"),
        (pd.DataFrame({"churn_label": ["No"]}), ValueError, "churn_probability"),
        (pd.DataFrame({"churn_probability": ["bad"]}), ValueError, "non-numeric"),
    ],
)
def test_add_risk_columns_validates_input(
    frame: object, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        add_risk_columns(frame)


def test_build_history_records_normalizes_timestamp_and_details() -> None:
    predictions = pd.DataFrame(
        {
            "customerID": ["A-001", None],
            "churn_probability": [0.08, 0.88],
            "churn_label": ["No", "Yes"],
        }
    )
    details = pd.DataFrame(
        {
            "Contract": ["One year", "Month-to-month"],
            "tenure": [12, 1],
            "MonthlyCharges": [70.5, 95.0],
            "TotalCharges": [845.0, 95.0],
        }
    )
    request_id = uuid.uuid4()

    records = build_history_records(
        predictions,
        source="  Batch upload  ",
        customer_details=details,
        decision_threshold=0.5,
        request_id=request_id,
        timestamp="2026-01-02T03:04:05Z",
    )

    assert list(records.columns) == list(HISTORY_COLUMNS)
    assert records["request_id"].tolist() == [str(request_id)] * 2
    assert records["customerID"].tolist() == ["A-001", "row-2"]
    assert records["source"].tolist() == ["Batch upload"] * 2
    assert records["risk_category"].tolist() == ["Low", "Critical"]
    assert records["churn_prediction"].tolist() == [False, True]
    assert records["contract"].tolist() == ["One year", "Month-to-month"]
    assert records["timestamp"].iloc[0] == pd.Timestamp("2026-01-02T03:04:05Z")


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"source": " "}, ValueError, "source"),
        ({"source": "Test", "decision_threshold": 1.0}, ValueError, "decision_threshold"),
        ({"source": "Test", "decision_threshold": True}, TypeError, "decision_threshold"),
        ({"source": "Test", "request_id": "not-a-uuid"}, ValueError, "request_id"),
    ],
)
def test_build_history_records_validates_arguments(
    kwargs: dict[str, object], error: type[Exception], match: str
) -> None:
    predictions = pd.DataFrame({"churn_probability": [0.5], "churn_label": ["Yes"]})
    with pytest.raises(error, match=match):
        build_history_records(predictions, **kwargs)


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        (
            "postgres://user:secret@db.example:5432/churn",
            "postgresql+psycopg://user:secret@db.example:5432/churn",
        ),
        (
            "postgresql://user:secret@localhost/churn",
            "postgresql+psycopg://user:secret@localhost/churn",
        ),
        (
            "postgresql+psycopg://user:secret@localhost/churn",
            "postgresql+psycopg://user:secret@localhost/churn",
        ),
        ("sqlite:///./test.db", "sqlite:///./test.db"),
    ],
)
def test_resolve_database_url_normalizes_supported_urls(raw_url: str, expected: str) -> None:
    assert resolve_database_url(raw_url) == expected


def test_resolve_database_url_reads_environment_and_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DATABASE_URL_ENV_VAR, "postgres://env-user:pw@db:5432/app")
    assert resolve_database_url() == "postgresql+psycopg://env-user:pw@db:5432/app"

    monkeypatch.delenv(DATABASE_URL_ENV_VAR)
    assert resolve_database_url() == DEFAULT_DATABASE_URL


@pytest.mark.parametrize(
    "value",
    ["", "   ", "mysql://user:pass@localhost/db", "not a url", "oracle://user:pw@db/app"],
)
def test_resolve_database_url_rejects_invalid_values(value: str) -> None:
    with pytest.raises(ValueError, match="DATABASE_URL"):
        resolve_database_url(value)


def test_create_database_engine_configures_supported_backends() -> None:
    postgres_engine = create_database_engine(
        "postgresql+psycopg://user:secret@localhost:5432/churn"
    )
    sqlite_engine = create_database_engine("sqlite:///./test.db")
    try:
        assert postgres_engine.dialect.name == "postgresql"
        assert postgres_engine.dialect.driver == "psycopg"
        assert sqlite_engine.dialect.name == "sqlite"
        assert sqlite_engine.pool._pre_ping is True
    finally:
        postgres_engine.dispose()
        sqlite_engine.dispose()


def test_prediction_store_display_url_masks_password_and_backend(
    sqlite_store: PredictionStore,
) -> None:
    assert sqlite_store.backend == "sqlite"
    assert sqlite_store.ping() is True
    assert sqlite_store.display_url.startswith("sqlite:///")

    engine = create_database_engine("postgresql+psycopg://user:supersecret@db:5432/churn")
    try:
        store = PredictionStore(engine=engine, create_tables=False)
        assert store.backend == "postgresql"
        assert "supersecret" not in store.display_url
        assert "user" in store.display_url
    finally:
        engine.dispose()


def test_postgresql_schema_ddl_uses_native_types_and_cascade() -> None:
    ddl = "\n".join(
        str(CreateTable(table).compile(dialect=postgresql.dialect()))
        for table in Base.metadata.sorted_tables
    )

    assert set(Base.metadata.tables) == {"prediction_requests", "prediction_history"}
    assert "request_id UUID NOT NULL" in ddl
    assert "TIMESTAMP WITH TIME ZONE" in ddl
    assert "request_payload JSONB" in ddl
    assert "customer_features JSONB NOT NULL" in ddl
    assert "id BIGSERIAL NOT NULL" in ddl
    assert (
        "FOREIGN KEY(request_id) REFERENCES prediction_requests (request_id) ON DELETE CASCADE"
        in ddl
    )


def test_sqlite_store_round_trip_uses_json_columns(sqlite_store: PredictionStore) -> None:
    customers = make_customer_frame(n_rows=2)
    predictions = pd.DataFrame(
        {
            "customerID": customers["customerID"],
            "churn_probability": [0.1, 0.8],
            "churn_label": ["No", "Yes"],
        }
    )
    saved = sqlite_store.save_predictions(
        predictions,
        source="pytest",
        customer_details=customers,
        mode="batch",
        endpoint="unit-test",
        model_name="unit-model",
        request_payload=[{"batch": True}],
        timestamp="2026-01-02T03:04:05Z",
    )

    history = sqlite_store.load_history()
    requests = sqlite_store.load_requests()

    assert saved.request_id == requests["request_id"].iloc[0]
    assert history["customerID"].tolist() == customers["customerID"].tolist()
    assert history["risk_category"].tolist() == ["Low", "Critical"]
    assert requests["request_payload"].iloc[0] == [{"batch": True}]
    assert sqlite_store.clear_history() == 2
    assert sqlite_store.load_history().empty
    assert sqlite_store.load_requests().empty


def test_initialization_failure_wraps_database_error(tmp_path) -> None:
    missing_parent = tmp_path / "missing" / "history.db"
    with pytest.raises(PredictionStoreError, match="prediction database"):
        PredictionStore(f"sqlite:///{missing_parent.as_posix()}")
