"""Fast unit tests for storage helpers, configuration, and PostgreSQL DDL."""

from __future__ import annotations

import uuid

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.schema import CreateTable

from churn_prediction.config import DATABASE_URL_ENV_VAR, DEFAULT_DATABASE_URL
from churn_prediction.features import FEATURE_COLUMNS
from churn_prediction.storage import (
    HISTORY_COLUMNS,
    OUTCOME_COLUMNS,
    Base,
    OutcomeLookupError,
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
        assert postgres_engine.pool.size() == 5
        assert postgres_engine.pool._max_overflow == 10
        assert postgres_engine.pool._recycle == 1800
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

    assert set(Base.metadata.tables) == {
        "prediction_requests",
        "prediction_history",
        "prediction_outcomes",
    }
    assert "request_id UUID NOT NULL" in ddl
    assert "TIMESTAMP WITH TIME ZONE" in ddl
    assert "request_payload JSONB" in ddl
    assert "customer_features JSONB NOT NULL" in ddl
    assert "actual_churn BOOLEAN NOT NULL" in ddl
    assert "id BIGSERIAL NOT NULL" in ddl
    assert (
        "FOREIGN KEY(request_id) REFERENCES prediction_requests (request_id) ON DELETE CASCADE"
        in ddl
    )
    assert "FOREIGN KEY(history_id) REFERENCES prediction_history (id) ON DELETE CASCADE" in ddl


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


def _save_outcome_test_predictions(store: PredictionStore) -> dict[str, object]:
    customers = make_customer_frame(n_rows=3)
    first_predictions = pd.DataFrame(
        {
            "customerID": customers["customerID"],
            "churn_probability": [0.1, 0.6, 0.9],
            "churn_label": ["No", "Yes", "Yes"],
        }
    )
    second_predictions = first_predictions.copy()
    second_predictions["churn_probability"] = [0.2, 0.7, 0.8]
    first = store.save_predictions(
        first_predictions,
        source="pytest",
        customer_details=customers,
        mode="batch",
        endpoint="/predict/batch",
        model_name="model-first",
        request_id="11111111-1111-4111-8111-111111111111",
        timestamp="2026-01-01T00:00:00Z",
    )
    second = store.save_predictions(
        second_predictions,
        source="pytest",
        customer_details=customers,
        mode="batch",
        endpoint="/predict/batch",
        model_name="model-second",
        timestamp="2026-01-02T00:00:00Z",
    )
    return {"customers": customers, "first": first, "second": second}


def test_record_outcomes_matches_latest_or_requested_prediction_and_upserts(
    sqlite_store: PredictionStore,
) -> None:
    context = _save_outcome_test_predictions(sqlite_store)
    customers = context["customers"]
    first = context["first"]
    second = context["second"]

    recorded = sqlite_store.record_outcomes(
        [
            {
                "customerID": customers["customerID"].iloc[0],
                "actual_churn": True,
                "observed_at": "2026-01-05T00:00:00Z",
            },
            {
                "customerID": customers["customerID"].iloc[1],
                "actual_churn": False,
                "request_id": first.request_id,
                "observed_at": "2026-01-06T00:00:00Z",
            },
        ]
    )

    assert list(recorded.columns) == list(OUTCOME_COLUMNS)
    assert len(recorded) == 2
    by_customer = recorded.set_index("customerID")
    latest_customer = customers["customerID"].iloc[0]
    explicit_customer = customers["customerID"].iloc[1]
    assert by_customer.loc[latest_customer, "request_id"] == second.request_id
    assert by_customer.loc[latest_customer, "model_name"] == "model-second"
    assert by_customer.loc[latest_customer, "predicted_probability"] == pytest.approx(0.2)
    assert bool(by_customer.loc[latest_customer, "predicted_churn"]) is False
    assert bool(by_customer.loc[latest_customer, "actual_churn"]) is True
    assert by_customer.loc[latest_customer, "decision_threshold"] == pytest.approx(0.5)
    assert by_customer.loc[explicit_customer, "request_id"] == first.request_id
    assert by_customer.loc[explicit_customer, "model_name"] == "model-first"
    assert by_customer.loc[explicit_customer, "predicted_probability"] == pytest.approx(0.6)
    assert bool(by_customer.loc[explicit_customer, "predicted_churn"]) is True
    assert bool(by_customer.loc[explicit_customer, "actual_churn"]) is False
    assert by_customer.loc[latest_customer, "predicted_at"] == pd.Timestamp("2026-01-02T00:00:00Z")
    assert by_customer.loc[latest_customer, "observed_at"] == pd.Timestamp("2026-01-05T00:00:00Z")

    updated = sqlite_store.record_outcomes(
        [
            {
                "customerID": latest_customer,
                "actual_churn": False,
                "observed_at": "2026-01-07T00:00:00Z",
            }
        ]
    )
    assert len(updated) == 1
    assert updated["actual_churn"].tolist() == [False]
    assert updated["observed_at"].iloc[0] == pd.Timestamp("2026-01-07T00:00:00Z")

    outcomes = sqlite_store.load_outcomes()
    assert list(outcomes.columns) == list(OUTCOME_COLUMNS)
    assert len(outcomes) == 2
    assert outcomes["customerID"].tolist() == [explicit_customer, latest_customer]
    assert outcomes["actual_churn"].tolist() == [False, False]
    assert outcomes["observed_at"].tolist() == [
        pd.Timestamp("2026-01-06T00:00:00Z"),
        pd.Timestamp("2026-01-07T00:00:00Z"),
    ]


def test_record_outcomes_rejects_duplicate_entries_and_target_collisions(
    sqlite_store: PredictionStore,
) -> None:
    context = _save_outcome_test_predictions(sqlite_store)
    customer_id = str(context["customers"]["customerID"].iloc[0])
    first = context["first"]
    second = context["second"]
    duplicate_batches = [
        [
            {"customerID": customer_id, "actual_churn": True},
            {"customerID": customer_id, "actual_churn": False},
        ],
        [
            {
                "customerID": customer_id,
                "actual_churn": True,
                "request_id": first.request_id,
            },
            {
                "customerID": customer_id,
                "actual_churn": False,
                "request_id": first.request_id,
            },
        ],
        [
            {
                "customerID": customer_id,
                "actual_churn": True,
                "request_id": second.request_id,
            },
            {"customerID": customer_id, "actual_churn": False},
        ],
    ]

    for outcomes in duplicate_batches:
        with pytest.raises(ValueError, match="Duplicate outcome"):
            sqlite_store.record_outcomes(outcomes)

    assert sqlite_store.load_outcomes().empty


def test_load_recent_features_returns_feature_frame_ordered_by_recency(
    sqlite_store: PredictionStore,
) -> None:
    _save_outcome_test_predictions(sqlite_store)

    recent = sqlite_store.load_recent_features(limit=2)
    all_rows = sqlite_store.load_recent_features(limit=10)

    assert list(recent.columns) == list(FEATURE_COLUMNS)
    assert len(recent) == 2
    assert len(all_rows) == 6
    assert set(all_rows["tenure"].tolist()) == {6, 7, 8}
    assert set(all_rows["Contract"].tolist()) == {
        "Month-to-month",
        "One year",
        "Two year",
    }


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "10"])
def test_load_recent_features_rejects_invalid_limit(
    sqlite_store: PredictionStore, limit: object
) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        sqlite_store.load_recent_features(limit=limit)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("outcomes", "error", "match"),
    [
        ([], ValueError, "at least one"),
        ("not-a-list", TypeError, "sequence"),
        (["not-a-mapping"], TypeError, "mapping"),
        (
            [{"customerID": "A-001", "actual_churn": True, "extra": 1}],
            ValueError,
            "unexpected fields",
        ),
        ([{"customerID": "   ", "actual_churn": True}], ValueError, "customerID"),
        ([{"customerID": "A-001", "actual_churn": "yes"}], TypeError, "boolean"),
        ([{"customerID": "A-001", "actual_churn": 1}], TypeError, "boolean"),
        (
            [{"customerID": "A-001", "actual_churn": True, "request_id": "not-a-uuid"}],
            ValueError,
            "request_id",
        ),
        (
            [{"customerID": "A-001", "actual_churn": True, "observed_at": "not-a-date"}],
            ValueError,
            "timestamp",
        ),
    ],
)
def test_record_outcomes_validates_payloads(
    sqlite_store: PredictionStore,
    outcomes: object,
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        sqlite_store.record_outcomes(outcomes)  # type: ignore[arg-type]
    assert sqlite_store.load_outcomes().empty


def test_record_outcomes_rejects_unmatched_customers_and_request_ids(
    sqlite_store: PredictionStore,
) -> None:
    context = _save_outcome_test_predictions(sqlite_store)
    customer_id = context["customers"]["customerID"].iloc[0]

    with pytest.raises(OutcomeLookupError, match="No stored prediction"):
        sqlite_store.record_outcomes([{"customerID": "UNKNOWN", "actual_churn": True}])
    with pytest.raises(OutcomeLookupError, match="request"):
        sqlite_store.record_outcomes(
            [
                {
                    "customerID": customer_id,
                    "actual_churn": True,
                    "request_id": str(uuid.uuid4()),
                }
            ]
        )
    assert sqlite_store.load_outcomes().empty


def test_clear_history_removes_outcomes_and_empty_loads_are_typed(
    sqlite_store: PredictionStore,
) -> None:
    context = _save_outcome_test_predictions(sqlite_store)
    customer_id = context["customers"]["customerID"].iloc[0]
    sqlite_store.record_outcomes([{"customerID": customer_id, "actual_churn": True}])

    assert len(sqlite_store.load_outcomes()) == 1
    deleted = sqlite_store.clear_history()

    assert deleted == 6
    assert sqlite_store.load_history().empty
    assert sqlite_store.load_requests().empty
    outcomes = sqlite_store.load_outcomes()
    assert outcomes.empty
    assert list(outcomes.columns) == list(OUTCOME_COLUMNS)
    recent = sqlite_store.load_recent_features(limit=5)
    assert recent.empty
    assert list(recent.columns) == list(FEATURE_COLUMNS)


def test_outcome_repository_wraps_database_errors(
    sqlite_store: PredictionStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(*args: object, **kwargs: object):
        raise SQLAlchemyError("boom")

    monkeypatch.setattr("churn_prediction.storage.Session", explode)
    with pytest.raises(PredictionStoreError, match="record prediction outcomes"):
        sqlite_store.record_outcomes([{"customerID": "A-001", "actual_churn": True}])
    with pytest.raises(PredictionStoreError, match="load prediction outcomes"):
        sqlite_store.load_outcomes()
    with pytest.raises(PredictionStoreError, match="load recent customer features"):
        sqlite_store.load_recent_features(limit=5)
