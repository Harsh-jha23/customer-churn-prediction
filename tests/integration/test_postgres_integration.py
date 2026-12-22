"""Optional live PostgreSQL integration tests for prediction persistence."""

from __future__ import annotations

import os
import uuid

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, inspect, select
from sqlalchemy.orm import Session

from churn_prediction.api import create_app
from churn_prediction.storage import (
    PredictionHistory,
    PredictionOutcome,
    PredictionRequest,
    PredictionStore,
    classify_risk,
)
from tests.helpers import make_customer_frame, make_customer_payload

POSTGRES_URL = os.environ.get("CHURN_TEST_POSTGRES_URL")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.postgres,
    pytest.mark.skipif(
        not POSTGRES_URL,
        reason="Set CHURN_TEST_POSTGRES_URL to a dedicated PostgreSQL database to run tests.",
    ),
]


def test_postgres_prepare_and_store_round_trip() -> None:
    customers = make_customer_frame(n_rows=2)
    predictions = pd.DataFrame(
        {
            "customerID": customers["customerID"],
            "churn_probability": [0.08, 0.88],
            "churn_label": ["No", "Yes"],
        }
    )
    request_id = uuid.uuid4()
    store = PredictionStore(POSTGRES_URL)
    try:
        assert store.ping() is True
        assert store.backend == "postgresql"
        store.clear_history()
        inspector = inspect(store.engine)
        assert {
            "prediction_requests",
            "prediction_history",
            "prediction_outcomes",
        } <= set(inspector.get_table_names())

        saved = store.save_predictions(
            predictions,
            source="Batch upload",
            customer_details=customers,
            mode="batch",
            endpoint="/predict/batch",
            model_name="models/churn_model.joblib",
            request_payload={"batch": True},
            request_id=request_id,
            timestamp="2026-01-02T03:04:05Z",
        )

        assert saved.request_id == str(request_id)
        history = store.load_history()
        requests = store.load_requests()
        assert len(history) == 2
        assert history["request_id"].tolist() == [str(request_id)] * 2
        assert history["risk_category"].tolist() == ["Low", "Critical"]
        assert history["timestamp"].iloc[0] == pd.Timestamp("2026-01-02T03:04:05Z")
        assert requests["request_payload"].iloc[0] == {"batch": True}
        assert requests["record_count"].iloc[0] == 2

        with Session(store.engine) as session:
            row = session.scalars(
                select(PredictionHistory).where(PredictionHistory.request_id == request_id)
            ).first()
            assert row is not None
            assert row.customer_features["customerID"] == customers["customerID"].iloc[0]
            assert row.customer_features["Contract"] == customers["Contract"].iloc[0]
            assert isinstance(row.customer_features["tenure"], int)
            session.execute(
                delete(PredictionRequest).where(PredictionRequest.request_id == request_id)
            )
            session.commit()
            remaining = session.scalars(
                select(PredictionHistory).where(PredictionHistory.request_id == request_id)
            ).all()
            assert remaining == []
    finally:
        try:
            store.clear_history()
        finally:
            store.close()


def test_postgres_outcomes_recent_features_and_cascade_round_trip() -> None:
    customers = make_customer_frame(n_rows=2)
    predictions = pd.DataFrame(
        {
            "customerID": customers["customerID"],
            "churn_probability": [0.2, 0.85],
            "churn_label": ["No", "Yes"],
        }
    )
    request_id = uuid.uuid4()
    store = PredictionStore(POSTGRES_URL)
    try:
        store.clear_history()
        saved = store.save_predictions(
            predictions,
            source="pytest",
            customer_details=customers,
            mode="batch",
            endpoint="/predict/batch",
            model_name="models/churn_model.joblib",
            request_id=request_id,
            timestamp="2026-02-01T00:00:00Z",
        )
        first_id = customers["customerID"].iloc[0]
        second_id = customers["customerID"].iloc[1]
        recorded = store.record_outcomes(
            [
                {
                    "customerID": first_id,
                    "actual_churn": True,
                    "request_id": saved.request_id,
                    "observed_at": "2026-02-03T00:00:00Z",
                },
                {
                    "customerID": second_id,
                    "actual_churn": False,
                    "observed_at": "2026-02-04T00:00:00Z",
                },
            ]
        )
        assert recorded["customerID"].tolist() == [first_id, second_id]
        assert recorded["actual_churn"].tolist() == [True, False]
        assert recorded["model_name"].tolist() == ["models/churn_model.joblib"] * 2
        assert recorded["request_id"].tolist() == [saved.request_id] * 2

        updated = store.record_outcomes(
            [
                {
                    "customerID": first_id,
                    "actual_churn": False,
                    "request_id": saved.request_id,
                    "observed_at": "2026-02-05T00:00:00Z",
                }
            ]
        )
        assert len(updated) == 1
        outcomes = store.load_outcomes()
        assert len(outcomes) == 2
        assert bool(outcomes.set_index("customerID").loc[first_id, "actual_churn"]) is False
        recent = store.load_recent_features(limit=10)
        assert len(recent) == 2
        assert "tenure" in recent.columns
        assert recent["tenure"].tolist() == customers["tenure"].tolist()

        with Session(store.engine) as session:
            stored_outcomes = session.scalars(select(PredictionOutcome)).all()
            assert len(stored_outcomes) == 2
            assert stored_outcomes[0].request_id == request_id
            session.execute(
                delete(PredictionRequest).where(PredictionRequest.request_id == request_id)
            )
            session.commit()
            assert session.scalars(select(PredictionOutcome)).all() == []
            assert session.scalars(select(PredictionHistory)).all() == []
    finally:
        try:
            store.clear_history()
        finally:
            store.close()


def test_postgres_api_scoring_persists_requests_and_history(
    fitted_model_path,
) -> None:
    store = PredictionStore(POSTGRES_URL)
    store.clear_history()
    payload = make_customer_payload(customerID="PG-001")
    batch = [
        make_customer_payload(customerID="PG-002", tenure=5),
        make_customer_payload(customerID="PG-003", tenure=36, Contract="Two year"),
    ]
    try:
        app = create_app(model_path=fitted_model_path, prediction_store=store)
        with TestClient(app, raise_server_exceptions=False) as client:
            health = client.get("/health")
            single = client.post("/predict", json=payload)
            batch_response = client.post("/predict/batch", json={"customers": batch})
            outcome_response = client.post(
                "/monitoring/outcomes",
                json={"outcomes": [{"customerID": "PG-001", "actual_churn": True}]},
            )
            monitoring_summary = client.get("/monitoring/summary")

        assert health.status_code == 200
        assert single.status_code == 200
        assert batch_response.status_code == 200
        assert outcome_response.status_code == 201
        assert outcome_response.json() == {"recorded": 1}
        assert monitoring_summary.status_code == 200
        performance = monitoring_summary.json()["model_performance"]
        assert performance["status"] == "ok"
        assert performance["labeled_count"] == 1
        assert performance["actual_positive_rate"] == 1.0
        assert len(store.load_outcomes()) == 1

        history = store.load_history()
        requests = store.load_requests()

        assert len(history) == 3
        assert history["customerID"].tolist() == ["PG-001", "PG-002", "PG-003"]
        assert history["source"].tolist() == ["API", "API", "API"]
        assert history["request_id"].nunique() == 2
        expected = [
            single.json()["churn_probability"],
            *[item["churn_probability"] for item in batch_response.json()["predictions"]],
        ]
        assert history["churn_probability"].tolist() == pytest.approx(expected)
        assert history["risk_category"].tolist() == [classify_risk(value) for value in expected]
        assert requests["endpoint"].tolist() == ["/predict", "/predict/batch"]
        assert requests["mode"].tolist() == ["single", "batch"]
        assert requests["record_count"].tolist() == [1, 2]
        assert requests["model_name"].tolist() == [str(fitted_model_path)] * 2
    finally:
        try:
            store.clear_history()
        finally:
            store.close()
