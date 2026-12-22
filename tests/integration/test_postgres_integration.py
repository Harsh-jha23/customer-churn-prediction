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
        assert {"prediction_requests", "prediction_history"} <= set(inspector.get_table_names())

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

        assert health.status_code == 200
        assert single.status_code == 200
        assert batch_response.status_code == 200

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
