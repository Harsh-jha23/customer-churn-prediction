"""Pytest integration tests for FastAPI scoring with persisted prediction history."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from churn_prediction.api import create_app
from churn_prediction.storage import PredictionStore, PredictionStoreError, classify_risk
from tests.helpers import make_customer_payload

pytestmark = pytest.mark.integration


def test_api_health_scoring_and_history_round_trip(
    fitted_model_path: Path, sqlite_store: PredictionStore
) -> None:
    single = make_customer_payload(customerID="A-001")
    batch = [
        make_customer_payload(customerID="B-002", tenure=4),
        make_customer_payload(
            customerID="C-003",
            tenure=48,
            Contract="Two year",
            MonthlyCharges=105.0,
            TotalCharges=5000.0,
        ),
    ]
    app = create_app(model_path=fitted_model_path, prediction_store=sqlite_store)

    with TestClient(app, raise_server_exceptions=False) as client:
        health = client.get("/health")
        single_response = client.post("/predict", json=single)
        batch_response = client.post("/predict/batch", json={"customers": batch})

    assert health.status_code == 200
    health_body = health.json()
    assert health_body["status"] == "healthy"
    assert health_body["model_loaded"] is True
    assert health_body["model_type"] == "Pipeline(LogisticRegression)"
    assert health_body["decision_threshold"] == 0.5

    assert single_response.status_code == 200
    single_body = single_response.json()
    assert single_body["customerID"] == "A-001"
    assert 0.0 <= single_body["churn_probability"] <= 1.0
    assert single_body["churn_prediction"] == (single_body["churn_probability"] >= 0.5)

    assert batch_response.status_code == 200
    batch_body = batch_response.json()
    assert batch_body["count"] == 2
    assert [item["customerID"] for item in batch_body["predictions"]] == ["B-002", "C-003"]
    assert batch_body["decision_threshold"] == 0.5

    history = sqlite_store.load_history()
    requests = sqlite_store.load_requests()

    assert len(history) == 3
    assert history["customerID"].tolist() == ["A-001", "B-002", "C-003"]
    assert history["source"].tolist() == ["API", "API", "API"]
    assert history["request_id"].nunique() == 2
    assert history["timestamp"].notna().all()
    assert history["decision_threshold"].tolist() == [0.5, 0.5, 0.5]
    expected_probabilities = [
        single_body["churn_probability"],
        *[item["churn_probability"] for item in batch_body["predictions"]],
    ]
    assert history["churn_probability"].tolist() == pytest.approx(expected_probabilities)
    assert history["risk_category"].tolist() == [
        classify_risk(value) for value in expected_probabilities
    ]
    assert history["contract"].tolist() == [
        single["Contract"],
        batch[0]["Contract"],
        batch[1]["Contract"],
    ]
    assert history["tenure"].tolist() == [12, 4, 48]
    assert history["monthly_charges"].tolist() == pytest.approx(
        [single["MonthlyCharges"], batch[0]["MonthlyCharges"], batch[1]["MonthlyCharges"]]
    )

    assert len(requests) == 2
    assert requests["endpoint"].tolist() == ["/predict", "/predict/batch"]
    assert requests["mode"].tolist() == ["single", "batch"]
    assert requests["record_count"].tolist() == [1, 2]
    assert requests["model_name"].tolist() == ["Pipeline(LogisticRegression)"] * 2
    assert requests["decision_threshold"].tolist() == [0.5, 0.5]
    single_payload = requests["request_payload"].iloc[0]
    assert isinstance(single_payload, list) and len(single_payload) == 1
    assert single_payload[0]["customerID"] == "A-001"
    assert len(requests["request_payload"].iloc[1]) == 2

    assert sqlite_store.clear_history() == 3
    assert sqlite_store.load_history().empty
    assert sqlite_store.load_requests().empty


def test_api_scoring_survives_persistence_failure(
    fitted_model_path: Path,
    sqlite_store: PredictionStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_save(*args: object, **kwargs: object):
        raise PredictionStoreError("database down")

    monkeypatch.setattr(sqlite_store, "save_predictions", fail_save)
    app = create_app(model_path=fitted_model_path, prediction_store=sqlite_store)

    with TestClient(app, raise_server_exceptions=False) as client:
        single = client.post("/predict", json=make_customer_payload())
        batch = client.post(
            "/predict/batch",
            json={"customers": [make_customer_payload(customerID="B-002")]},
        )

    assert single.status_code == 200
    assert batch.status_code == 200
    assert "churn_probability" in single.json()
    assert batch.json()["count"] == 1


def test_api_starts_and_scores_when_database_is_unavailable(
    fitted_model_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_parent = tmp_path / "missing" / "history.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{missing_parent.as_posix()}")
    app = create_app(model_path=fitted_model_path)

    with TestClient(app, raise_server_exceptions=False) as client:
        health = client.get("/health")
        ready = client.get("/ready")
        response = client.post("/predict", json=make_customer_payload())
        store_error = client.app.state.prediction_store_error
        store_available = client.app.state.prediction_store is not None

    assert health.status_code == 200
    assert health.json()["status"] == "healthy"
    assert health.json()["prediction_store_available"] is False
    assert ready.status_code == 503
    assert ready.json()["status"] == "not_ready"
    assert ready.json()["prediction_store_available"] is False
    assert response.status_code == 200
    assert store_available is False
    assert store_error is not None
    assert "prediction database" in store_error.lower()


def test_api_validation_and_model_failure_contracts(
    fitted_model_path: Path, sqlite_store: PredictionStore
) -> None:
    app = create_app(model_path=fitted_model_path, prediction_store=sqlite_store)
    with TestClient(app, raise_server_exceptions=False) as client:
        invalid = client.post(
            "/predict",
            json={**make_customer_payload(), "Contract": "Weekly"},
        )
        malformed = client.post(
            "/predict",
            content="{not-json",
            headers={"Content-Type": "application/json"},
        )
        missing = client.get("/does-not-exist")
        openapi = client.get("/openapi.json")

    assert invalid.status_code == 422
    assert invalid.json()["error"] == "validation_error"
    assert invalid.json()["errors"]
    assert malformed.status_code == 422
    assert missing.status_code == 404
    assert missing.json()["error"] == "http_error"
    assert openapi.status_code == 200
    assert {"/health", "/predict", "/predict/batch"} <= set(openapi.json()["paths"])
    assert sqlite_store.load_history().empty
