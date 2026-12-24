"""Integration tests for FastAPI monitoring endpoints and persisted outcomes."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn_prediction.api import create_app
from churn_prediction.monitoring import MonitoringService, build_reference_profile
from churn_prediction.storage import PredictionStore
from tests.helpers import make_customer_frame, make_customer_payload

pytestmark = pytest.mark.integration


def test_api_monitoring_endpoints_track_scoring_errors_drift_and_outcomes(
    fitted_model_path: Path,
    sqlite_store: PredictionStore,
) -> None:
    customers = make_customer_frame(n_rows=3)
    reference_profile = build_reference_profile(customers)
    monitoring = MonitoringService(reference_profile=reference_profile)
    app = create_app(
        model_path=fitted_model_path,
        prediction_store=sqlite_store,
        monitoring=monitoring,
    )
    single_request_id = "11111111-1111-4111-8111-111111111111"
    records = json.loads(customers.to_json(orient="records"))
    single_payload = records[0]
    batch_payloads = records[1:]

    with TestClient(app, raise_server_exceptions=False) as client:
        single = client.post(
            "/predict",
            json=single_payload,
            headers={"X-Request-ID": single_request_id},
        )
        batch = client.post("/predict/batch", json={"customers": batch_payloads})
        predicted_labels = [
            bool(single.json()["churn_prediction"]),
            *[bool(item["churn_prediction"]) for item in batch.json()["predictions"]],
        ]
        invalid = client.post(
            "/predict",
            json={**make_customer_payload(), "Contract": "Weekly"},
        )
        summary_response = client.get("/monitoring/summary")
        metrics_response = client.get("/metrics")
        openapi = client.get("/openapi.json")

        outcome_response = client.post(
            "/monitoring/outcomes",
            json={
                "outcomes": [
                    {
                        "customerID": str(customers["customerID"].iloc[0]),
                        "actual_churn": predicted_labels[0],
                        "request_id": single_request_id,
                    },
                    {
                        "customerID": str(customers["customerID"].iloc[1]),
                        "actual_churn": predicted_labels[1],
                    },
                    {
                        "customerID": str(customers["customerID"].iloc[2]),
                        "actual_churn": predicted_labels[2],
                    },
                ]
            },
        )
        updated_outcome = client.post(
            "/monitoring/outcomes",
            json={
                "outcomes": [
                    {
                        "customerID": str(customers["customerID"].iloc[1]),
                        "actual_churn": predicted_labels[1],
                        "observed_at": "2099-01-05T00:00:00Z",
                    }
                ]
            },
        )
        after_outcomes = client.get("/monitoring/summary")
        metrics_after = client.get("/metrics")
        stored_outcomes = sqlite_store.load_outcomes()

        missing = client.post(
            "/monitoring/outcomes",
            json={"outcomes": [{"customerID": "UNKNOWN-CUSTOMER", "actual_churn": True}]},
        )
        extra_field = client.post(
            "/monitoring/outcomes",
            json={
                "outcomes": [
                    {
                        "customerID": "A-001",
                        "actual_churn": True,
                        "unexpected": "value",
                    }
                ]
            },
        )
        non_boolean = client.post(
            "/monitoring/outcomes",
            json={"outcomes": [{"customerID": "A-001", "actual_churn": "true"}]},
        )

        sqlite_store.clear_history()
        after_clear = client.get("/monitoring/summary")

    assert single.status_code == 200
    assert single.headers["X-Request-ID"] == single_request_id
    assert batch.status_code == 200
    assert batch.headers["X-Request-ID"] != single_request_id
    assert invalid.status_code == 422

    assert summary_response.status_code == 200
    summary = summary_response.json()
    assert summary["traffic"]["prediction_requests"] == 2.0
    assert summary["traffic"]["scored_rows"] == 3.0
    assert summary["traffic"]["outcomes_recorded"] == 0.0
    assert summary["latency"]["count"] == 2
    assert summary["latency"]["by_endpoint_mode"][0]["labels"] == {
        "endpoint": "/predict",
        "mode": "single",
    }
    assert summary["errors"]["total"] >= 1.0
    assert summary["errors"]["by_type"]["validation_error"] >= 1.0
    assert summary["errors"]["by_endpoint"]["/predict"] >= 1.0
    assert summary["http"]["requests_total"] >= 3.0
    assert summary["http"]["by_status"]["200"] >= 1.0
    assert summary["http"]["by_status"]["422"] >= 1.0
    assert summary["data_drift"]["status"] == "stable"
    assert summary["data_drift"]["sample_size"] == 3
    assert summary["model_performance"]["status"] == "insufficient_data"
    assert summary["model_performance"]["labeled_count"] == 0

    assert metrics_response.status_code == 200
    assert metrics_response.headers["content-type"].startswith("text/plain; version=0.0.4")
    metrics_before = metrics_response.text
    assert (
        'churn_prediction_requests_total{endpoint="/predict",mode="single"} 1.0' in metrics_before
    )
    assert (
        'churn_prediction_requests_total{endpoint="/predict/batch",mode="batch"} 1.0'
        in metrics_before
    )
    assert 'churn_prediction_rows_total{endpoint="/predict/batch",mode="batch"} 2.0' in (
        metrics_before
    )
    assert "churn_prediction_latency_seconds_bucket" in metrics_before
    assert 'churn_prediction_errors_total{endpoint="/predict",error_type="validation_error"}' in (
        metrics_before
    )
    assert 'churn_http_requests_total{method="POST",path="/predict",status="200"} 1.0' in (
        metrics_before
    )
    assert "churn_prediction_data_drift_max_psi" in metrics_before
    assert "churn_prediction_model_performance" not in metrics_before

    paths = openapi.json()["paths"]
    assert {"/metrics", "/monitoring/summary", "/monitoring/outcomes"} <= set(paths)
    assert "post" in paths["/monitoring/outcomes"]

    assert outcome_response.status_code == 201
    assert outcome_response.json() == {"recorded": 3}
    assert updated_outcome.status_code == 201
    assert updated_outcome.json() == {"recorded": 1}

    after_body = after_outcomes.json()
    assert after_body["traffic"]["outcomes_recorded"] == 4.0
    performance = after_body["model_performance"]
    assert performance["status"] == "ok"
    assert performance["labeled_count"] == 3
    assert performance["accuracy"] == pytest.approx(1.0)
    both_classes = len(set(predicted_labels)) == 2
    if both_classes:
        assert performance["precision"] == pytest.approx(1.0)
        assert performance["recall"] == pytest.approx(1.0)
        assert performance["f1"] == pytest.approx(1.0)
        assert performance["roc_auc"] == pytest.approx(1.0)
        assert performance["average_precision"] == pytest.approx(1.0)
    else:
        assert performance["roc_auc"] is None
        assert performance["average_precision"] is None
    assert performance["actual_positive_rate"] == pytest.approx(sum(predicted_labels) / 3)
    assert performance["observed_at_min"] is not None
    assert performance["observed_at_max"] == "2099-01-05T00:00:00Z"

    metrics_text = metrics_after.text
    assert "churn_prediction_outcomes_total 4.0" in metrics_text
    assert 'churn_prediction_model_performance{metric="accuracy"} 1.0' in metrics_text
    if both_classes:
        assert 'churn_prediction_model_performance{metric="roc_auc"} 1.0' in metrics_text
        assert 'churn_prediction_model_performance{metric="f1"} 1.0' in metrics_text
    assert "churn_prediction_model_labeled_samples 3.0" in metrics_text

    assert len(stored_outcomes) == 3
    stored_by_customer = stored_outcomes.set_index("customerID")
    customer_ids = customers["customerID"].tolist()
    assert stored_by_customer.loc[customer_ids, "actual_churn"].tolist() == predicted_labels
    assert stored_by_customer.loc[str(customer_ids[1]), "observed_at"] == pd.Timestamp(
        "2099-01-05T00:00:00Z"
    )

    assert missing.status_code == 404
    assert missing.json()["error"] == "prediction_not_found"
    assert extra_field.status_code == 422
    assert extra_field.json()["error"] == "validation_error"
    assert non_boolean.status_code == 422
    assert non_boolean.json()["error"] == "validation_error"

    cleared = after_clear.json()
    assert cleared["model_performance"]["status"] == "insufficient_data"
    assert cleared["model_performance"]["labeled_count"] == 0


def test_api_monitoring_degrades_without_reference_profile_or_store(
    fitted_model_path: Path,
    sqlite_store: PredictionStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monitoring = MonitoringService(
        store=sqlite_store,
        reference_profile_path=tmp_path / "missing-profile.json",
    )
    app = create_app(
        model_path=fitted_model_path,
        prediction_store=sqlite_store,
        monitoring=monitoring,
    )

    with TestClient(app, raise_server_exceptions=False) as client:
        summary = client.get("/monitoring/summary")
        metrics = client.get("/metrics")
        missing_prediction = client.post(
            "/monitoring/outcomes",
            json={"outcomes": [{"customerID": "NOPE", "actual_churn": True}]},
        )

    assert summary.status_code == 200
    body = summary.json()
    assert body["data_drift"]["status"] == "unavailable"
    assert "not found" in body["data_drift"]["reason"].lower()
    assert body["data_drift"]["reference_profile_path"] == str(tmp_path / "missing-profile.json")
    assert body["model_performance"]["status"] == "insufficient_data"
    assert metrics.status_code == 200
    assert "churn_prediction_data_drift_max_psi" not in metrics.text
    assert "churn_prediction_model_performance" not in metrics.text
    assert missing_prediction.status_code == 404

    missing_parent = tmp_path / "missing" / "history.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{missing_parent.as_posix()}")
    unavailable_app = create_app(model_path=fitted_model_path)
    with TestClient(unavailable_app, raise_server_exceptions=False) as client:
        unavailable = client.post(
            "/monitoring/outcomes",
            json={"outcomes": [{"customerID": "A-001", "actual_churn": True}]},
        )
        unavailable_summary = client.get("/monitoring/summary")

    assert unavailable.status_code == 503
    assert unavailable.json()["error"] == "prediction_store_unavailable"
    assert unavailable_summary.status_code == 200
    assert unavailable_summary.json()["model_performance"]["status"] == "unavailable"


def test_api_monitoring_records_model_unavailable_errors(
    tmp_path: Path,
    sqlite_store: PredictionStore,
) -> None:
    app = create_app(
        model_path=tmp_path / "missing-model.joblib",
        prediction_store=sqlite_store,
    )

    with TestClient(app, raise_server_exceptions=False) as client:
        health = client.get("/health")
        prediction = client.post("/predict", json=make_customer_payload())
        summary = client.get("/monitoring/summary")
        metrics = client.get("/metrics")

    trace = metrics.text
    assert health.status_code == 503
    assert prediction.status_code == 503
    body = summary.json()
    assert body["traffic"]["prediction_requests"] == 0.0
    assert body["errors"]["total"] == 1.0
    assert body["errors"]["by_type"] == {"model_unavailable": 1.0}
    assert body["errors"]["by_endpoint"] == {"/predict": 1.0}
    assert body["http"]["by_status"]["503"] >= 2.0
    assert (
        'churn_prediction_errors_total{endpoint="/predict",error_type="model_unavailable"} 1.0'
        in trace
    )


def test_api_rejects_duplicate_outcome_entries(
    fitted_model_path: Path,
    sqlite_store: PredictionStore,
) -> None:
    app = create_app(model_path=fitted_model_path, prediction_store=sqlite_store)
    customer_id = "DUP-001"

    with TestClient(app, raise_server_exceptions=False) as client:
        scored = client.post(
            "/predict",
            json=make_customer_payload(customerID=customer_id),
        )
        repeated = client.post(
            "/monitoring/outcomes",
            json={
                "outcomes": [
                    {"customerID": customer_id, "actual_churn": True},
                    {"customerID": f"  {customer_id}  ", "actual_churn": False},
                ]
            },
        )
        colliding = client.post(
            "/monitoring/outcomes",
            json={
                "outcomes": [
                    {"customerID": customer_id, "actual_churn": True},
                    {
                        "customerID": customer_id,
                        "actual_churn": False,
                        "request_id": scored.headers["X-Request-ID"],
                    },
                ]
            },
        )

    assert scored.status_code == 200
    assert repeated.status_code == 422
    assert repeated.json()["error"] == "validation_error"
    assert colliding.status_code == 422
    assert colliding.json()["error"] == "validation_error"
    assert sqlite_store.load_outcomes().empty
