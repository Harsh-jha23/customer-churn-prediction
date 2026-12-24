"""Integration tests for API authentication, readiness, and error request IDs."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from churn_prediction.api import create_app
from churn_prediction.monitoring import MonitoringService
from churn_prediction.storage import PredictionStore
from tests.helpers import make_customer_payload

pytestmark = pytest.mark.integration

TEST_API_KEY = "test-api-key"


@pytest.fixture
def secured_client(fitted_model_path: Path, sqlite_store: PredictionStore) -> Iterator[TestClient]:
    """Yield a TestClient whose scoring and monitoring routes require an API key."""
    app = create_app(
        model_path=fitted_model_path,
        prediction_store=sqlite_store,
        api_key=TEST_API_KEY,
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


@pytest.mark.parametrize(
    ("method", "endpoint", "payload"),
    [
        ("POST", "/predict", make_customer_payload(customerID="AUTH-001")),
        (
            "POST",
            "/predict/batch",
            {"customers": [make_customer_payload(customerID="AUTH-002")]},
        ),
        ("GET", "/metrics", None),
        ("GET", "/monitoring/summary", None),
        (
            "POST",
            "/monitoring/outcomes",
            {"outcomes": [{"customerID": "AUTH-001", "actual_churn": True}]},
        ),
    ],
)
def test_api_key_required_for_scoring_and_monitoring_endpoints(
    secured_client: TestClient,
    method: str,
    endpoint: str,
    payload: dict[str, object] | None,
) -> None:
    response = secured_client.request(method, endpoint, json=payload)

    assert response.status_code == 401
    assert response.json() == {
        "error": "unauthorized",
        "detail": "Missing or invalid API key.",
    }
    assert response.headers["WWW-Authenticate"] == "ApiKey"
    UUID(response.headers["X-Request-ID"])


@pytest.mark.parametrize(
    "headers",
    [
        {"X-API-Key": TEST_API_KEY},
        {"Authorization": f"Bearer {TEST_API_KEY}"},
    ],
)
def test_api_key_accepts_header_and_bearer_token(
    secured_client: TestClient, headers: dict[str, str]
) -> None:
    response = secured_client.post(
        "/predict",
        json=make_customer_payload(customerID="AUTH-OK"),
        headers=headers,
    )
    metrics = secured_client.get("/metrics", headers=headers)

    assert response.status_code == 200
    assert response.json()["customerID"] == "AUTH-OK"
    assert metrics.status_code == 200


def test_health_and_readiness_stay_public_when_api_key_is_enabled(
    secured_client: TestClient,
) -> None:
    health = secured_client.get("/health")
    ready = secured_client.get("/ready")

    assert health.status_code == 200
    assert health.json()["status"] == "healthy"
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"


def test_documentation_endpoints_stay_public_when_api_key_is_enabled(
    secured_client: TestClient,
) -> None:
    docs = secured_client.get("/docs")
    openapi = secured_client.get("/openapi.json")

    assert docs.status_code == 200
    assert openapi.status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {"X-API-Key": "wrong-key"},
        {"Authorization": "Bearer wrong-key"},
        {"Authorization": "Basic dGVzdDp0ZXN0"},
    ],
)
def test_wrong_or_unsupported_credentials_are_rejected(
    secured_client: TestClient, headers: dict[str, str]
) -> None:
    response = secured_client.get("/metrics", headers=headers)

    assert response.status_code == 401
    assert response.json()["error"] == "unauthorized"


def test_authentication_failure_echoes_valid_request_id(
    secured_client: TestClient,
) -> None:
    request_id = "22222222-2222-4222-8222-222222222222"

    response = secured_client.get("/metrics", headers={"X-Request-ID": request_id})

    assert response.status_code == 401
    assert response.headers["X-Request-ID"] == request_id


def test_create_app_reads_api_key_from_environment(
    fitted_model_path: Path,
    sqlite_store: PredictionStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHURN_API_KEY", "env-secret")
    app = create_app(model_path=fitted_model_path, prediction_store=sqlite_store)

    with TestClient(app, raise_server_exceptions=False) as client:
        anonymous = client.post("/predict", json=make_customer_payload())
        authenticated = client.post(
            "/predict",
            json=make_customer_payload(),
            headers={"X-API-Key": "env-secret"},
        )

    assert anonymous.status_code == 401
    assert authenticated.status_code == 200


def test_explicit_empty_api_key_disables_environment_authentication(
    fitted_model_path: Path,
    sqlite_store: PredictionStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHURN_API_KEY", "env-secret")
    app = create_app(
        model_path=fitted_model_path,
        prediction_store=sqlite_store,
        api_key="",
    )

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/predict", json=make_customer_payload())

    assert response.status_code == 200


def test_ready_requires_model_and_available_prediction_store(
    fitted_model_path: Path,
    sqlite_store: PredictionStore,
) -> None:
    app = create_app(model_path=fitted_model_path, prediction_store=sqlite_store)

    with TestClient(app, raise_server_exceptions=False) as client:
        ready = client.get("/ready")
        health = client.get("/health")

    assert ready.status_code == 200
    assert ready.json() == {
        "status": "ready",
        "model_loaded": True,
        "prediction_store_available": True,
        "decision_threshold": 0.5,
    }
    assert health.status_code == 200
    assert health.json()["prediction_store_available"] is True


def test_ready_returns_503_when_database_is_unavailable(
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

    assert health.status_code == 200
    assert health.json()["status"] == "healthy"
    assert health.json()["prediction_store_available"] is False
    assert ready.status_code == 503
    assert ready.json() == {
        "status": "not_ready",
        "model_loaded": True,
        "prediction_store_available": False,
        "decision_threshold": 0.5,
    }


@pytest.mark.parametrize(
    ("method", "endpoint", "kwargs"),
    [
        (
            "POST",
            "/predict",
            {
                "json": {
                    **make_customer_payload(),
                    "Contract": "Weekly",
                }
            },
        ),
        ("GET", "/does-not-exist", {}),
    ],
)
def test_error_responses_include_request_id_header(
    fitted_model_path: Path,
    sqlite_store: PredictionStore,
    method: str,
    endpoint: str,
    kwargs: dict[str, object],
) -> None:
    app = create_app(model_path=fitted_model_path, prediction_store=sqlite_store)
    supplied_id = "33333333-3333-4333-8333-333333333333"

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.request(
            method,
            endpoint,
            headers={"X-Request-ID": supplied_id},
            **kwargs,
        )

    assert response.status_code in {404, 422}
    assert response.headers["X-Request-ID"] == supplied_id


def test_unexpected_500_error_includes_request_id_header(
    fitted_model_path: Path,
    sqlite_store: PredictionStore,
) -> None:
    monitoring = MonitoringService()
    app = create_app(
        model_path=fitted_model_path,
        prediction_store=sqlite_store,
        monitoring=monitoring,
    )
    supplied_id = "44444444-4444-4444-8444-444444444444"

    with TestClient(app, raise_server_exceptions=False) as client:

        def explode() -> dict[str, object]:
            raise RuntimeError("boom")

        monitoring.summary = explode  # type: ignore[method-assign]
        response = client.get(
            "/monitoring/summary",
            headers={"X-Request-ID": supplied_id},
        )

    assert response.status_code == 500
    assert response.json()["error"] == "internal_server_error"
    assert response.headers["X-Request-ID"] == supplied_id
