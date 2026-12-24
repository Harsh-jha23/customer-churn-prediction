"""Fast unit tests for API schemas and pure helper functions."""

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.linear_model import LogisticRegression

from churn_prediction.api import (
    MAX_BATCH_SIZE,
    BatchPredictionRequest,
    CustomerFeatures,
    OutcomeInput,
    OutcomeRequest,
    _describe_model,
    _error_payload,
    _path_requires_api_key,
    _resolve_api_key,
    _safe_model_error,
    _to_prediction_response,
)
from churn_prediction.features import build_model_pipeline
from tests.helpers import make_customer_payload

pytestmark = pytest.mark.unit


def test_customer_features_accepts_valid_payload_and_strips_whitespace() -> None:
    payload = make_customer_payload(customerID="  A-001  ")

    customer = CustomerFeatures.model_validate(payload)

    assert customer.customerID == "A-001"
    assert customer.model_dump()["Contract"] == "One year"
    assert customer.SeniorCitizen == 0


def test_customer_features_allows_omitted_identifier_and_rejects_extras() -> None:
    payload = make_customer_payload()
    payload.pop("customerID")

    customer = CustomerFeatures.model_validate(payload)
    assert customer.customerID is None

    with pytest.raises(ValidationError):
        CustomerFeatures.model_validate(make_customer_payload(unexpected="value"))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tenure", -1),
        ("tenure", 121),
        ("SeniorCitizen", 2),
        ("Contract", "Weekly"),
        ("MonthlyCharges", "not-a-number"),
        ("TotalCharges", -5.0),
        ("Partner", "Maybe"),
        ("customerID", "   "),
    ],
)
def test_customer_features_rejects_invalid_values(field: str, value: object) -> None:
    payload = make_customer_payload(**{field: value})
    with pytest.raises(ValidationError):
        CustomerFeatures.model_validate(payload)


def test_batch_prediction_request_enforces_size_limits() -> None:
    single = make_customer_payload()

    request = BatchPredictionRequest.model_validate({"customers": [single]})
    assert len(request.customers) == 1

    with pytest.raises(ValidationError):
        BatchPredictionRequest.model_validate({"customers": []})
    with pytest.raises(ValidationError):
        BatchPredictionRequest.model_validate({"customers": [single] * (MAX_BATCH_SIZE + 1)})


def test_error_payload_serializes_validation_issues() -> None:
    payload = _error_payload(
        "validation_error",
        "Request validation failed.",
        [{"field": "tenure", "message": "Input should be >= 0", "type": "greater_than_equal"}],
    )

    assert payload["error"] == "validation_error"
    assert payload["detail"] == "Request validation failed."
    assert payload["errors"] == [
        {"field": "tenure", "message": "Input should be >= 0", "type": "greater_than_equal"}
    ]
    assert "errors" not in _error_payload("http_error", "Not Found")


def test_describe_model_reports_pipeline_and_plain_estimators() -> None:
    pipeline = build_model_pipeline(LogisticRegression(max_iter=1000))
    assert _describe_model(pipeline) == "Pipeline(LogisticRegression)"
    assert _describe_model(LogisticRegression()) == "LogisticRegression"


def test_to_prediction_response_handles_optional_customer_id_and_probability() -> None:
    row = pd.Series(
        {
            "customerID": float("nan"),
            "churn_probability": 0.62,
            "churn_prediction": True,
            "churn_label": "Yes",
        }
    )

    response = _to_prediction_response(row)

    assert response.customerID is None
    assert response.churn_probability == pytest.approx(0.62)
    assert response.churn_prediction is True
    assert response.churn_label == "Yes"
    assert response.decision_threshold == 0.5


def test_outcome_request_accepts_optional_request_id_and_timestamp() -> None:
    request = OutcomeRequest.model_validate(
        {
            "outcomes": [
                {
                    "customerID": "  A-001  ",
                    "actual_churn": True,
                    "request_id": "11111111-1111-4111-8111-111111111111",
                    "observed_at": "2026-01-02T03:04:05Z",
                }
            ]
        }
    )

    outcome = request.outcomes[0]
    assert outcome.customerID == "A-001"
    assert outcome.actual_churn is True
    assert str(outcome.request_id) == "11111111-1111-4111-8111-111111111111"
    assert outcome.observed_at is not None
    assert outcome.observed_at.utcoffset() is not None


def test_outcome_input_requires_boolean_label_and_non_empty_customer() -> None:
    assert OutcomeInput.model_validate({"customerID": "A", "actual_churn": False}) is not None
    for invalid in ("true", 1, "yes", None):
        with pytest.raises(ValidationError):
            OutcomeInput.model_validate({"customerID": "A", "actual_churn": invalid})
    for customer_id in ("", "   ", "x" * 129):
        with pytest.raises(ValidationError):
            OutcomeInput.model_validate({"customerID": customer_id, "actual_churn": True})


def test_outcome_request_rejects_empty_extras_and_bad_values() -> None:
    with pytest.raises(ValidationError):
        OutcomeRequest.model_validate({"outcomes": []})
    with pytest.raises(ValidationError):
        OutcomeRequest.model_validate(
            {
                "outcomes": [
                    {
                        "customerID": "A",
                        "actual_churn": True,
                        "unexpected": "value",
                    }
                ]
            }
        )
    with pytest.raises(ValidationError):
        OutcomeInput.model_validate(
            {
                "customerID": "A",
                "actual_churn": True,
                "request_id": "not-a-uuid",
            }
        )


def test_outcome_request_rejects_duplicate_customer_request_pairs() -> None:
    request_id = "11111111-1111-4111-8111-111111111111"
    with pytest.raises(ValidationError, match="Duplicate outcomes"):
        OutcomeRequest.model_validate(
            {
                "outcomes": [
                    {"customerID": "  A-001 ", "actual_churn": True},
                    {"customerID": "A-001", "actual_churn": False},
                ]
            }
        )
    with pytest.raises(ValidationError, match="Duplicate outcomes"):
        OutcomeRequest.model_validate(
            {
                "outcomes": [
                    {
                        "customerID": "A-001",
                        "actual_churn": True,
                        "request_id": request_id,
                    },
                    {
                        "customerID": "A-001",
                        "actual_churn": False,
                        "request_id": request_id,
                    },
                ]
            }
        )


@pytest.mark.parametrize(
    ("api_key", "expected"),
    [(None, None), ("", None), ("   ", None), ("  secret  ", "secret")],
)
def test_resolve_api_key_normalizes_explicit_values(
    api_key: str | None, expected: str | None
) -> None:
    assert _resolve_api_key(api_key) == expected


def test_resolve_api_key_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHURN_API_KEY", "  env-secret  ")
    assert _resolve_api_key() == "env-secret"
    monkeypatch.setenv("CHURN_API_KEY", "   ")
    assert _resolve_api_key() is None
    monkeypatch.delenv("CHURN_API_KEY", raising=False)
    assert _resolve_api_key() is None


@pytest.mark.parametrize(
    ("path", "protected"),
    [
        ("/predict", True),
        ("/predict/", True),
        ("/predict/batch", True),
        ("/monitoring", True),
        ("/monitoring/summary", True),
        ("/monitoring/outcomes/", True),
        ("/metrics", True),
        ("/metrics/", True),
        ("/predict-other", False),
        ("/health", False),
        ("/ready", False),
        ("/docs", False),
        ("/openapi.json", False),
    ],
)
def test_path_requires_api_key_protects_scoring_and_monitoring_only(
    path: str, protected: bool
) -> None:
    assert _path_requires_api_key(path) is protected


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (FileNotFoundError("C:/secret/model.joblib"), "Model artifact not found."),
        (
            TypeError("no predict_proba"),
            "Model artifact is invalid or does not implement predict_proba().",
        ),
        (ValueError("bad classes [1]"), "Model artifact has invalid classes; expected [0, 1]."),
        (RuntimeError("internal path C:/secret"), "Model artifact could not be loaded."),
    ],
)
def test_safe_model_error_hides_artifact_paths_and_internal_details(
    error: Exception, expected: str
) -> None:
    assert _safe_model_error(error) == expected
