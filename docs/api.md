# Churn Prediction FastAPI Backend

The project includes a FastAPI inference service in [`src/churn_prediction/api.py`](../src/churn_prediction/api.py), backed by the reusable joblib inference helpers in [`src/churn_prediction/predict.py`](../src/churn_prediction/predict.py). The service separates liveness (`/health`) from readiness (`/ready`), validates inputs with Pydantic v2, persists prediction history on a best-effort basis, and supports optional API-key authentication for scoring and monitoring routes.

## Running the API

Train the selected model first so `models/churn_model.joblib` exists (the artifact is git-ignored), or point the service at another artifact with the `CHURN_MODEL_PATH` environment variable.

```powershell
# Windows (PowerShell)
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m churn_prediction.train   # one-time, creates models/churn_model.joblib
.\.venv\Scripts\python.exe -m uvicorn churn_prediction.api:app --host 127.0.0.1 --port 8000
```

```bash
# macOS / Linux
PYTHONPATH=src .venv/bin/python -m churn_prediction.train
PYTHONPATH=src .venv/bin/python -m uvicorn churn_prediction.api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/docs> for the interactive Swagger UI or <http://127.0.0.1:8000/redoc> for ReDoc. The model is loaded during FastAPI lifespan startup. If the artifact is missing or invalid, the process still starts so health checks work: `GET /health` returns `503` and prediction endpoints return a structured `503` error until a valid model is supplied and the service restarts.

The `app` object is exported as `churn_prediction.api:app` for Uvicorn. The default model path is `models/churn_model.joblib`; override it with:

```powershell
$env:CHURN_MODEL_PATH = "C:\path\to\model.joblib"
```

`load_model()` deserializes a joblib artifact, which can execute arbitrary Python code. Treat `CHURN_MODEL_PATH` and the model directory as trusted deployment inputs and restrict write access to them. In the container stack, the `models/` bind mount is read-only.

### Authentication

Authentication is optional and controlled by `CHURN_API_KEY` (or the `api_key` argument to `create_app()`). Leave it empty for local development on a trusted network. When it is non-empty:

- `POST /predict`, `POST /predict/batch`, `POST /monitoring/outcomes`, `GET /monitoring/summary`, and `GET /metrics` require a matching key.
- Send the key as `X-API-Key: <key>` or `Authorization: Bearer <key>`. Leading and trailing whitespace is trimmed from configured and supplied values.
- `GET /health`, `GET /ready`, `/docs`, `/redoc`, and `/openapi.json` remain public so orchestrators and developers can inspect the service without credentials.
- Missing or invalid credentials return HTTP `401` with `{"error": "unauthorized", "detail": "Missing or invalid API key."}`, `WWW-Authenticate: ApiKey`, and the resolved `X-Request-ID` response header.
- Key comparison uses constant-time comparison. Startup logs `api_authentication_disabled` at warning level when no key is configured, and `api_started` records whether authentication is enabled.

Example authenticated request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $CHURN_API_KEY" \
  -d @customer.json
```

The API key is a single shared secret for service-to-service protection; there is no user identity, role model, token expiry, or per-client rate limiting. Put the service behind TLS and a gateway or proxy when exposing it beyond a trusted network, and rotate the key through your deployment secret manager.

### Running with Docker Compose

The API is also built into the shared runtime image and orchestrated with PostgreSQL and the dashboard by `compose.yaml`. Train the model on the host first, then run `docker compose up --build -d`. The API is served at <http://localhost:8000> with `/health`, `/ready`, and Swagger UI at `/docs`. Compose publishes ports on `127.0.0.1` by default and passes `CHURN_API_KEY` through `.env`. See [`docs/docker.md`](docker.md) for prerequisites, smoke checks, port/credential overrides, and troubleshooting.

## Prediction persistence

Successful `/predict` and `/predict/batch` calls are persisted to PostgreSQL through `DATABASE_URL` (see [`docs/database.md`](database.md)). Each request writes one `prediction_requests` row plus one `prediction_history` row per scored customer, including probability, risk band, label, threshold, UTC timestamp, customer details, and raw features. The request's `model_name` is recorded as a pipeline label such as `Pipeline(XGBClassifier)` rather than a filesystem path. The database is initialized during lifespan startup.

Persistence is best-effort so scoring stays available if PostgreSQL is down or `DATABASE_URL` is misconfigured: the API still starts, `/health` continues to report model health (with `prediction_store_available: false`), `/ready` returns `503` because the store cannot answer `SELECT 1`, prediction responses keep the same schema, and persistence errors are logged server-side. The default local URL is `postgresql+psycopg://churn:churn@localhost:5432/churn_prediction`; start a local server with `docker compose up -d postgres` if needed. Observed churn labels sent to `POST /monitoring/outcomes` are stored in `prediction_outcomes` and used for model performance monitoring (see [`docs/monitoring.md`](monitoring.md) and [`docs/database.md`](database.md)).

## Endpoints

When `CHURN_API_KEY` is set, all routes except `/health`, `/ready`, and documentation routes require `X-API-Key` or `Authorization: Bearer`; unauthenticated requests for protected routes return `401`.

| Method | Path | Purpose | Success | Errors |
| --- | --- | --- | --- | --- |
| `GET` | `/health` | Liveness check for the service and loaded model | `200` with `status: "healthy"` | `503` with `status: "unhealthy"` when the model is unavailable |
| `GET` | `/ready` | Readiness check requiring a loaded model and reachable prediction store | `200` with `status: "ready"` | `503` with `status: "not_ready"` when the model or store is unavailable |
| `POST` | `/predict` | Score one customer | `200` `PredictionResponse` | `401` unauthorized, `422` validation, `500` prediction failure, `503` model unavailable |
| `POST` | `/predict/batch` | Score 1–1,000 customers in order | `200` `BatchPredictionResponse` | `401` unauthorized, `422` validation, `500` prediction failure, `503` model unavailable |
| `GET` | `/metrics` | Prometheus text exposition for latency, errors, drift, and performance | `200` Prometheus `0.0.4` text | `401` unauthorized |
| `GET` | `/monitoring/summary` | JSON snapshot of traffic, latency, errors, HTTP, drift, and model performance | `200` JSON object | `401` unauthorized |
| `POST` | `/monitoring/outcomes` | Record 1–1,000 observed churn labels for stored predictions | `201` `{"recorded": n}` | `401` unauthorized, `404` prediction not found, `422` validation, `503` store unavailable |

### Health check

`GET /health` is a public liveness check focused on the loaded model. It does not expose filesystem paths and does not require PostgreSQL to be reachable.

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_type": "Pipeline(XGBClassifier)",
  "model_error": null,
  "prediction_store_available": true,
  "decision_threshold": 0.5
}
```

When the artifact cannot be loaded, the response body has the same shape with `status: "unhealthy"`, `model_loaded: false`, `model_type: null`, a sanitized `model_error` message, and HTTP status `503`. `model_error` is limited to safe categories (`Model artifact not found.`, invalid artifact or `predict_proba()`, invalid classes, or a generic load failure) so internal paths and exception details are only written to server logs. If PostgreSQL is unavailable, `/health` can still return `200` with `prediction_store_available: false`; use `/ready` for readiness probes.

### Readiness check

`GET /ready` is a public readiness check that verifies the model is loaded and runs `SELECT 1` (`PredictionStore.ping()`) against the configured prediction database.

```json
{
  "status": "ready",
  "model_loaded": true,
  "prediction_store_available": true,
  "decision_threshold": 0.5
}
```

It returns `200` only when both the model and prediction store are available. Otherwise it returns `503` with `status: "not_ready"` and the corresponding `model_loaded` or `prediction_store_available` flags. Compose uses `/ready` for the API container health check; standalone liveness checks can use `/health`.

### Single prediction

`POST /predict`

The body contains the 19 raw Telco customer features plus an optional `customerID` that is echoed back in the response. Feature names match the dataset columns exactly. All fields are required except `customerID`.

```json
{
  "customerID": "5178-LMXOP",
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 1,
  "PhoneService": "Yes",
  "MultipleLines": "Yes",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 95.1,
  "TotalCharges": 95.1
}
```

Response:

```json
{
  "customerID": "5178-LMXOP",
  "churn_probability": 0.958,
  "churn_prediction": true,
  "churn_label": "Yes",
  "decision_threshold": 0.5
}
```

The exact probability depends on the loaded model artifact. Predictions use a fixed `0.5` decision threshold; `churn_probability` is the class-1 probability (churn) from the fitted pipeline. Because XGBoost was fitted with `scale_pos_weight`, probabilities are useful for ranking but are not calibrated yet.

### Batch prediction

`POST /predict/batch`

The body wraps a `customers` list of 1–1,000 single-customer objects with the same validation rules. Predictions preserve request order and each item's `customerID`.

```json
{
  "customers": [
    {
      "customerID": "A-001",
      "gender": "Female",
      "SeniorCitizen": 0,
      "Partner": "Yes",
      "Dependents": "No",
      "tenure": 12,
      "PhoneService": "Yes",
      "MultipleLines": "No",
      "InternetService": "DSL",
      "OnlineSecurity": "Yes",
      "OnlineBackup": "No",
      "DeviceProtection": "Yes",
      "TechSupport": "No",
      "StreamingTV": "No",
      "StreamingMovies": "No",
      "Contract": "One year",
      "PaperlessBilling": "Yes",
      "PaymentMethod": "Mailed check",
      "MonthlyCharges": 70.5,
      "TotalCharges": 845.0
    }
  ]
}
```

Response:

```json
{
  "count": 1,
  "predictions": [
    {
      "customerID": "A-001",
      "churn_probability": 0.214,
      "churn_prediction": false,
      "churn_label": "No",
      "decision_threshold": 0.5
    }
  ],
  "decision_threshold": 0.5
}
```

## Monitoring endpoints

Full monitoring architecture, metric definitions, drift methodology, authentication-aware scrape configuration, and Prometheus scrape configuration are documented in [`docs/monitoring.md`](monitoring.md). When `CHURN_API_KEY` is set, `/metrics`, `/monitoring/summary`, and `/monitoring/outcomes` require the same API key as prediction routes.

### Prometheus metrics

`GET /metrics` returns counters and histograms in Prometheus text format, for example:

```text
# HELP churn_prediction_requests_total Total successful prediction requests by endpoint and mode.
# TYPE churn_prediction_requests_total counter
churn_prediction_requests_total{endpoint="/predict",mode="single"} 1.0
churn_prediction_latency_seconds_bucket{endpoint="/predict",le="0.025",mode="single"} 1
```

Drift and outcome-based performance gauges appear when a reference profile and labeled outcomes are available.

### Monitoring summary

`GET /monitoring/summary` returns a JSON snapshot (`generated_at`, `traffic`, `latency`, `errors`, `http`, `data_drift`, `model_performance`). Drift or performance sections report `status: "unavailable"` or `"insufficient_data"` with a `reason` instead of failing when the reference profile or outcome labels are missing.

### Outcome feedback

`POST /monitoring/outcomes` records observed churn labels matched to stored predictions:

```json
{
  "outcomes": [
    {
      "customerID": "A-001",
      "actual_churn": true
    },
    {
      "customerID": "A-002",
      "actual_churn": false,
      "request_id": "11111111-1111-4111-8111-111111111111",
      "observed_at": "2026-01-05T00:00:00Z"
    }
  ]
}
```

- `customerID` is required (trimmed, 1–128 characters).
- `actual_churn` must be a JSON boolean (strict; strings like `"true"` and integers are rejected).
- `request_id` is optional; without it the latest stored prediction for that customer is matched. Provide it when labeling an older prediction.
- `observed_at` is optional ISO-8601 timestamp (stored in UTC); defaults to the current UTC time.
- Payloads allow 1–1,000 outcomes and reject unknown fields.
- A batch cannot contain duplicate `(customerID, request_id)` entries, and multiple entries that resolve to the same stored prediction are rejected before any labels are written.
- Re-recording an outcome for the same prediction updates `actual_churn` and `observed_at`.
- Successful responses return `201` with `{"recorded": n}`. Unmatched customers or request IDs return `404` with `error: "prediction_not_found"`; invalid or duplicate payloads return `422`; a missing database returns `503`.

## Request IDs and structured logs

The API accepts an optional UUID `X-Request-ID` header, generates one when missing or invalid, and returns the resolved ID in the `X-Request-ID` response header on success, validation errors, authentication failures, HTTP errors, and unhandled server errors. Prediction request IDs are persisted with `prediction_requests` / `prediction_history`, so outcome feedback can reference the same UUID. The middleware records HTTP metrics and emits structured logs with stable `event` fields (`http_request`, `prediction_completed`, `request_validation_failed`, `authentication_failed`, `outcomes_recorded`, etc.). `LOG_FORMAT=json` (default) emits one JSON object per line; `LOG_FORMAT=text` is available for local development, and `LOG_LEVEL` controls verbosity.

## Input validation

Validation is implemented with Pydantic v2 models in `api.py`:

- `customerID`, when provided, must be a non-empty string of at most 64 characters after trimming.
- `gender`: `Female` or `Male`.
- `SeniorCitizen`: integer `0` or `1`.
- `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`: `Yes` or `No`.
- `tenure`: integer `0`–`120`.
- `MultipleLines`: `No`, `Yes`, or `No phone service`.
- `InternetService`: `DSL`, `Fiber optic`, or `No`.
- `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`: `No`, `Yes`, or `No internet service`.
- `Contract`: `Month-to-month`, `One year`, or `Two year`.
- `PaymentMethod`: `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, or `Credit card (automatic)`.
- `MonthlyCharges`: number from `0` to `1000`.
- `TotalCharges`: number from `0` to `1,000,000`.
- Strings are trimmed; `NaN`/infinite numbers are rejected; unknown fields are rejected (`extra="forbid"`).
- A batch must contain `1` to `1000` customers.

## Error handling

Errors use a consistent JSON envelope:

```json
{
  "error": "validation_error",
  "detail": "Request validation failed.",
  "errors": [
    {
      "field": "body.tenure",
      "message": "Input should be greater than or equal to 0",
      "type": "greater_than_equal"
    }
  ]
}
```

| HTTP status | `error` | When |
| ---: | --- | --- |
| `401` | `unauthorized` | Protected route called without a matching API key while `CHURN_API_KEY` is configured |
| `422` | `validation_error` | Invalid JSON, missing/extra fields, bad types, unknown categories, out-of-range values, empty/oversized batch, duplicate outcome pairs, or invalid outcome payload |
| `404` | `prediction_not_found` | An outcome could not be matched to a stored prediction |
| `500` | `prediction_failed` | The model raises during inference or returns malformed/out-of-range probabilities |
| `500` | `internal_server_error` | Unexpected unhandled server error (details are logged, not returned) |
| `503` | `model_unavailable` | Model artifact was not loaded at startup |
| `503` | `prediction_store_unavailable` | Outcome feedback requested while the prediction database is unavailable |
| `503` | `outcome_recording_failed` | A database error occurred while recording outcomes |
| `404`/`405` | `http_error` | Unknown route or unsupported method |

Prediction failures and model-loading problems are logged server-side. Structured error responses include `errors` only for validation failures.

## Programmatic usage

The inference helpers can also be used without FastAPI:

```python
import pandas as pd
from churn_prediction.predict import load_model, predict_churn

model = load_model("models/churn_model.joblib")
customers = pd.DataFrame([{
    "customerID": "A-001",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "No",
    "DeviceProtection": "Yes",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "One year",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Mailed check",
    "MonthlyCharges": 70.5,
    "TotalCharges": 845.0,
}])
print(predict_churn(model, customers))
```

`load_model()` validates that the artifact exists, implements `predict_proba()`, and uses classes `[0, 1]`. `predict_churn()` preserves `customerID` when present, ignores extra columns, and rejects missing features, invalid thresholds, or malformed model output with a `PredictionError`.

## Tests

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest tests\test_predict.py tests\test_api.py `
    tests\unit\test_monitoring_unit.py tests\integration\test_monitoring_integration.py
```

The tests cover model loading/prediction helpers, liveness and readiness checks, single and batch endpoint consistency, validation failures, missing-model degradation, sanitized health errors, structured `401`/`500` errors with request IDs, unknown routes, API-key header/Bearer authentication, `CHURN_MODEL_PATH` and `CHURN_API_KEY` configuration, PostgreSQL persistence round trips using pipeline labels, duplicate outcome rejection, monitoring endpoints and outcome feedback, and graceful behavior when the database is unavailable, using temporary fitted pipelines and SQLite-backed stores rather than the committed repository state. See [`docs/testing.md`](testing.md) for the full unit and integration suites.
