# Churn Prediction FastAPI Backend

The project includes a FastAPI inference service in [`src/churn_prediction/api.py`](../src/churn_prediction/api.py), backed by the reusable joblib inference helpers in [`src/churn_prediction/predict.py`](../src/churn_prediction/predict.py).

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

### Running with Docker Compose

The API is also built into the shared runtime image and orchestrated with PostgreSQL and the dashboard by `compose.yaml`. Train the model on the host first, then run `docker compose up --build -d`. The API is served at <http://localhost:8000> with `/health` and Swagger UI at `/docs`. See [`docs/docker.md`](docker.md) for prerequisites, smoke checks, port/credential overrides, and troubleshooting.

## Prediction persistence

Successful `/predict` and `/predict/batch` calls are persisted to PostgreSQL through `DATABASE_URL` (see [`docs/database.md`](database.md)). Each request writes one `prediction_requests` row plus one `prediction_history` row per scored customer, including probability, risk band, label, threshold, UTC timestamp, customer details, and raw features. The database is initialized during lifespan startup.

Persistence is best-effort so scoring stays available if PostgreSQL is down or `DATABASE_URL` is misconfigured: the API still starts, `/health` continues to report model health, prediction responses keep the same schema, and persistence errors are logged server-side. The default local URL is `postgresql+psycopg://churn:churn@localhost:5432/churn_prediction`; start a local server with `docker compose up -d postgres` if needed.

## Endpoints

| Method | Path | Purpose | Success | Errors |
| --- | --- | --- | --- | --- |
| `GET` | `/health` | Service and loaded-model health check | `200` with `status: "healthy"` | `503` with `status: "unhealthy"` when the model is unavailable |
| `POST` | `/predict` | Score one customer | `200` `PredictionResponse` | `422` validation, `500` prediction failure, `503` model unavailable |
| `POST` | `/predict/batch` | Score 1–1,000 customers in order | `200` `BatchPredictionResponse` | `422` validation, `500` prediction failure, `503` model unavailable |

### Health check

`GET /health`

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_path": "C:\\Users\\example\\customer-churn-prediction\\models\\churn_model.joblib",
  "model_type": "Pipeline(XGBClassifier)",
  "model_error": null,
  "decision_threshold": 0.5
}
```

When the artifact cannot be loaded, the response body has the same shape with `status: "unhealthy"`, `model_loaded: false`, `model_type: null`, a `model_error` message, and HTTP status `503`.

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
| `422` | `validation_error` | Invalid JSON, missing/extra fields, bad types, unknown categories, out-of-range values, empty/oversized batch |
| `500` | `prediction_failed` | The model raises during inference or returns malformed/out-of-range probabilities |
| `500` | `internal_server_error` | Unexpected unhandled server error (details are logged, not returned) |
| `503` | `model_unavailable` | Model artifact was not loaded at startup |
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
.\.venv\Scripts\python.exe -m pytest tests\test_predict.py tests\test_api.py
```

The tests cover model loading/prediction helpers, health checks, single and batch endpoint consistency, validation failures, missing-model degradation, structured `500` errors, unknown routes, `CHURN_MODEL_PATH` configuration, PostgreSQL persistence round trips, and graceful behavior when the database is unavailable, using temporary fitted pipelines and SQLite-backed stores rather than the committed repository state.
