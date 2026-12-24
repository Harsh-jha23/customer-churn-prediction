# PostgreSQL Prediction Persistence

Churn prediction requests, customer features, churn probabilities, risk bands, timestamps, prediction history, and observed outcome labels are persisted in PostgreSQL through [`src/churn_prediction/storage.py`](../src/churn_prediction/storage.py). Both the FastAPI backend and the Streamlit dashboard write through the same SQLAlchemy repository, so every audit row is linked to its originating request. Outcome labels written by `POST /monitoring/outcomes` power model performance monitoring (see [`docs/monitoring.md`](monitoring.md)).

The selected XGBoost pipeline is unchanged: persistence records the existing uncalibrated probability, fixed `0.5` decision threshold, `Yes`/`No` churn label, and presentation-only risk band (`Low < 0.25`, `Moderate 0.25–<0.50`, `High 0.50–<0.75`, `Critical >= 0.75`).

## Configuration

Set a SQLAlchemy connection URL in the `DATABASE_URL` environment variable:

```powershell
# Windows (PowerShell)
$env:DATABASE_URL = "postgresql+psycopg://churn:churn@localhost:5432/churn_prediction"
$env:PYTHONPATH = "src"
```

```bash
# macOS / Linux
export DATABASE_URL="postgresql+psycopg://churn:churn@localhost:5432/churn_prediction"
export PYTHONPATH=src
```

- The default local development URL is `postgresql+psycopg://churn:churn@localhost:5432/churn_prediction`.
- Bare `postgres://` and `postgresql://` URLs are upgraded automatically to the psycopg 3 driver (`postgresql+psycopg://`).
- PostgreSQL engines use `pool_pre_ping=True`, a 5-second connection timeout, `pool_size=5`, `max_overflow=10`, and `pool_recycle=1800` seconds. SQLite test engines use `check_same_thread=False` and `pool_pre_ping=True`.
- Use [`.env.example`](../.env.example) as a template. `.env` files and credentials are git-ignored; never commit real connection strings or passwords.
- Production URLs should include TLS/SSL parameters supported by psycopg (for example `?sslmode=require`) and use a dedicated least-privilege database role.
- Docker Compose publishes PostgreSQL on `127.0.0.1` by default via `POSTGRES_BIND_ADDRESS`; credentials are development-only defaults and should be changed before sharing a host.

## Starting PostgreSQL locally

The full containerized stack is described in [`docs/docker.md`](docker.md): `docker compose up --build -d` starts PostgreSQL, the FastAPI API on port `8000`, and the Streamlit dashboard on port `8501`. To run only the database for native host development:

```powershell
docker compose up -d postgres
docker compose ps
```

The service exposes PostgreSQL on `localhost:5432` with database, user, and password `churn_prediction`, `churn`, and `churn` by default. Override these with `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, or `POSTGRES_PORT` and update `DATABASE_URL` to match. Data is stored in the Docker volume `churn_postgres_data`; no database files are written into the repository.

If you use an existing PostgreSQL server instead, create a database and role and point `DATABASE_URL` at it. Tables are created automatically with SQLAlchemy `create_all` when the API starts or the dashboard first opens the prediction store, so no manual migration is required for a fresh database. Drop the old local CSV audit file (`data/processed/prediction_history.csv`, git-ignored) whenever you like; it is no longer read or written.

## Schema

Three tables are created in the configured database:

### `prediction_requests`

One row per API or dashboard scoring request. Request metadata is stored once and fanned out to customer history rows.

| Column | Type | Purpose |
| --- | --- | --- |
| `request_id` | `uuid` (primary key) | Request identifier shared by all history rows from the same call |
| `created_at` | `timestamptz`, indexed | UTC timestamp of the request |
| `source` | `varchar(64)` | Origin label, for example `API`, `Single customer`, or `Batch upload` |
| `mode` | `varchar(16)` | `single` or `batch` |
| `endpoint` | `varchar(128)` | API route (`/predict`, `/predict/batch`) or dashboard flow (`dashboard:single`, `dashboard:batch`) |
| `model_name` | `varchar(128)` | Pipeline label used for scoring, for example `Pipeline(XGBClassifier)` from the API or the dashboard model label; filesystem paths are not persisted |
| `decision_threshold` | `double` | Decision threshold applied to the label (`0.5`) |
| `record_count` | `integer` | Number of customer history rows in the request |
| `request_payload` | `jsonb` | Serialized request input, or customer details when no explicit payload was supplied |

### `prediction_history`

One row per scored customer. `id` is a bigint primary key; `request_id` references `prediction_requests.request_id` with `ON DELETE CASCADE`.

| Column | Type | Purpose |
| --- | --- | --- |
| `id` | `bigint` (primary key) | History row identifier |
| `request_id` | `uuid` (foreign key, indexed) | Parent request |
| `created_at` | `timestamptz`, indexed | UTC prediction timestamp |
| `customer_id` | `varchar(128)`, indexed | `customerID`, or generated `row-N` when absent |
| `source` | `varchar(64)` | Origin label copied from the request |
| `churn_probability` | `double` | Predicted class-1 probability (uncalibrated) |
| `churn_prediction` | `boolean` | Binary prediction (`probability >= 0.5`) |
| `churn_label` | `varchar(3)` | `Yes` or `No` |
| `risk_category` | `varchar(16)`, indexed | `Low`, `Moderate`, `High`, or `Critical` |
| `decision_threshold` | `double` | Decision threshold applied to the label |
| `contract` | `varchar(64)` | Denormalized customer contract for quick filtering |
| `tenure` | `integer` | Denormalized customer tenure |
| `monthly_charges` | `double` | Denormalized monthly charges |
| `total_charges` | `double` | Denormalized total charges |
| `customer_features` | `jsonb` | Full raw feature payload for the customer row |

### `prediction_outcomes`

One row per labeled prediction, created by `POST /monitoring/outcomes` or `PredictionStore.record_outcomes()`. `id` is a bigint primary key; `history_id` references `prediction_history.id` with `ON DELETE CASCADE` and is unique so re-recording updates the existing label instead of duplicating it. `request_id` also references `prediction_requests.request_id` with `ON DELETE CASCADE`.

| Column | Type | Purpose |
| --- | --- | --- |
| `id` | `bigint` (primary key) | Outcome row identifier |
| `history_id` | `bigint` (foreign key, unique, indexed) | Matched `prediction_history` row |
| `request_id` | `uuid` (foreign key, indexed) | Originating scoring request |
| `customer_id` | `varchar(128)`, indexed | Customer identifier matched by `customerID` |
| `model_name` | `varchar(128)` | Pipeline label copied from the originating scoring request |
| `predicted_probability` | `double` | Stored predicted churn probability |
| `predicted_churn` | `boolean` | Stored binary prediction (`probability >= 0.5`) |
| `decision_threshold` | `double` | Threshold applied to the stored prediction |
| `actual_churn` | `boolean` | Observed churn label (`true` = churned) |
| `predicted_at` | `timestamptz` | UTC prediction timestamp copied from history |
| `observed_at` | `timestamptz`, indexed | UTC time the outcome was observed |

Outcome matching selects the stored prediction by `customerID`, optionally constrained by `request_id`, and otherwise uses the latest prediction (`created_at DESC, id DESC`). Candidates and request model names are loaded in grouped queries instead of one query per outcome. An unmatched customer/request raises `OutcomeLookupError` (mapped to API `404`). Batches containing duplicate `(customerID, request_id)` entries or multiple entries that resolve to the same stored prediction are rejected with `ValueError` before any rows are written, and the API maps that to `422`. Matching plus persistence happen in one transaction. The unique `history_id` enforces an upsert: recording the same prediction again updates `actual_churn` and `observed_at`. `PredictionStore.clear_history()` deletes outcomes first, then history and requests.

SQLAlchemy uses `JSONB` and native `UUID` on PostgreSQL; SQLite uses JSON text and a SQLite-compatible integer primary key so the repository has a fast, isolated test harness.

## Integration behavior

- **FastAPI:** `create_app()` initializes a `PredictionStore` during lifespan startup. Successful `/predict` calls persist one request with one history row; `/predict/batch` calls persist one request with one history row per customer, preserving request order and `customerID` values. `POST /monitoring/outcomes` records labels in `prediction_outcomes`, and monitoring reads recent history features and outcomes from the same store. If the store is unavailable, scoring still succeeds but outcome recording returns `503`, `/ready` returns `503`, and monitoring performance is reported as `unavailable`.
- **Streamlit dashboard:** Single-customer and batch CSV scores are saved to the same tables. The **Prediction history** page filters, charts, exports, and clears rows from PostgreSQL (clearing also removes linked outcomes).
- **Graceful degradation:** If PostgreSQL is unreachable or `DATABASE_URL` is invalid, the API still starts, `/health` stays focused on model liveness (with `prediction_store_available: false`), `/ready` reports `503`, and predictions still return normally. Persistence failures are logged and surfaced as a dashboard warning instead of discarding a score. API prediction responses keep their existing schema.
- **Password masking:** The dashboard maintenance panel prints the connection URL with the password redacted via `engine.url.render_as_string(hide_password=True)`.

## Example repository usage

```python
import pandas as pd
from churn_prediction.predict import load_model, predict_churn
from churn_prediction.storage import PredictionStore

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

predictions = predict_churn(model, customers)
store = PredictionStore()  # uses DATABASE_URL
saved = store.save_predictions(
    predictions,
    source="script",
    customer_details=customers,
    mode="single",
    endpoint="manual",
)
print(saved.request_id)
print(store.load_history().head())
print(store.load_requests().head())
store.close()
```

Useful queries once data is stored:

```sql
-- Latest predictions with risk band and probability
SELECT created_at, customer_id, churn_probability, risk_category, churn_label, source
FROM prediction_history
ORDER BY created_at DESC
LIMIT 20;

-- Request volume and average risk by endpoint
SELECT r.endpoint, count(DISTINCT r.request_id) AS requests,
       round(avg(h.churn_probability)::numeric, 4) AS mean_probability
FROM prediction_requests r
JOIN prediction_history h USING (request_id)
GROUP BY r.endpoint;

-- Outcome labels joined back to stored probabilities
SELECT o.observed_at, o.customer_id, o.actual_churn,
       o.predicted_churn, o.predicted_probability, o.model_name
FROM prediction_outcomes o
ORDER BY o.observed_at DESC
LIMIT 20;
```

## Tests

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest tests\unit\test_storage_unit.py tests\integration -ra
```

Storage tests exercise configuration parsing (including psycopg URL normalization, PostgreSQL engine creation, pool settings, and timeouts), request/history/outcome round trips, outcome matching by customer or request ID with upserts, duplicate outcome rejection, `load_recent_features`, `customer_features` JSON persistence, clearing history with cascading request/outcome deletion, and wrapped database errors. Most tests use temporary SQLite databases so they run without a PostgreSQL server. When `CHURN_TEST_POSTGRES_URL` points at a dedicated PostgreSQL test database, `tests/integration/test_postgres_integration.py` also verifies real PostgreSQL table creation (including `prediction_outcomes`), UUID/JSONB persistence, outcome recording, API persistence/outcome feedback, and `ON DELETE CASCADE` behavior. GitHub Actions runs these integration tests against a PostgreSQL 16 service container on every push; see [`docs/testing.md`](testing.md).
