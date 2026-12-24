# Production Monitoring

The project instruments the FastAPI prediction service with structured logging,
Prometheus metrics, a JSON monitoring snapshot, Population Stability Index (PSI)
data drift checks, and outcome-based model performance metrics. The selected
XGBoost pipeline, fixed `0.5` decision threshold, PostgreSQL persistence, and
Streamlit dashboard behavior are unchanged.

Implementation lives in:

- [`src/churn_prediction/logging_config.py`](../src/churn_prediction/logging_config.py) — stdlib JSON/text logging configuration and stable `event` fields.
- [`src/churn_prediction/monitoring.py`](../src/churn_prediction/monitoring.py) — dependency-free metrics registry, PSI drift profiling, performance summaries, `MonitoringService`, and the reference-profile CLI.
- [`src/churn_prediction/storage.py`](../src/churn_prediction/storage.py) — `prediction_outcomes` persistence and recent-feature queries.
- [`src/churn_prediction/api.py`](../src/churn_prediction/api.py) — instrumentation middleware, monitoring endpoints, outcome feedback, and request-scoped logging.

## Architecture

```text
Client request (optional X-Request-ID)
        │
        ▼
FastAPI observability middleware ──► HTTP counters/histogram + JSON access log
        │
        ├── /predict, /predict/batch
        │      ├── inference timing ──► latency histogram, request/row counters
        │      ├── validation/model/persistence errors ──► error counters + logs
        │      ├── recent feature window ──► PSI drift against reference profile
        │      └── PostgreSQL prediction_requests / prediction_history
        │
        └── /monitoring/outcomes
               └── prediction_outcomes ──► precision/recall/F1/ROC-AUC/PR-AUC/Brier

GET /metrics              ──► Prometheus text exposition (0.0.4)
GET /monitoring/summary   ──► JSON snapshot for dashboards and diagnostics
```

Metrics are process-local and reset on API restart. Prediction history, recent
feature rows, and observed outcome labels persist in PostgreSQL, so drift checks
and performance snapshots recover from the database after a restart.

## Structured logging

`configure_logging()` configures a single handler on the root logger (preserving
third-party/test handlers) and emits one JSON object per line by default. Set:

| Variable | Default | Values |
| --- | --- | --- |
| `LOG_LEVEL` | `INFO` | Standard logging level name or integer (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |
| `LOG_FORMAT` | `json` | `json` for production log shipping or `text` for local development |

Every application event includes standard fields (`timestamp`, `level`,
`logger`, `message`) plus a stable `event` field and event-specific context. For
example, a successful prediction log line contains:

```json
{"timestamp":"2026-12-22T16:05:00.072544Z","level":"INFO","logger":"churn_prediction.api","message":"Scored customer records.","event":"prediction_completed","request_id":"11111111-1111-4111-8111-111111111111","endpoint":"/predict","mode":"single","row_count":1,"latency_ms":15.709,"status":"ok"}
```

The API accepts an optional valid UUID `X-Request-ID` header, generates one when
missing or invalid, returns it on every response (including `401` authentication
failures and error-handler responses), and includes it in structured logs so
access logs, prediction logs, persistence warnings, and outcome logs can be
correlated. Main events include `api_started`, `api_stopped`, `model_loaded`,
`model_load_failed`, `prediction_store_ready`, `prediction_store_unavailable`,
`api_authentication_disabled`, `authentication_failed`,
`prediction_persistence_skipped`, `prediction_completed`, `prediction_failed`,
`prediction_persistence_failed`, `request_validation_failed`, `http_request`,
`outcomes_recorded`, `outcome_validation_failed`, `outcome_match_failed`, and
`unhandled_api_error`. Exceptions include a structured `exception` object with
`type`, `message`, and `traceback`.

## Prometheus metrics

`GET /metrics` returns `text/plain; version=0.0.4; charset=utf-8`.

| Metric | Type | Labels | Meaning |
| --- | --- | --- | --- |
| `churn_prediction_requests_total` | counter | `endpoint`, `mode` | Successful prediction requests |
| `churn_prediction_rows_total` | counter | `endpoint`, `mode` | Customer rows scored |
| `churn_prediction_latency_seconds` | histogram | `endpoint`, `mode` | Model inference latency (`_bucket`, `_sum`, `_count`) |
| `churn_prediction_errors_total` | counter | `endpoint`, `error_type` | Prediction, validation, model, persistence, and unhandled errors |
| `churn_prediction_outcomes_total` | counter | — | Observed outcomes successfully recorded |
| `churn_http_requests_total` | counter | `method`, `path`, `status` | All HTTP requests by normalized FastAPI route |
| `churn_http_request_duration_seconds` | histogram | `method`, `path`, `status` | End-to-end HTTP request duration |
| `churn_prediction_data_drift_max_psi` | gauge | — | Maximum PSI across monitored features in the recent window |
| `churn_prediction_data_drift_detected` | gauge | — | `1` when any feature exceeds the warning threshold, else `0` |
| `churn_prediction_data_drift_samples` | gauge | — | Recent feature rows evaluated for drift |
| `churn_prediction_data_drift_psi` | gauge | `feature` | Per-feature PSI in the recent window |
| `churn_prediction_model_performance` | gauge | `metric` | Outcome-based production metrics (`roc_auc`, `average_precision`, `precision`, `recall`, `f1`, `accuracy`, `brier_score`, positive rates) |
| `churn_prediction_model_labeled_samples` | gauge | — | Number of labeled outcomes used for performance metrics |

Latency buckets are `0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10`
seconds plus `+Inf`. Drift and performance gauges are emitted only when their
snapshots have data (`stable`/`warning`/`critical` for drift; `ok` for
performance).

Example scrape configuration:

```yaml
scrape_configs:
  - job_name: churn-prediction-api
    metrics_path: /metrics
    static_configs:
      - targets: ["api:8000"]   # or localhost:8000 for native runs
    # Include only when CHURN_API_KEY is set:
    authorization:
      type: Bearer
      credentials_file: /etc/prometheus/churn_api_key
```

When `CHURN_API_KEY` is configured, `/metrics`, `/monitoring/summary`, and
`/monitoring/outcomes` require `X-API-Key` or `Authorization: Bearer` just like
the prediction routes; `/health` and `/ready` remain public.

`GET /monitoring/summary` returns the same signals as JSON:

```json
{
  "generated_at": "2026-12-22T16:05:00Z",
  "traffic": {
    "prediction_requests": 2.0,
    "scored_rows": 3.0,
    "outcomes_recorded": 4.0,
    "by_endpoint_mode": [
      {"endpoint": "/predict", "mode": "single", "requests": 1.0, "rows": 1.0},
      {"endpoint": "/predict/batch", "mode": "batch", "requests": 1.0, "rows": 2.0}
    ]
  },
  "latency": {"count": 2, "average": 0.018, "p50": 0.025, "p95": 0.1, "p99": 0.1, "buckets": []},
  "errors": {"total": 1.0, "by_type": {"validation_error": 1.0}, "by_endpoint": {"/predict": 1.0}},
  "http": {"requests_total": 8.0, "by_status": {"200": 6.0, "422": 1.0}, "latency": {}},
  "data_drift": {"status": "stable", "drifted": false, "max_psi": 0.0, "sample_size": 3, "features": []},
  "model_performance": {"status": "ok", "labeled_count": 3, "accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0, "roc_auc": 1.0, "average_precision": 1.0, "brier_score": 0.1}
}
```

Latency quantiles are bucket-based estimates from the histogram boundaries;
`buckets` and `features` are abbreviated above.

## Data drift detection

The drift baseline is a JSON profile built from a reference dataset. Each
numeric feature stores summary statistics and ten quantile-derived bins with
expected proportions; each categorical feature stores expected category
proportions. Recent scoring inputs are captured in a bounded in-memory window
(default 500 rows, `CHURN_MONITORING_WINDOW_SIZE`) and, when the window is empty,
loaded from the most recent `prediction_history.customer_features` rows.

Build or refresh the baseline from the raw dataset:

```powershell
# Windows (PowerShell)
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m churn_prediction.monitoring build-reference `
    --input data/raw/Telco-Customer-Churn.csv `
    --output monitoring/reference_profile.json
```

```bash
# macOS / Linux
PYTHONPATH=src .venv/bin/python -m churn_prediction.monitoring build-reference \
    --input data/raw/Telco-Customer-Churn.csv \
    --output monitoring/reference_profile.json
```

The command prints `{"output": "...", "rows": 7043, "features": 19}` and
creates parent directories. `monitoring/reference_profile.json` is git-ignored;
do not commit dataset-derived baselines.

| Variable | Default | Purpose |
| --- | --- | --- |
| `CHURN_REFERENCE_PROFILE_PATH` | `monitoring/reference_profile.json` | Reference profile path; relative paths resolve from the project root |
| `CHURN_MONITORING_WINDOW_SIZE` | `500` | Maximum recent feature rows kept for drift evaluation |

PSI is computed per feature with a small epsilon smoothing constant
(`1e-6`) and normalized expected/actual bin or category proportions:

```text
PSI = Σ (actual_i − expected_i) × ln(actual_i / expected_i)
```

Status thresholds are fixed in `config.py` and may be overridden through
`MonitoringService` constructor arguments. Thresholds must be finite, with a
non-negative warning threshold strictly below the critical threshold; invalid
values raise `ValueError` at construction time:

- `< 0.1` — `stable`
- `>= 0.1` and `< 0.25` — `warning`
- `>= 0.25` — `critical`

The overall status is `insufficient_data` when no feature can be evaluated,
`critical` if any evaluable feature is critical, `warning` if any is warning,
otherwise `stable`. Numeric features with no finite current values are reported
as `insufficient_data` individually; unseen categories are listed in
`unseen_categories`.

Graceful degradation is intentional: if the reference profile is missing,
invalid, or the dataset/feature window is unavailable, scoring continues and
`/monitoring/summary` reports `data_drift.status: "unavailable"` or
`"insufficient_data"` with a `reason`. This lets CI and fresh deployments run
without the git-ignored dataset. Missing-feature drift tests can use the
`reference_profile` fixture in `tests/conftest.py`.

## Model performance from outcomes

Model performance requires observed churn labels because the raw dataset target
is not available at prediction time. Record labels with `POST
/monitoring/outcomes`:

```bash
curl -X POST http://localhost:8000/monitoring/outcomes \
  -H "Content-Type: application/json" \
  -d '{
    "outcomes": [
      {"customerID": "A-001", "actual_churn": true},
      {
        "customerID": "A-002",
        "actual_churn": false,
        "request_id": "11111111-1111-4111-8111-111111111111",
        "observed_at": "2026-01-05T00:00:00Z"
      }
    ]
  }'
```

Response (`201 Created`):

```json
{"recorded": 2}
```

Each outcome matches a stored prediction by `customerID` and, when supplied,
`request_id` (the UUID from `X-Request-ID` or the stored request). Without
`request_id`, the latest stored prediction for that customer is used. Outcomes
are written to `prediction_outcomes` (see
[`docs/database.md`](database.md)); recording the same prediction again updates
`actual_churn` and `observed_at` instead of duplicating the row. Invalid labels
or payloads return `422`, unmatched customers/requests return `404`, and a
missing database returns `503`. Duplicate `(customerID, request_id)` entries in
one batch and multiple entries that resolve to the same prediction row are
rejected with `422` before any rows are written. Matching and persistence are
atomic for the request, and candidate histories/request metadata are loaded in
grouped queries rather than one query per outcome.

Performance metrics computed from labeled outcomes (`status: "ok"`):

- `precision`, `recall`, `f1`, `accuracy` at the stored `0.5` decision threshold.
- `roc_auc` and `average_precision` (PR-AUC) when both churn classes are present;
  otherwise `null`.
- `brier_score` (`mean((probability − actual)^2)`), `actual_positive_rate`,
  `predicted_positive_rate`, and `mean_predicted_probability`.
- `labeled_count`, `observed_at_min`, `observed_at_max`, and `calculated_at`.

With no labels, `model_performance.status` is `"insufficient_data"` and a
`reason` is included.

## Configuration and deployment

- Native runs use `.env.example` values as a template; `.env` stays git-ignored.
- Docker Compose passes `LOG_LEVEL`, `LOG_FORMAT`, `CHURN_REFERENCE_PROFILE_PATH`,
  `CHURN_MONITORING_WINDOW_SIZE`, and `CHURN_API_KEY` to the API service and
  bind-mounts `./monitoring` read-only at `/app/monitoring` (see
  [`docs/docker.md`](docker.md)). Compose publishes ports on `127.0.0.1` by
  default and uses `GET /ready` as the API readiness health check.
- When set, `CHURN_API_KEY` protects scoring, monitoring, and metrics endpoints;
  pass `-H "X-API-Key: $CHURN_API_KEY"` (or a Bearer token) in outcome and
  metrics examples and configure Prometheus with matching credentials.
- `GET /health` reports model liveness; `GET /ready` additionally pings the
  prediction store and returns `503` when PostgreSQL is unreachable.
- `python -m churn_prediction.monitoring` is the only monitoring CLI; no extra
  runtime dependencies are required.

## Limitations

- Metrics and the in-memory recent-feature window are per process. Running
  multiple Uvicorn workers or replicas yields separate registries; scrape each
  process or add a Prometheus multiprocess/central metrics backend before
  horizontal scaling.
- PSI is a univariate distribution check. It does not detect multivariate or
  label-context drift, and quantile bins are computed from the reference data.
- Outcome matching assumes customer identifiers are stable and predictions are
  stored before labels arrive. Late labels for older predictions require an
  explicit `request_id` because the latest prediction is selected by default.
- Model performance metrics reflect the labeled subset only and can be biased
  if outcomes are observed selectively. Probabilities remain uncalibrated, so
  Brier score should be interpreted with that caveat.
- Monitoring does not ship alert rules, dashboards, or log shipping
  configuration; connect Prometheus/Alertmanager and your log aggregator to
  `/metrics` and stdout/stderr logs.
- Authentication is an optional single shared `CHURN_API_KEY` without user
  roles, token expiry, or rate limiting. Without a configured key, scoring and
  monitoring endpoints are unauthenticated and startup logs a warning.

## Tests

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest tests\unit\test_monitoring_unit.py `
    tests\unit\test_logging_unit.py tests\integration\test_monitoring_integration.py -ra
```

Unit tests cover metrics registry behavior and Prometheus escaping, drift
profile creation/loading and PSI thresholds, threshold validation, outcome
performance metrics (including strict boolean validation), environment
resolvers, the reference-profile CLI, and service fallbacks. Integration tests
cover `/metrics`, `/monitoring/summary`, `/monitoring/outcomes` success, 401,
404, 422, and 503 flows, duplicate outcome rejection, upserts, request IDs,
API-key auth, structured logs, and persisted SQLite outcomes; PostgreSQL tests
also verify the `prediction_outcomes` table and cascade deletion when
`CHURN_TEST_POSTGRES_URL` is configured.
