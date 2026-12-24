# Docker Compose Setup

The project ships a single runtime image (`Dockerfile`) that serves both the FastAPI backend and the Streamlit dashboard, orchestrated with PostgreSQL by [`compose.yaml`](../compose.yaml). The image contains application code, Streamlit theme config, and saved SHAP figures; datasets and model artifacts are mounted read-only from the host so they are never baked into the image or committed to Git.

## Services

| Service | Container | Host URL | Purpose |
| --- | --- | --- | --- |
| `postgres` | `churn-postgres` | `localhost:5432` | PostgreSQL 16 database for prediction requests, history, and outcomes |
| `api` | `churn-api` | <http://localhost:8000> | FastAPI backend (`/health`, `/ready`, `/predict`, `/predict/batch`, `/metrics`, `/monitoring/*`) |
| `dashboard` | `churn-dashboard` | <http://localhost:8501> | Streamlit **Churn Intelligence** dashboard |

- `api` and `dashboard` share the same `churn-prediction:local` image and start only after PostgreSQL passes its health check.
- Published ports bind to `127.0.0.1` by default (`POSTGRES_BIND_ADDRESS`, `API_BIND_ADDRESS`, `DASHBOARD_BIND_ADDRESS`) so the development stack is not exposed on the network unless you deliberately change the bind addresses behind a secure proxy.
- The `api` Compose health check calls `/ready`, which requires both the model to be loaded and PostgreSQL to answer a ping. The image's default `HEALTHCHECK` calls `/health` for liveness-only standalone runs and for the dashboard service, whose Compose health check uses Streamlit's `/_stcore/health`.
- `postgres` persists data in the named Docker volume `churn_postgres_data`.
- `./models` is mounted read-only at `/app/models` for both app containers.
- `./monitoring` is mounted read-only at `/app/monitoring` for the API so the optional drift reference profile is available inside the container.
- `./data` is mounted read-only at `/app/data` for the dashboard (the Overview and feature-importance pages need the cleaned raw dataset).
- `.env` files, datasets, model binaries, MLflow stores, and virtual environments are excluded by [`.dockerignore`](../.dockerignore).

## Prerequisites

1. **Docker Engine with Compose v2** (`docker compose version`).
2. **Raw dataset** at `data/raw/Telco-Customer-Churn.csv` for the dashboard. Follow the download and SHA-256 check in the [README](../README.md#dataset).
3. **Trained model** at `models/churn_model.joblib` for both the API and dashboard. Train it on the host once (after installing the requirements or using the existing `.venv`):

   ```powershell
   # Windows (PowerShell)
   $env:PYTHONPATH = "src"
   .\.venv\Scripts\python.exe -m churn_prediction.train
   ```

   ```bash
   # macOS / Linux
   PYTHONPATH=src .venv/bin/python -m churn_prediction.train
   ```

   The API and dashboard bind-mount `models/` and `data/`, so retraining or replacing the artifact does not require rebuilding the image; restart the app containers afterward.

4. **Optional configuration:** copy `.env.example` to `.env` and adjust credentials or host ports if the defaults conflict:

   ```powershell
   Copy-Item .env.example .env
   ```

   ```bash
   cp .env.example .env
   ```

   `.env` is git-ignored. Defaults are development-only (`churn` / `churn` / `churn_prediction`); change them before exposing the stack beyond your machine. If you change `POSTGRES_PASSWORD`, also update `DATABASE_URL` if you plan to run apps natively on the host. To protect scoring and monitoring endpoints, set a non-empty `CHURN_API_KEY` in `.env`; clients then send `X-API-Key: <key>` or `Authorization: Bearer <key>` on `/predict*`, `/monitoring/*`, and `/metrics`. `/health`, `/ready`, and `/docs` remain public for probes and interactive docs. This is a single shared secret without per-user roles or built-in rate limiting; use TLS and a gateway/reverse proxy when exposing the API beyond localhost.

## Start the stack

From the project root:

```bash
docker compose up --build -d
docker compose ps
```

The first build installs the Python requirements and can take several minutes. Wait for `postgres` to be healthy, then check the application logs:

```bash
docker compose logs -f api dashboard
```

Open:

- FastAPI Swagger UI: <http://localhost:8000/docs>
- API liveness: <http://localhost:8000/health>
- API readiness (model + PostgreSQL): <http://localhost:8000/ready>
- Prometheus metrics: <http://localhost:8000/metrics> (requires `CHURN_API_KEY` when configured)
- Monitoring JSON summary: <http://localhost:8000/monitoring/summary> (requires `CHURN_API_KEY` when configured)
- Streamlit dashboard: <http://localhost:8501>

The API emits structured JSON logs to stdout/stderr; follow them with `docker compose logs -f api`. Set `LOG_FORMAT=text` in `.env` for human-readable local logs. To enable drift gauges, generate the baseline on the host before starting or restarting the API:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m churn_prediction.monitoring build-reference `
    --input data/raw/Telco-Customer-Churn.csv `
    --output monitoring/reference_profile.json
```

If the profile is absent, the stack still runs and `/monitoring/summary` reports drift `status: "unavailable"`. See [`docs/monitoring.md`](monitoring.md) for metric definitions, outcome feedback, and a Prometheus scrape example.

### Smoke checks

```powershell
# Windows (PowerShell)
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/ready

$body = @{
    customerID = "A-001"
    gender = "Female"
    SeniorCitizen = 0
    Partner = "Yes"
    Dependents = "No"
    tenure = 12
    PhoneService = "Yes"
    MultipleLines = "No"
    InternetService = "DSL"
    OnlineSecurity = "Yes"
    OnlineBackup = "No"
    DeviceProtection = "Yes"
    TechSupport = "No"
    StreamingTV = "No"
    StreamingMovies = "No"
    Contract = "One year"
    PaperlessBilling = "Yes"
    PaymentMethod = "Mailed check"
    MonthlyCharges = 70.5
    TotalCharges = 845.0
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict `
    -ContentType "application/json" -Body $body
```

```bash
# macOS / Linux
curl http://localhost:8000/health
curl http://localhost:8000/ready
# If CHURN_API_KEY is set, add -H "X-API-Key: $CHURN_API_KEY" (or a Bearer token)
# to the /predict, /metrics, /monitoring/summary, and /monitoring/outcomes calls.
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

Then open the dashboard, score a single customer or upload a batch, and verify rows were persisted:

```bash
docker compose exec postgres psql -U churn -d churn_prediction \
  -c "SELECT source, count(*) FROM prediction_history GROUP BY source;"
```

Check monitoring and record an observed outcome for the scored customer:

```bash
curl http://localhost:8000/metrics
curl http://localhost:8000/monitoring/summary
curl -X POST http://localhost:8000/monitoring/outcomes \
  -H "Content-Type: application/json" \
  -d '{"outcomes":[{"customerID":"A-001","actual_churn":true}]}'
```

Or open **Prediction history** in the dashboard.

## Configuration variables

| Variable | Default | Used by |
| --- | --- | --- |
| `POSTGRES_DB` | `churn_prediction` | PostgreSQL and internal container `DATABASE_URL` |
| `POSTGRES_USER` | `churn` | PostgreSQL and internal container `DATABASE_URL` |
| `POSTGRES_PASSWORD` | `churn` | PostgreSQL and internal container `DATABASE_URL` |
| `POSTGRES_PORT` | `5432` | Host port mapped to PostgreSQL |
| `POSTGRES_BIND_ADDRESS` | `127.0.0.1` | Host interface PostgreSQL is published on; change only behind a secure proxy |
| `API_BIND_ADDRESS` | `127.0.0.1` | Host interface FastAPI is published on |
| `DASHBOARD_BIND_ADDRESS` | `127.0.0.1` | Host interface Streamlit is published on |
| `API_PORT` | `8000` | Host port mapped to FastAPI |
| `DASHBOARD_PORT` | `8501` | Host port mapped to Streamlit |
| `CHURN_API_KEY` | empty (disabled) | Optional shared API key protecting scoring, monitoring, and metrics routes via `X-API-Key` or Bearer auth |
| `DATABASE_URL` | `postgresql+psycopg://churn:churn@localhost:5432/churn_prediction` | Native host runs only; Compose constructs the service URL from `POSTGRES_*` |
| `CHURN_MODEL_PATH` | `models/churn_model.joblib` on host, `/app/models/churn_model.joblib` in containers | Model artifact location |
| `LOG_LEVEL` | `INFO` | API and dashboard log verbosity |
| `LOG_FORMAT` | `json` | `json` structured logs or `text` for local development |
| `CHURN_REFERENCE_PROFILE_PATH` | `monitoring/reference_profile.json` on host, `/app/monitoring/reference_profile.json` in the API container | Drift baseline JSON profile |
| `CHURN_MONITORING_WINDOW_SIZE` | `500` | Maximum recent feature rows kept for drift checks |

Avoid special URL characters in `POSTGRES_PASSWORD` unless you URL-encode them in a manual `DATABASE_URL`; the default Compose URL interpolates the password directly.

## Common commands

```bash
# Stop containers, preserving database data
docker compose down

# Stop and remove the PostgreSQL volume (destructive reset)
docker compose down -v

# Rebuild after changing code or requirements
docker compose up --build -d

# Restart app containers after retraining or replacing the model/dataset (bind-mounted)
docker compose restart api dashboard

# Follow logs
docker compose logs -f api dashboard postgres

# Run PostgreSQL only (for native host development)
docker compose up -d postgres
```

Run the test suite on the host (`pytest`); tests are intentionally excluded from the runtime image.

## Troubleshooting

- **`api` is unhealthy and `/ready` returns `503`:** check `/health` first. If `/health` also returns `503`, confirm `models/churn_model.joblib` exists on the host and is readable; the API container logs explain whether loading failed. If `/health` is `200` but `/ready` reports `prediction_store_available: false`, check PostgreSQL startup and connectivity. Train the model or fix the database, then run `docker compose restart api`.
- **Dashboard shows “Setup required”:** confirm both `data/raw/Telco-Customer-Churn.csv` and `models/churn_model.joblib` exist on the host. The dashboard mounts `./data` and `./models` read-only; restart `dashboard` after adding missing files.
- **Port already in use:** set `API_PORT`, `DASHBOARD_PORT`, or `POSTGRES_PORT` in `.env` and rerun `docker compose up -d`. Update `DATABASE_URL` for native host tools if you change `POSTGRES_PORT`.
- **PostgreSQL connection errors during startup:** `api` and `dashboard` wait for the PostgreSQL health check, but allow a few seconds on first initialization. Check `docker compose logs postgres`.
- **No history rows appear:** persistence is best-effort by design; if PostgreSQL is unavailable, predictions still succeed and a warning is logged. Check `docker compose logs api` and the dashboard history page connection message.
- **Drift status is `unavailable`:** generate `monitoring/reference_profile.json` on the host with the monitoring CLI and restart `api`. The container reads the bind-mounted `./monitoring` directory, and a missing profile never blocks scoring.
- **Outcome endpoint returns `503`:** PostgreSQL is not ready or `DATABASE_URL` is misconfigured; scoring still works, but outcome labels need a working database. Check the `/monitoring/summary` `model_performance.reason` field and PostgreSQL logs.
- **Scoring, metrics, or monitoring calls return `401`:** `CHURN_API_KEY` is set. Send `X-API-Key: <key>` or `Authorization: Bearer <key>`; health, readiness, and docs endpoints remain public. Update Prometheus scrape credentials and any scripts that call protected routes.
- **Changes to `.streamlit/config.toml` or `docs/figures` not visible:** those files are baked into the image, so rebuild with `docker compose up --build -d`.
- **Joblib model trust boundary:** the API loads `models/churn_model.joblib` with joblib, which can execute arbitrary Python code during deserialization. Only mount artifacts produced by the trusted training pipeline and keep the host `models/` directory writable only by trusted users; the container mount is read-only.
