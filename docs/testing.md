# Testing and CI

The project uses `pytest` for both classic regression tests and new pytest-native unit/integration suites. GitHub Actions runs lint, tests, live-server checks, PostgreSQL integration tests, and a Docker build on every push and pull request.

## Test layout

| Path | Purpose |
| --- | --- |
| `tests/unit/` | Fast pytest-native unit tests for storage helpers, URL/DDL/pool configuration, inference, features, evaluation helpers, API schemas/helpers, dashboard CSV escaping and history filtering, structured logging, and monitoring (metrics registry, drift/PSI, performance summaries, CLI) |
| `tests/integration/` | End-to-end tests for FastAPI + SQLite persistence, API authentication, readiness, request-ID error handling, monitoring endpoints and outcome feedback, dashboard scoring/storage flows, live Uvicorn and Streamlit startup, and optional live PostgreSQL persistence |
| `tests/test_*.py` | Existing module-level regression tests covering data, EDA, features, training, SHAP, MLflow, inference, API, dashboard, storage, and project structure |
| `tests/conftest.py` | Shared fixtures: a temporary fitted pipeline/artifact, a reference drift profile, and an isolated SQLite `PredictionStore` |
| `tests/helpers.py` | Synthetic Telco customer payload and frame factories |

### Markers

`pyproject.toml` registers three strict pytest markers:

- `unit` — fast, isolated tests in `tests/unit/`.
- `integration` — tests spanning multiple modules or starting real servers in `tests/integration/`.
- `postgres` — PostgreSQL integration tests that require `CHURN_TEST_POSTGRES_URL`.

## Local commands

Run everything from the project root with the virtual environment active:

```powershell
# Windows (PowerShell)
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest
```

```bash
# macOS / Linux
PYTHONPATH=src .venv/bin/python -m pytest
```

Focused runs:

```powershell
# New pytest unit tests only
.\.venv\Scripts\python.exe -m pytest tests\unit -q

# Monitoring and logging unit + integration tests
.\.venv\Scripts\python.exe -m pytest tests\unit\test_monitoring_unit.py tests\unit\test_logging_unit.py `
    tests\integration\test_monitoring_integration.py -ra

# API security, readiness, dashboard helpers, storage, and monitoring flows
.\.venv\Scripts\python.exe -m pytest tests\unit\test_dashboard_unit.py tests\unit\test_storage_unit.py `
    tests\integration\test_api_security_integration.py tests\integration\test_monitoring_integration.py -ra

# Existing suite plus unit tests (excludes integration markers)
.\.venv\Scripts\python.exe -m pytest -m "not integration" -q

# Integration tests (PostgreSQL tests skip unless CHURN_TEST_POSTGRES_URL is set)
.\.venv\Scripts\python.exe -m pytest -m "integration" -ra
```

Lint and formatting checks:

```powershell
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m ruff format --check src tests
```

### PostgreSQL integration tests

`tests/integration/test_postgres_integration.py` verifies real PostgreSQL table creation (including `prediction_outcomes`), JSONB/UUID persistence, request/history/outcome round trips, outcome matching and upserts, recent-feature loading, cascade deletion, and API persistence/outcome feedback. The tests clear the `prediction_outcomes`, `prediction_history`, and `prediction_requests` tables, so always point them at a dedicated test database — never a production or shared development database.

Start a disposable PostgreSQL database (for example with the repository's Compose service) and set `CHURN_TEST_POSTGRES_URL`:

```powershell
docker compose up -d postgres
$env:CHURN_TEST_POSTGRES_URL = "postgresql+psycopg://churn:churn@localhost:5432/churn_prediction"
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest -m "integration and postgres" -ra
```

```bash
docker compose up -d postgres
export CHURN_TEST_POSTGRES_URL="postgresql+psycopg://churn:churn@localhost:5432/churn_prediction"
export PYTHONPATH=src
.venv/bin/python -m pytest -m "integration and postgres" -ra
```

Use a separate database name (for example `churn_test`) if the Compose database contains data you want to keep.

## GitHub Actions workflows

Both workflows trigger on every `push`, every `pull_request`, and manual `workflow_dispatch`.

### `.github/workflows/tests.yml`

- **Lint and format** — installs Ruff and runs `ruff check src tests` plus `ruff format --check src tests`.
- **Unit tests** — installs `requirements-dev.txt` (which includes runtime `requirements.txt` plus pytest, httpx, Ruff, and notebook dependencies) on Python 3.12 and runs `pytest -m "not integration" -ra`, covering the existing regression suite and the new pytest unit suite.
- **Integration tests** — starts a PostgreSQL 16 service container, sets `CHURN_TEST_POSTGRES_URL` to a dedicated `churn_test` database, installs `requirements-dev.txt`, and runs `pytest -m "integration" -ra`. This includes real PostgreSQL persistence/outcomes, API + SQLite scoring/auth/readiness/monitoring flows, and live Uvicorn/Streamlit server startup tests.

### `.github/workflows/docker.yml`

- Validates `compose.yaml` with `docker compose config --quiet`.
- Builds the shared FastAPI/Streamlit runtime image from `Dockerfile` (runtime image installs only `requirements.txt`).
- Imports `churn_prediction.api`, `churn_prediction.dashboard`, `churn_prediction.logging_config`, `churn_prediction.monitoring`, and `churn_prediction.storage` inside the built image as a startup smoke check.
- Starts the API container and verifies runtime behavior by polling `/health` until it returns the expected `503` unhealthy response (no model artifact is baked into CI images), confirming the service starts and degrades cleanly without exposing model paths.

New unit and integration tests use pytest fixtures, parametrization, markers (`unit`, `integration`, `postgres`), and temporary SQLite stores or synthetic models. Datasets, trained model artifacts, generated drift reference profiles, `.env` files, and MLflow stores are not committed or baked into CI images; tests use synthetic customers, in-memory reference profiles, and temporary models/databases. Monitoring details are in [`docs/monitoring.md`](monitoring.md).
