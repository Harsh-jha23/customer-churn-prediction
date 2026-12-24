# Churn Intelligence — Streamlit Dashboard

The project includes a Streamlit dashboard in [`src/churn_prediction/dashboard.py`](../src/churn_prediction/dashboard.py) for exploring portfolio risk, scoring single customers or CSV batches, inspecting feature importance, and auditing prediction history.

The dashboard loads the same selected XGBoost pipeline (`models/churn_model.joblib`, or `CHURN_MODEL_PATH`) and reuses the existing cleaning, inference, and SHAP helpers in `churn_prediction.data`, `churn_prediction.predict`, and `churn_prediction.explain`. It does not retrain or modify the selected model.

## Running the dashboard

Train the model first so the artifact exists, then start Streamlit from the project root:

```powershell
# Windows (PowerShell)
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m streamlit run src/churn_prediction/dashboard.py
```

```bash
# macOS / Linux
PYTHONPATH=src .venv/bin/python -m streamlit run src/churn_prediction/dashboard.py
```

Streamlit serves the app at <http://localhost:8501>. To use another artifact:

```powershell
$env:CHURN_MODEL_PATH = "C:\path\to\model.joblib"
.\.venv\Scripts\python.exe -m streamlit run src/churn_prediction/dashboard.py
```

The visual theme is defined in [`.streamlit/config.toml`](../.streamlit/config.toml) (light surface palette, indigo accent, usage statistics disabled). If the raw dataset or model artifact is missing, the dashboard renders a setup screen with the required next steps instead of failing with a traceback.

### Running with Docker Compose

The dashboard is also built into the shared runtime image and orchestrated with PostgreSQL and the API by `compose.yaml`. Train the model and download the raw dataset on the host first, then run `docker compose up --build -d` and open <http://localhost:8501>. The compose service mounts `./models` and `./data` read-only into the container. See [`docs/docker.md`](docker.md) for full setup, smoke checks, configuration variables, and troubleshooting.

## Pages

| Page | What it shows |
| --- | --- |
| **Overview** | Portfolio KPIs (customers in view, actual churn rate, high/critical share, monthly revenue at risk), contract/internet/risk/tenure filters, Altair charts for risk distribution, churn rate by contract, risk mix by contract, and risk by tenure, plus the highest-risk customer table and filtered CSV export. |
| **Score customers** | Two tabs: a **Single customer** form that scores one profile with local SHAP drivers, and a **Batch upload** tab that downloads a 19-feature + optional `customerID` template, previews an uploaded CSV, scores up to 5,000 customers, and exports the scored results. |
| **Feature importance** | Grouped global SHAP importance from a deterministic 300-row sample of the held-out test set, a sortable importance table, interpretation notes, and the saved SHAP beeswarm figure when available. |
| **Prediction history** | PostgreSQL-backed audit trail with date, risk-band, source, and customer-ID filters; KPI cards; daily prediction volume chart; table and filtered CSV export; and a confirmation-gated clear action. Customer-ID search is literal and case-insensitive, so characters such as `+`, `.`, or `[` match as plain text. |

## Risk bands

Risk bands are a presentation aid layered on top of the raw model probability and do **not** change the binary prediction or decision threshold. The dashboard keeps the fixed `0.50` threshold for the churn/retain label:

| Risk band | Predicted churn probability |
| --- | --- |
| **Low** | `< 0.25` |
| **Moderate** | `0.25 – < 0.50` |
| **High** | `0.50 – < 0.75` |
| **Critical** | `>= 0.75` |

Probabilities and SHAP values are uncalibrated because the selected XGBoost pipeline was trained with `scale_pos_weight`. Use the dashboard for retention prioritization; threshold selection and probability calibration remain Phase 6 work.

## Prediction history

Every single-customer score and batch score is persisted to PostgreSQL using the `DATABASE_URL` connection configured for the API and dashboard. See [`docs/database.md`](database.md) for schema details, connection setup, and Docker Compose instructions.

The history page reads the `prediction_history` table (joined to `prediction_requests` metadata) with these columns:

`request_id`, `timestamp`, `customerID`, `source`, `churn_probability`, `churn_prediction`, `risk_category`, `churn_label`, `decision_threshold`, `contract`, `tenure`, `monthly_charges`, `total_charges`.

Each request is also stored in `prediction_requests` with the endpoint/mode, model name, record count, UTC timestamp, decision threshold, and raw request payload. Full per-customer features are stored as JSONB on each history row.

- Timestamps are recorded in UTC.
- Missing `customerID` values receive stable `row-N` identifiers based on row order.
- Batch uploads read `customerID` as text, inspect at most 5,001 rows to enforce the 5,000-customer dashboard limit, and store each customer row as a history record linked to one request.
- CSV template, portfolio, batch-result, and history exports escape spreadsheet formula prefixes by prefixing an apostrophe to string values beginning with `=`, `+`, `-`, `@`, tab, or carriage return; numeric negative values are not modified. This prevents CSV injection when files are opened in spreadsheet applications.
- The dashboard caches one `PredictionStore` per session. If PostgreSQL is unavailable, scoring still renders with a warning instead of discarding the result, and the history page shows the connection error.
- The history page can clear all stored history and request rows only after an explicit confirmation checkbox is checked.
- Passwords are masked in the database caption shown in the maintenance panel.

## Helper functions and tests

The dashboard separates pure helpers from Streamlit rendering so the core logic is testable without a running server:

- `classify_risk(probability)` validates numeric probabilities in `[0, 1]` and returns the risk band.
- `add_risk_columns(predictions)` adds `risk_category` to a prediction DataFrame.
- `PredictionStore` in [`src/churn_prediction/storage.py`](../src/churn_prediction/storage.py) initializes the tables and saves/loads/clears prediction requests and history in PostgreSQL.
- `_escape_csv_formula`, `_frame_to_csv_bytes`, and `_filter_history_by_customer` in `dashboard.py` are pure helpers covered by `tests/unit/test_dashboard_unit.py` for CSV formula escaping and literal history search.

Run the dashboard, dashboard-unit, and storage tests with:

```bash
pytest tests/test_dashboard.py tests/unit/test_dashboard_unit.py tests/test_storage.py
```

A local smoke check should start PostgreSQL (for example `docker compose up -d postgres`), start the dashboard against the real `models/churn_model.joblib` with `DATABASE_URL` set, verify the Overview page, score a single customer, upload and score a small batch, inspect feature importance and prediction history, and confirm new rows appear in `prediction_requests` and `prediction_history`.
