# Monitoring Baselines

This directory holds the optional JSON baseline used for production data drift
monitoring. The generated `reference_profile.json` is git-ignored because it is
derived from the IBM Telco Customer Churn dataset; rebuild it whenever the
baseline population changes.

From the project root (after downloading `data/raw/Telco-Customer-Churn.csv`):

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

Set `CHURN_REFERENCE_PROFILE_PATH` to use another path (relative paths resolve
from the project root). If the profile is missing, the API still runs and
`GET /monitoring/summary` reports `data_drift.status: "unavailable"`. When
`CHURN_API_KEY` is configured, `/metrics` and `/monitoring/*` require that key
via `X-API-Key` or Bearer authentication. Docker Compose bind-mounts
`./monitoring` read-only at `/app/monitoring`, so generating the profile on the
host makes it available to the API container on restart.

See [`docs/monitoring.md`](../docs/monitoring.md) for the drift methodology,
thresholds, metrics, outcome feedback, and Prometheus scrape example.
