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

## Pages

| Page | What it shows |
| --- | --- |
| **Overview** | Portfolio KPIs (customers in view, actual churn rate, high/critical share, monthly revenue at risk), contract/internet/risk/tenure filters, Altair charts for risk distribution, churn rate by contract, risk mix by contract, and risk by tenure, plus the highest-risk customer table and filtered CSV export. |
| **Score customers** | Two tabs: a **Single customer** form that scores one profile with local SHAP drivers, and a **Batch upload** tab that downloads a 19-feature + optional `customerID` template, previews an uploaded CSV, scores up to 5,000 customers, and exports the scored results. |
| **Feature importance** | Grouped global SHAP importance from a deterministic 300-row sample of the held-out test set, a sortable importance table, interpretation notes, and the saved SHAP beeswarm figure when available. |
| **Prediction history** | Local audit trail with date, risk-band, source, and customer-ID filters; KPI cards; daily prediction volume chart; table and filtered CSV export; and a confirmation-gated clear action. |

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

Every single-customer score and batch score is appended to:

```text
data/processed/prediction_history.csv
```

The file is local, git-ignored, and created on the first prediction. History columns are:

`timestamp`, `customerID`, `source`, `churn_probability`, `risk_category`, `churn_label`, `decision_threshold`, `contract`, `tenure`, `monthly_charges`, `total_charges`.

- Timestamps are recorded in UTC.
- Missing `customerID` values receive stable `row-N` identifiers based on row order.
- Batch uploads store each customer row as a history record.
- If writing history fails (for example due to filesystem permissions), the prediction result is still displayed with a warning instead of being discarded.
- The history page can clear the local file only after an explicit confirmation checkbox is checked.

## Helper functions and tests

The dashboard separates pure helpers from Streamlit rendering so the core logic is testable without a running server:

- `classify_risk(probability)` validates numeric probabilities in `[0, 1]` and returns the risk band.
- `add_risk_columns(predictions)` adds `risk_category` to a prediction DataFrame.
- `build_history_records(...)`, `load_prediction_history(...)`, and `append_prediction_history(...)` normalize, validate, read, and append the audit CSV.

Run the dashboard tests with:

```bash
pytest tests/test_dashboard.py
```

A local smoke check should start the dashboard against the real `models/churn_model.joblib`, verify the Overview page, score a single customer, upload and score a small batch, inspect feature importance and prediction history, and confirm `data/processed/prediction_history.csv` grows with each prediction.
