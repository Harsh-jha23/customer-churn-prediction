# Customer Churn Prediction

[![Tests](https://github.com/Harsh-jha23/customer-churn-prediction/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Harsh-jha23/customer-churn-prediction/actions/workflows/tests.yml)
[![Docker](https://github.com/Harsh-jha23/customer-churn-prediction/actions/workflows/docker.yml/badge.svg?branch=main)](https://github.com/Harsh-jha23/customer-churn-prediction/actions/workflows/docker.yml)

A clean, reproducible machine learning project for predicting customer churn using the **IBM Telco Customer Churn** dataset. The layout separates data, exploration, reference documentation, reusable source code, trained model artifacts, and tests so the project can grow without becoming messy.

> **Status:** Phases 1–5 (data, EDA, feature pipeline, model training and tuning), SHAP explainability, MLflow experiment tracking/model registration, the FastAPI prediction backend, the Streamlit dashboard, PostgreSQL prediction persistence, the Docker Compose deployment stack, production monitoring (structured JSON logging, Prometheus metrics, JSON monitoring snapshots, PSI drift detection, and outcome-based model performance), pytest unit/integration suites, and GitHub Actions CI workflows are complete. The IBM Telco Customer Churn data is loaded, validated, and typed by `churn_prediction.data`, profiled in `docs/eda_report.md`, and explored with visualizations in `notebooks/01_exploratory_analysis.ipynb`. `churn_prediction.features` provides a leakage-safe scikit-learn preprocessing pipeline, and `churn_prediction.train` + `churn_prediction.evaluate` tune and compare Logistic Regression, Decision Tree, Random Forest, and XGBoost with 5-fold cross-validation using precision, recall, F1-score, PR-AUC, and ROC-AUC. Results are documented in [`docs/model_comparison.md`](docs/model_comparison.md), global and individual SHAP explanations for the selected XGBoost model are documented in [`docs/explainability.md`](docs/explainability.md), MLflow runs plus the registered best pipeline are documented in [`docs/mlflow_tracking.md`](docs/mlflow_tracking.md), the FastAPI service for single/batch scoring, health checks, metrics, and outcome feedback is documented in [`docs/api.md`](docs/api.md), production logging/metrics/drift/performance monitoring is documented in [`docs/monitoring.md`](docs/monitoring.md), the Streamlit dashboard for portfolio analytics, scoring, feature importance, and prediction history is documented in [`docs/dashboard.md`](docs/dashboard.md), PostgreSQL prediction request/history/outcome persistence is documented in [`docs/database.md`](docs/database.md), Docker Compose setup for PostgreSQL, the API, and the dashboard is documented in [`docs/docker.md`](docs/docker.md), and the pytest suites plus GitHub Actions workflows are documented in [`docs/testing.md`](docs/testing.md). Threshold selection, probability calibration, error analysis, and the model card remain for later work.

## Repository

- GitHub: <https://github.com/Harsh-jha23/customer-churn-prediction>
- Default branch: `main`

## Architecture

```text
IBM Telco CSV ──► data.py ──► features.py (leakage-safe Pipeline) ──► train.py
                                                                         │
                       models/churn_model.joblib (git-ignored) ◄─────────┘
                                   │
             ┌─────────────────────┼──────────────────────┐
             ▼                     ▼                      ▼
        predict.py            dashboard.py          FastAPI api.py
             │                     │                      │
             └──────────────► storage.py ◄────────────────┘
                                   │
                        PostgreSQL (SQLAlchemy + psycopg 3)
          prediction_requests / prediction_history / prediction_outcomes
                                   ▲
                    monitoring.py + logging_config.py
       GET /metrics, GET /monitoring/summary, POST /monitoring/outcomes
```

- **Data and modeling:** `data.py` validates and cleans the IBM Telco dataset, `features.py` builds the leakage-safe preprocessing pipeline, and `train.py` tunes/selects the XGBoost pipeline with 5-fold cross-validation. `evaluate.py`, `explain.py`, and `tracking.py` cover metrics, SHAP explanations, and MLflow tracking/registry.
- **Inference:** `predict.py` validates model artifacts and computes churn probabilities with the fixed `0.5` threshold. `api.py` exposes single/batch scoring, liveness/readiness, optional API-key auth, monitoring, metrics, and outcome feedback; `dashboard.py` provides the Streamlit analytics and scoring UI.
- **Persistence and monitoring:** `storage.py` owns the PostgreSQL schema and best-effort persistence. `logging_config.py` provides structured JSON/text logs with request IDs, and `monitoring.py` provides Prometheus metrics, PSI drift checks, and outcome-based model performance.
- **Deployment:** `Dockerfile` builds the shared FastAPI/Streamlit runtime image and `compose.yaml` orchestrates PostgreSQL, the API, and the dashboard with health checks, read-only data/model mounts, loopback port bindings, and optional `CHURN_API_KEY`. CI runs linting, tests, live-server/PostgreSQL integration tests, and Docker runtime smoke checks on every push.

## Roadmap

- [x] **Phase 1 — Project scaffold:** repository layout, dependencies, configuration, documentation, smoke tests, and Git setup.
- [x] **Phase 2 — Data ingestion:** add the IBM Telco Customer Churn dataset, loader, validation, typed cleaning, data dictionary, and tests.
- [x] **Phase 3 — Exploratory analysis:** missing-value, duplicate, and outlier checks; class imbalance; customer patterns; visualizations; EDA report and notebook.
- [x] **Phase 4 — Feature pipeline:** missing-value imputation, categorical encoding, numerical scaling, stratified train/test splitting, and leak-free pipeline composition in `src/`.
- [x] **Phase 5 — Model training and tuning:** Logistic Regression, Decision Tree, Random Forest, and XGBoost with leakage-safe pipelines, 5-fold cross-validation hyperparameter tuning, precision/recall/F1/PR-AUC/ROC-AUC comparison, report, chart, and tests.
- [x] **SHAP explainability:** TreeExplainer global feature importance, beeswarm summary, and individual customer waterfall explanations for the selected XGBoost model, with report, figures, and tests.
- [x] **MLflow tracking and model registry:** per-model experiment runs with parameters, metrics, tags, charts, and pipeline artifacts; versioned registration of the CV-selected best model with a `champion` alias.
- [x] **Prediction API:** reusable `load_model`/`predict_churn` inference helpers plus a FastAPI service with single and batch prediction, health checks, strict input validation, and structured error handling.
- [x] **Streamlit dashboard:** Overview analytics, single/batch churn scoring, risk bands, local and global SHAP drivers, and a persisted prediction-history audit trail in `src/churn_prediction/dashboard.py`.
- [x] **PostgreSQL persistence:** prediction requests, customer features, churn probabilities, risk bands, UTC timestamps, and prediction history stored through SQLAlchemy + psycopg 3 in `src/churn_prediction/storage.py`, shared by the API and dashboard.
- [x] **Docker Compose stack:** shared Python runtime image, health-checked PostgreSQL, FastAPI API, and Streamlit dashboard services with `.dockerignore`, `.env.example`, and setup/troubleshooting docs in `docs/docker.md`.
- [x] **Testing and CI:** pytest-native unit and integration suites (including live Uvicorn/Streamlit and PostgreSQL persistence tests) plus GitHub Actions workflows for lint, tests, runtime smoke checks, and Docker image validation.
- [x] **Production hardening:** optional API-key authentication, liveness/readiness separation, sanitized health errors, database pool/timeout settings, duplicate outcome rejection, dashboard CSV formula-injection protection, literal history search, and runtime-validated CI/Docker checks.
- [x] **Production monitoring:** structured JSON/text logging with request IDs, Prometheus metrics at `/metrics`, JSON summary at `/monitoring/summary`, PSI data drift against a reference profile, outcome feedback at `/monitoring/outcomes`, outcome-based model performance metrics, optional API-key protection, and `/ready` persistence-aware readiness checks.
- [ ] **Phase 6 — Evaluation:** threshold selection, probability calibration, error analysis, and business-aligned retention economics.
- [ ] **Phase 7 — Prediction and handoff:** model card, calibrated/production inference guidance, and reproducible run instructions.

## Dataset

The project uses the [IBM Telco Customer Churn dataset](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) (`Telco-Customer-Churn.csv`) from IBM's `telco-customer-churn-on-icp4d` repository.

- **Local raw path:** `data/raw/Telco-Customer-Churn.csv` (git-ignored)
- **Shape:** 7,043 customer records × 21 columns (20 input features + target)
- **SHA-256:** `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`
- **Raw pandas dtypes (pandas 3.x):** 18 `str`, 2 `int64` (`SeniorCitizen`, `tenure`), 1 `float64` (`MonthlyCharges`)
- **Type fix:** `TotalCharges` loads as text because 11 rows contain a blank space; all 11 have `tenure == 0`. The typed loader converts it to `float64` and maps those blanks to `0.0` after validation.
- **Target:** `Churn` is binary (`No` / `Yes`): 5,174 `No` (73.46%) and 1,869 `Yes` (26.54%), a moderately imbalanced target.
- **Data quality:** no duplicate rows or customer IDs, no `NaN` cells reported on raw load, and all 11 blank `TotalCharges` values belong to zero-tenure, non-churning customers.

See [`docs/data_dictionary.md`](docs/data_dictionary.md) for the explanation of every feature, the target variable, raw vs. prepared data types, quality checks, and early descriptive signals.

### Loading the data with pandas

```python
from churn_prediction.data import clean_telco_churn, load_raw_data, validate_telco_churn

raw_df = load_raw_data()          # pd.read_csv on data/raw/Telco-Customer-Churn.csv
validate_telco_churn(raw_df)      # schema, IDs, target labels, missing cells
df = clean_telco_churn(raw_df)    # typed copy; TotalCharges -> float64
```

The reusable loader, validator, and cleaning function live in `src/churn_prediction/data.py`; the exploratory notebook loads the same file through those helpers and reproduces the EDA.

## Exploratory analysis

The full EDA is documented in [`docs/eda_report.md`](docs/eda_report.md), reproduced in [`notebooks/01_exploratory_analysis.ipynb`](notebooks/01_exploratory_analysis.ipynb), and generated by `src/churn_prediction/eda.py` into [`docs/figures/`](docs/figures/).

**Key findings**

- **Missing values:** 0 `NaN` cells after cleaning. 11 raw `TotalCharges` entries are blank spaces; all 11 have `tenure == 0` and `Churn == "No"`, and `clean_telco_churn()` maps them to `0.0`. `No phone service` (682) and `No internet service` (1,526) are valid category levels, not missing data.
- **Duplicates:** 0 exact duplicate rows and 0 duplicate customer IDs. Ignoring `customerID`, 33 attribute profiles repeat (73 rows); 18 of those profiles contain both churn labels, reflecting distinct customers with identical attributes.
- **Outliers:** 0 full-sample outliers by 1.5×IQR or `|z| > 3`. `TotalCharges` is right-skewed (0.96), and the churned subgroup has 23 long-tenure and 109 high-`TotalCharges` tail points — legitimate customers, not data errors, so all rows are kept.
- **Class imbalance:** `Churn = No` 5,174 (73.46%) vs `Yes` 1,869 (26.54%), a **2.77:1** imbalance. Use stratified splits and evaluate PR-AUC, ROC-AUC, recall, precision, and F1 — not accuracy alone.
- **Strongest churn signals:** `Contract` (Cramér's V 0.41), `OnlineSecurity` (0.35), `TechSupport` (0.34), `InternetService` (0.32), `PaymentMethod` (0.30), and `tenure` (rank-biserial −0.48; median 10 months for churners vs 38 for retained customers). `gender`, `PhoneService`, and `MultipleLines` have negligible signal.
- **High-risk segment:** Month-to-month + Fiber optic + Electronic check = **60.4% churn** (n = 1,307); adding `tenure <= 12` raises it to **71.2%** (n = 631).
- **Low-risk segment:** Two-year contract + no internet = **0.8% churn** (n = 638); two-year contracts overall churn at 2.8%.
- **Redundancy to test in modeling:** `TotalCharges` correlates with `tenure` at 0.83 and is nearly identical to `tenure × MonthlyCharges` (r = 0.9996; max absolute difference 373.25). Compare keeping it versus using an engineered average-monthly-charge feature.

![Feature associations and numeric correlations](docs/figures/07_associations_and_correlations.png)

Regenerate the figures without opening Jupyter:

```powershell
# Windows (PowerShell)
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m churn_prediction.eda
```

```bash
# macOS / Linux
PYTHONPATH=src .venv/bin/python -m churn_prediction.eda
```

## Preprocessing pipeline

`src/churn_prediction/features.py` provides the reusable scikit-learn preprocessing pipeline. Clean the dataset first, then split before fitting any preprocessing step:

```python
from churn_prediction.data import clean_telco_churn, load_raw_data
from churn_prediction.features import build_preprocessor, split_train_test

df = clean_telco_churn(load_raw_data())
X_train, X_test, y_train, y_test = split_train_test(df)

preprocessor = build_preprocessor()
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print(X_train_processed.shape)  # (5634, 46)
print(X_test_processed.shape)   # (1409, 46)
print(len(preprocessor.get_feature_names_out()))  # 46
```

The typed cleaner converts `TotalCharges` to numeric and maps the 11 zero-tenure blanks to `0.0`; the pipeline imputers then handle any remaining missing values in training or inference data.

**What the pipeline handles**

- **Leakage-safe columns:** `split_features_target()` removes `customerID` and keeps `Churn` only as the target. `encode_target()` maps `No` to `0` and `Yes` to `1` (returned as `int8`).
- **Stratified train/test split:** `split_train_test(df)` uses `TEST_SIZE = 0.2` and `RANDOM_STATE = 42` with `stratify=y` by default. On the IBM data this produces 5,634 training rows and 1,409 test rows, each with a 26.54% churn rate and no overlapping customers.
- **Numeric imputation and scaling:** `tenure`, `MonthlyCharges`, and `TotalCharges` are imputed with the training median (`SimpleImputer(strategy="median")`) and standardized (`StandardScaler`).
- **Categorical imputation and encoding:** The 16 categorical features — including integer-coded `SeniorCitizen` and valid sentinel levels such as `No internet service` — are imputed with the training mode and one-hot encoded. `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` turns unseen categories at inference time into all-zero indicators instead of raising an error.
- **No data leakage:** Every median, mode, category list, mean, and standard deviation is learned from `X_train` only during `fit_transform`, and `X_test` is only passed to `transform`. `build_model_pipeline(estimator)` embeds the preprocessor and estimator in one scikit-learn `Pipeline`, keeping preprocessing inside each training fold during cross-validation and model fitting.
- **Model-ready output:** 46 dense numeric columns: 3 scaled numeric features plus 43 one-hot categorical indicators, with no `NaN` values.

The candidate models in Phase 5 wrap preprocessing and each estimator in a single pipeline:

```python
from sklearn.linear_model import LogisticRegression
from churn_prediction.features import build_model_pipeline

model = build_model_pipeline(LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

The pipeline helpers are covered by `tests/test_features.py`, which checks missing-value imputation, training-only statistics, one-hot encoding, unseen category handling, stratified splits, and exclusion of `customerID` and `Churn` from features.

## Model training, tuning, and comparison

The tuned comparison is documented in [`docs/model_comparison.md`](docs/model_comparison.md), implemented in [`src/churn_prediction/train.py`](src/churn_prediction/train.py) and [`src/churn_prediction/evaluate.py`](src/churn_prediction/evaluate.py), and visualized in [`docs/figures/08_model_comparison.png`](docs/figures/08_model_comparison.png).

Tune and compare all four models on the cleaned dataset with one command:

```powershell
# Windows (PowerShell)
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m churn_prediction.train
```

```bash
# macOS / Linux
PYTHONPATH=src .venv/bin/python -m churn_prediction.train
```

The command makes one stratified split (5,634 train / 1,409 test rows), tunes each candidate's preprocessing + estimator pipeline with **5-fold stratified cross-validation on the training split only**, selects hyperparameters and the best model by cross-validated ROC-AUC, evaluates every tuned pipeline once on the held-out test set, saves the winner to `models/churn_model.joblib` (git-ignored), regenerates the chart, logs four MLflow experiment runs, and registers the best pipeline as a new version of `telco-churn-classifier` in the Model Registry (git-ignored local SQLite store). The test set is never used for tuning or model selection.

All models account for the 26.54% churn rate: Logistic Regression, Decision Tree, and Random Forest use `class_weight="balanced"`, and XGBoost uses `scale_pos_weight=2.7686` from the training split. Precision, recall, and F1-score are for the churn class at the default 0.5 threshold; PR-AUC (average precision) and ROC-AUC use predicted churn probabilities.

**5-fold cross-validation results (training split means)**

| Model | Precision | Recall | F1-score | PR-AUC | ROC-AUC | Selected parameters |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Logistic Regression | 0.5162 | 0.8000 | 0.6274 | 0.6590 | 0.8462 ± 0.0127 | `alpha=0.1` |
| Decision Tree | 0.5043 | 0.7953 | 0.6170 | 0.6167 | 0.8285 ± 0.0119 | `criterion='gini'`, `max_depth=6`, `min_samples_leaf=40` |
| Random Forest | 0.5279 | 0.7967 | **0.6348** | 0.6605 | 0.8472 ± 0.0095 | `max_depth=8`, `max_features='sqrt'`, `min_samples_leaf=4` |
| **XGBoost** | 0.5227 | **0.8067** | 0.6343 | **0.6706** | **0.8495 ± 0.0111** | `learning_rate=0.05`, `max_depth=3`, `min_child_weight=5`, `n_estimators=150`, `subsample=0.8` |

**Held-out test results (tuned models)**

| Model | Precision | Recall | F1-score | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.5034 | 0.7834 | 0.6130 | 0.6271 | 0.8408 |
| Decision Tree | **0.5305** | 0.7674 | 0.6273 | 0.6237 | 0.8325 |
| Random Forest | 0.5184 | 0.7914 | 0.6265 | 0.6502 | 0.8425 |
| **XGBoost** | 0.5164 | **0.8021** | **0.6283** | **0.6607** | **0.8465** |

**Key takeaways**

- **XGBoost is the best validated model:** it leads cross-validation on ROC-AUC (**0.8495**), PR-AUC (**0.6706**), and recall (**0.8067**), and repeats the lead on the held-out test set with **0.8465** ROC-AUC, **0.6607** PR-AUC, **0.8021** recall, and **0.6283** F1. It catches **300 of 374** test churners, missing 74 while flagging 281 retained customers.
- **The ranking gap is modest:** XGBoost's test ROC-AUC is only **0.0040** above Random Forest (**0.8425**) and **0.0057** above Logistic Regression (**0.8408**). CV ROC-AUC standard deviations are about **0.010–0.013**, so simpler logistic regression remains competitive if calibration or explainability is prioritized.
- **Tuning substantially improved Random Forest:** compared with the Phase 5 baseline, test recall rose from **0.7059** to **0.7914**, F1 from **0.6111** to **0.6265**, and ROC-AUC from **0.8349** to **0.8425**, mainly by limiting depth and leaf size.
- **PR-AUC matters for this imbalanced target:** churners are 26.54% of the data (no-skill PR-AUC 0.2654), and XGBoost's **0.6607** test PR-AUC is the strongest result. Decision Tree has the best precision (**0.5305**) but lower recall (**0.7674**), while RF is close on F1 (**0.6265**).
- **XGBoost generalizes reasonably well:** its training ROC-AUC is **0.8704** versus **0.8465** on test (gap **0.0239**), and its PR-AUC gap is **0.0444**. With the current `PRIMARY_METRIC = "roc_auc"`, XGBoost is selected as the best model and registered in MLflow.
- **Threshold and retention economics remain Phase 6 work:** balanced weighting pushes recall up at the cost of precision around 0.50–0.53 at the default 0.5 threshold, and XGBoost's `scale_pos_weight` probabilities are not calibrated. Threshold selection, calibration, and error analysis are still pending; SHAP explainability is complete.

![Tuned model comparison on the held-out test set](docs/figures/08_model_comparison.png)

## SHAP explainability

Global and individual explanations for the selected XGBoost model are implemented in [`src/churn_prediction/explain.py`](src/churn_prediction/explain.py) and documented in full in [`docs/explainability.md`](docs/explainability.md). After training saves `models/churn_model.joblib`, generate the figures and console summaries with:

```powershell
# Windows (PowerShell)
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m churn_prediction.explain
```

```bash
# macOS / Linux
PYTHONPATH=src .venv/bin/python -m churn_prediction.explain
```

`TreeExplainer` computes SHAP values in log-odds on the 46 model-ready columns for the **1,409 held-out test customers**, then sums one-hot indicators back to the **19 original features**. The grouped explanations are exactly additive: base log-odds `0.0133` plus a customer's SHAP values equals the predicted log-odds, and its sigmoid equals the predicted churn probability. Because XGBoost was fitted with `scale_pos_weight`, these probabilities rank risk well but are not yet calibrated.

**Global feature importance — held-out test set, mean |SHAP| in log-odds**

| Rank | Feature | Mean &#124;SHAP&#124; | Mean signed SHAP |
| ---: | --- | ---: | ---: |
| 1 | `Contract` | 0.7526 | -0.1727 |
| 2 | `tenure` | 0.4382 | -0.1333 |
| 3 | `InternetService` | 0.2630 | -0.0592 |
| 4 | `OnlineSecurity` | 0.2525 | -0.0505 |
| 5 | `MonthlyCharges` | 0.2090 | -0.0670 |
| 6 | `TechSupport` | 0.1891 | -0.0448 |
| 7 | `PaymentMethod` | 0.1826 | -0.0383 |
| 8 | `PaperlessBilling` | 0.1265 | -0.0246 |
| 9 | `TotalCharges` | 0.1221 | -0.0445 |
| 10 | `MultipleLines` | 0.1056 | -0.0101 |

`StreamingMovies`, `StreamingTV`, and `OnlineBackup` follow, while `gender`, `PhoneService`, `DeviceProtection`, and `Partner` have mean |SHAP| below 0.015. The full 19-feature table and value-specific beeswarm directions are in [`docs/explainability.md`](docs/explainability.md).

![Global SHAP feature importance](docs/figures/09_shap_global_importance.png)

![SHAP beeswarm summary](docs/figures/10_shap_beeswarm.png)

**Individual prediction explanations**

Two deterministic test-set examples show how feature contributions combine from the base log-odds `0.0133`:

- **High-risk customer `5178-LMXOP` — predicted churn 95.8%** (actual: churn; final log-odds `3.1279`). A new month-to-month fiber customer with tenure 1, monthly/total charges 95.1, electronic-check payment, no online security or tech support, paperless billing, and streaming services. Top contributions: `tenure=1` (+0.7975), `Contract=Month-to-month` (+0.5413), `TotalCharges=95.1` (+0.2718), `InternetService=Fiber optic` (+0.2309), `TechSupport=No` (+0.1922), `OnlineSecurity=No` (+0.1915), `PaymentMethod=Electronic check` (+0.1728), and `MultipleLines=Yes` (+0.1578).
- **Low-risk customer `1927-QEWMY` — predicted churn 1.0%** (actual: retained; final log-odds `-4.6308`). A 72-month customer on a two-year contract with no internet service, monthly charges 20.5, credit-card automatic payment, and no paperless billing. Top contributions: `Contract=Two year` (-1.4274), `tenure=72` (-1.1940), `OnlineSecurity=No internet service` (-0.3650), `MonthlyCharges=20.5` (-0.3556), `InternetService=No` (-0.2540), `TotalCharges=1502.25` (-0.2386), `PaymentMethod=Credit card (automatic)` (-0.2089), and `TechSupport=No internet service` (-0.2057).

![High-risk customer SHAP waterfall](docs/figures/11_shap_waterfall_high_risk.png)

![Low-risk customer SHAP waterfall](docs/figures/12_shap_waterfall_low_risk.png)

SHAP explains the model's behavior, not causality. The reusable API is `compute_shap_explanation()`, `global_feature_importance()`, and `explain_customer()` in `churn_prediction.explain`.

## MLflow experiment tracking and model registry

MLflow tracking is implemented in [`src/churn_prediction/tracking.py`](src/churn_prediction/tracking.py) and is called automatically by [`src/churn_prediction/train.py`](src/churn_prediction/train.py). Each training run logs four experiment runs to `telco-churn-model-selection` — one per candidate model — with selected hyperparameters, CV mean/std metrics, held-out test metrics, and tags, plus the fitted scikit-learn pipeline, signature, input example, and comparison chart on the best run. The CV-selected best pipeline is registered as a new version of `telco-churn-classifier` and promoted with the `champion` alias; the first run creates version `1` (`models:/telco-churn-classifier/1`, alias URI `models:/telco-churn-classifier@champion`). Held-out test metrics are tracking metadata only and never drive selection or registration.

The local backend uses `mlflow.db` and `mlartifacts/`; both are git-ignored. Override the backend with `MLFLOW_TRACKING_URI` if needed. Browse runs and model versions with:

```powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri "sqlite:///mlflow.db" --default-artifact-root "mlartifacts" --port 5000
```

Full details, logged fields, registry metadata, and example client calls are in [`docs/mlflow_tracking.md`](docs/mlflow_tracking.md).

## Prediction API

The FastAPI backend lives in [`src/churn_prediction/api.py`](src/churn_prediction/api.py) and uses the inference helpers in [`src/churn_prediction/predict.py`](src/churn_prediction/predict.py). Full request/response examples, validation rules, and error handling are documented in [`docs/api.md`](docs/api.md).

After training has created `models/churn_model.joblib` (or after setting `CHURN_MODEL_PATH` to another artifact), start the service from the project root:

```powershell
# Windows (PowerShell)
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m uvicorn churn_prediction.api:app --host 127.0.0.1 --port 8000
```

```bash
# macOS / Linux
PYTHONPATH=src .venv/bin/python -m uvicorn churn_prediction.api:app --host 127.0.0.1 --port 8000
```

- `GET /health` is a public liveness check: `200` when the model is loaded and `503` with `status: "unhealthy"` when loading failed, without exposing filesystem paths or raw exception details. `prediction_store_available` reports database state separately.
- `GET /ready` is a public readiness check requiring both a loaded model and a working prediction-store ping (`SELECT 1`); it returns `200` with `status: "ready"` or `503` with `status: "not_ready"`.
- `POST /predict` scores one customer and echoes an optional `customerID`.
- `POST /predict/batch` scores 1–1,000 customers in request order with the same per-record validation.
- Validation errors return structured `422` payloads with field-level issues; missing models return `503`; prediction failures and unexpected errors return structured `500` payloads without leaking stack traces.
- Optional authentication: when `CHURN_API_KEY` is non-empty, `/predict*`, `/monitoring/*`, and `/metrics` require `X-API-Key` or `Authorization: Bearer`; `/health`, `/ready`, and docs stay public. Missing or invalid credentials return structured `401` responses with `WWW-Authenticate: ApiKey`.
- Successful predictions are persisted to PostgreSQL through `DATABASE_URL` (one `prediction_requests` row plus one `prediction_history` row per customer, recording the pipeline label such as `Pipeline(XGBClassifier)` as `model_name` rather than a path). If the database is unavailable, scoring still succeeds, `/ready` returns `503`, and persistence failures are logged.
- `GET /metrics` exposes Prometheus counters/histograms and drift/performance gauges; `GET /monitoring/summary` returns a JSON snapshot; `POST /monitoring/outcomes` records observed churn labels for performance monitoring and rejects duplicate entries.
- Every response, including errors and authentication failures, carries an `X-Request-ID`; requests accept an optional UUID header, and the API emits structured JSON logs (`LOG_FORMAT=json|text`, `LOG_LEVEL`) with stable `event` fields.

Open interactive docs at `http://127.0.0.1:8000/docs`. Probabilities come from the uncalibrated XGBoost pipeline and use a fixed `0.5` threshold until calibration and threshold selection are completed.

## Production monitoring

Production observability lives in [`src/churn_prediction/logging_config.py`](src/churn_prediction/logging_config.py) and [`src/churn_prediction/monitoring.py`](src/churn_prediction/monitoring.py), with full details, metric definitions, Prometheus scrape configuration, and limitations in [`docs/monitoring.md`](docs/monitoring.md).

- **Structured logging:** `configure_logging()` emits one JSON object per line by default with UTC timestamps, logger, message, stable `event`, and contextual fields (`request_id`, `endpoint`, `mode`, `row_count`, `latency_ms`, `error_type`). Set `LOG_LEVEL` and `LOG_FORMAT=json|text`. The API validates or generates `X-Request-ID`, echoes it, and correlates access, prediction, persistence, and outcome logs.
- **Latency and error metrics:** `GET /metrics` (Prometheus `0.0.4` text) exposes prediction request/row counters by endpoint/mode, a latency histogram with bucket quantiles, prediction/validation/persistence/unhandled error counters, and HTTP request counters/duration by normalized route and status.
- **JSON summary:** `GET /monitoring/summary` returns `traffic`, `latency`, `errors`, `http`, `data_drift`, and `model_performance` sections. Missing profiles or labels degrade to `unavailable`/`insufficient_data` with a `reason` instead of failing requests.
- **Data drift (PSI):** build a git-ignored reference profile from the raw dataset with `PYTHONPATH=src python -m churn_prediction.monitoring build-reference --input data/raw/Telco-Customer-Churn.csv --output monitoring/reference_profile.json`. Recent scoring features (bounded by `CHURN_MONITORING_WINDOW_SIZE`, default 500, with persisted recent-history fallback) are compared per feature; PSI warning is `0.1` and critical is `0.25`. Configure the profile path with `CHURN_REFERENCE_PROFILE_PATH`.
- **Model performance from outcomes:** `POST /monitoring/outcomes` records observed labels matched by `customerID` and optional `request_id` (latest stored prediction by default) in `prediction_outcomes`, upserting repeated labels. Performance uses the stored `0.5` decision threshold and reports accuracy, precision, recall, F1, ROC-AUC/PR-AUC when both classes exist, Brier score, and positive/probability means.

Metrics and feature windows are process-local; outcomes, recent features, and history persist in PostgreSQL. Docker Compose passes the logging/monitoring variables and mounts `./monitoring` read-only for the API.

## Streamlit dashboard

The **Churn Intelligence** dashboard lives in [`src/churn_prediction/dashboard.py`](src/churn_prediction/dashboard.py) and reuses the same cleaning, inference, and SHAP helpers as the API and training code. Full page descriptions, risk bands, and history schema are documented in [`docs/dashboard.md`](docs/dashboard.md).

After training has created `models/churn_model.joblib` (or after setting `CHURN_MODEL_PATH`), start the dashboard from the project root:

```powershell
# Windows (PowerShell)
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m streamlit run src/churn_prediction/dashboard.py
```

```bash
# macOS / Linux
PYTHONPATH=src .venv/bin/python -m streamlit run src/churn_prediction/dashboard.py
```

Open <http://localhost:8501> for the light-themed dashboard configured in `.streamlit/config.toml`:

- **Overview:** filtered portfolio KPIs (actual churn rate, high/critical risk share, monthly revenue at risk), risk-distribution and contract/tenure analytics charts, highest-risk customer table, and filtered CSV export.
- **Score customers:** single-customer form with probability, risk band, and local SHAP contribution chart; batch CSV upload with downloadable template, preview, scoring, and result export.
- **Feature importance:** grouped global SHAP importance from a deterministic test-set sample plus the saved SHAP beeswarm figure.
- **Prediction history:** PostgreSQL-backed audit trail in `prediction_requests` and `prediction_history` with date/risk/source/ID filters, daily volume chart, export, and confirmation-gated clear.

Risk bands are a presentation overlay — **Low** `< 0.25`, **Moderate** `0.25–<0.50`, **High** `0.50–<0.75`, **Critical** `>= 0.75` — while the binary churn label keeps the fixed `0.50` threshold. Because the XGBoost model was trained with `scale_pos_weight`, probabilities are uncalibrated and intended for retention prioritization rather than automated adverse decisions.

## PostgreSQL persistence

Prediction requests and per-customer history are stored in PostgreSQL through [`src/churn_prediction/storage.py`](src/churn_prediction/storage.py), shared by the FastAPI service and Streamlit dashboard. Configure `DATABASE_URL` (for example `postgresql+psycopg://churn:churn@localhost:5432/churn_prediction`; `.env.example` is a template and real `.env` files stay git-ignored), or start the local service with `docker compose up -d postgres` using [`compose.yaml`](compose.yaml). Tables are created automatically when the API or dashboard opens the store.

Each scoring request stores request metadata (`request_id`, source, mode, endpoint, model name, threshold, record count, UTC timestamp, JSONB payload) in `prediction_requests`, and each customer row stores `customerID`, probability, binary prediction, label, risk band, UTC timestamp, key customer details, and full raw features in `prediction_history`. Observed churn labels sent to `/monitoring/outcomes` are stored in `prediction_outcomes`, linked to history/request rows with cascade deletion. If PostgreSQL is unavailable, predictions still return and the dashboard warns instead of discarding results. Full schema, example queries, and test instructions are in [`docs/database.md`](docs/database.md).

## Docker Compose

The repository includes a single [`Dockerfile`](Dockerfile) shared by the API and dashboard, with [`compose.yaml`](compose.yaml) orchestrating `postgres`, `api`, and `dashboard`. Full setup, smoke checks, configuration variables, and troubleshooting are in [`docs/docker.md`](docs/docker.md).

Prerequisites: download the raw dataset to `data/raw/Telco-Customer-Churn.csv` and train `models/churn_model.joblib` on the host. Then run:

```bash
docker compose up --build -d
docker compose ps
```

- FastAPI docs: <http://localhost:8000/docs>
- API liveness and readiness: <http://localhost:8000/health>, <http://localhost:8000/ready>
- Streamlit dashboard: <http://localhost:8501>
- PostgreSQL: `localhost:5432`, persisted in the `churn_postgres_data` volume; published on `127.0.0.1` by default via `*_BIND_ADDRESS` variables

Copy `.env.example` to `.env` to override ports, bind addresses, database credentials, optional `CHURN_API_KEY`, log format/level, monitoring window, or reference profile path; `.env` is git-ignored. The API container health check uses `/ready` (model plus PostgreSQL), while the image's default `HEALTHCHECK` uses liveness-only `/health`. Published ports bind to loopback by default; set `CHURN_API_KEY` to protect scoring and monitoring routes with `X-API-Key` or Bearer auth, and use TLS plus a gateway/reverse proxy when exposing the stack beyond localhost. Datasets and models are bind-mounted read-only rather than baked into the image, generated monitoring baselines are excluded from both Git and the image, and `.dockerignore` excludes secrets, data, models, virtual environments, and MLflow stores. Run `docker compose down` to stop the stack or `docker compose down -v` to also reset PostgreSQL data. See [`docs/docker.md`](docs/docker.md) for full deployment and troubleshooting instructions.

## Project structure

```text
customer-churn-prediction/
├── data/
│   ├── raw/                              # Original IBM CSV downloaded here (not committed)
│   ├── interim/                          # Intermediate cleaned/merged data (not committed)
│   ├── processed/                        # Model-ready features and splits (not committed)
│   └── README.md                         # Dataset source, checksum, and folder conventions
├── docs/
│   ├── data_dictionary.md                # Feature definitions, dtypes, target, and quality notes
│   ├── eda_report.md                     # EDA findings, quality checks, patterns, and modeling notes
│   ├── model_comparison.md               # Tuned CV/test metrics, XGBoost results, chart, and interpretation
│   ├── explainability.md                 # SHAP methodology, global importance, individual waterfalls, and limits
│   ├── mlflow_tracking.md                # MLflow experiments, logged fields, registry versions/alias, and UI usage
│   ├── api.md                            # FastAPI endpoints, schemas, validation rules, and error responses
│   ├── dashboard.md                      # Streamlit dashboard pages, risk bands, prediction history, and helper tests
│   ├── database.md                       # PostgreSQL schema, configuration, and persistence behavior
│   ├── docker.md                         # Docker Compose setup, smoke checks, and troubleshooting
│   ├── monitoring.md                     # Structured logs, Prometheus metrics, PSI drift, outcome performance, and limitations
│   ├── testing.md                        # Pytest unit/integration suites, markers, and CI workflows
│   ├── figures/                          # Saved EDA, model comparison, and SHAP charts (PNG)
├── .github/
│   └── workflows/
│       ├── tests.yml                     # Lint, unit/regression tests, and PostgreSQL/live-server integration tests
│       └── docker.yml                    # Compose config validation and runtime image build checks
├── .dockerignore                         # Excludes secrets, datasets, models, tests, and local tooling from images
├── .env.example                          # Template for Compose ports/credentials and native host settings
├── Dockerfile                            # Shared FastAPI + Streamlit runtime image
├── compose.yaml                          # PostgreSQL, API, and dashboard services
├── .streamlit/
│   └── config.toml                       # Light dashboard theme and usage-statistics setting
├── monitoring/
│   └── README.md                         # How to build the optional git-ignored drift reference profile
├── notebooks/
│   └── 01_exploratory_analysis.ipynb     # Full EDA: quality checks, patterns, and visualizations
├── src/
│   └── churn_prediction/
│       ├── __init__.py
│       ├── config.py                     # Project paths, dataset, storage, logging, monitoring, and optional API-key constants
│       ├── logging_config.py             # JSON/text structured logging, env resolvers, and event helper
│       ├── monitoring.py                 # Prometheus metrics, PSI drift, performance summaries, and monitoring service
│       ├── data.py                       # Loading, validation, and typed cleaning
│       ├── eda.py                        # EDA summaries, association tests, and figures
│       ├── features.py                   # Leakage-safe splitting, imputation, encoding, scaling, and model pipelines
│       ├── train.py                      # Cross-validation tuning for LR/DT/RF/XGBoost, selection, and persistence
│       ├── evaluate.py                   # Precision, recall, F1, PR-AUC, ROC-AUC metrics and comparison chart
│       ├── explain.py                    # SHAP global importance and individual customer explanations
│       ├── tracking.py                   # MLflow runs, metrics/params/artifacts, registry versions and alias
│       ├── predict.py                    # Model loading, batch scoring, and inference validation
│       ├── storage.py                    # SQLAlchemy + psycopg prediction requests/history/outcomes repository
│       ├── api.py                        # FastAPI prediction, health/readiness, optional API-key auth, monitoring, metrics, and outcomes endpoints
│       └── dashboard.py                  # Streamlit Churn Intelligence dashboard and PostgreSQL history UI
├── models/                               # Trained model artifacts (not committed)
├── tests/
│   ├── __init__.py
│   ├── conftest.py                       # Shared pytest fixtures: fitted model, reference profile, and SQLite store
│   ├── helpers.py                        # Shared synthetic customer fixtures for inference tests
│   ├── integration/
│   │   ├── test_api_integration.py       # FastAPI scoring, persistence, readiness, and unavailable-database flows
│   │   ├── test_api_security_integration.py # API-key auth, readiness, public docs, and request-ID error handling
│   │   ├── test_monitoring_integration.py # Monitoring endpoints, outcome feedback, duplicates, metrics, and structured logs
│   │   ├── test_postgres_integration.py  # Optional live PostgreSQL persistence/outcome tests (CHURN_TEST_POSTGRES_URL)
│   │   ├── test_scoring_storage_integration.py  # Dashboard scoring, risk bands, and storage round trips
│   │   └── test_server_integration.py    # Live Uvicorn and Streamlit server health/startup/monitoring tests
│   ├── unit/
│   │   ├── test_api_schema_unit.py       # Pydantic schemas, auth helpers, sanitized errors, and duplicate outcome validation
│   │   ├── test_dashboard_unit.py        # CSV formula escaping and literal history-filter helpers
│   │   ├── test_logging_unit.py          # JSON/text formatters, handlers, and environment resolver tests
│   │   ├── test_monitoring_unit.py       # Metrics registry, drift/PSI, performance, CLI, and service tests
│   │   ├── test_prediction_unit.py       # Inference, feature, training, evaluation, and cleaning tests
│   │   └── test_storage_unit.py          # Risk bands, outcome repository, URL config, and PostgreSQL DDL tests
│   ├── test_data.py                      # Loader, validation, and typing tests
│   ├── test_eda.py                       # EDA summaries, associations, and figure tests
│   ├── test_features.py                  # Preprocessing pipeline and leakage tests
│   ├── test_evaluate.py                  # Metric and comparison chart tests
│   ├── test_train.py                     # Training, model selection, and persistence tests
│   ├── test_explain.py                   # SHAP grouping, additivity, plots, and artifact tests
│   ├── test_tracking.py                  # MLflow tracking, registry, alias, and reload tests
│   ├── test_predict.py                   # Inference helper and input/output validation tests
│   ├── test_api.py                       # FastAPI endpoint, validation, health, error, and persistence tests
│   ├── test_dashboard.py                 # Risk-band, history-validation, and dashboard helper tests
│   ├── test_storage.py                   # PostgreSQL repository, schema round-trip, and error tests
│   └── test_project_structure.py         # Project layout, Docker, docs, and workflow smoke tests
├── .gitignore
├── pyproject.toml                        # pytest and Ruff configuration
├── requirements.txt                      # Runtime dependencies installed into the Docker image
├── requirements-dev.txt                  # Runtime dependencies plus notebook, test, and lint tooling for local development/CI
└── README.md
```

## What each folder is for

| Folder | Purpose |
| --- | --- |
| `data/` | All dataset files. `raw/` holds the original, never-edited IBM CSV; `interim/` holds in-progress cleaned data; `processed/` holds final model-ready tables and splits. Data files are ignored by Git. |
| `docs/` | Project reference documentation: the data dictionary, the EDA report, the tuned model comparison report, the SHAP explainability report, the MLflow tracking/registry report, the FastAPI reference, the production monitoring guide, the Streamlit dashboard guide, the PostgreSQL persistence guide, the Docker Compose setup guide, the testing and CI guide, and saved charts in `docs/figures/`. |
| `monitoring/` | Optional drift baseline directory. Contains instructions for generating `reference_profile.json` from the raw dataset; generated profiles are git-ignored and bind-mounted read-only into the API container. |
| `notebooks/` | Data loading, exploratory analysis, plots, and quick experiments. `01_exploratory_analysis.ipynb` walks through quality checks, patterns, and regenerates the EDA figures. Move stable, reusable logic into `src/` instead of importing notebook code. |
| `src/` | The reusable Python package `churn_prediction`, split into focused modules for configuration, structured logging, production monitoring, data loading, EDA, feature engineering, training, evaluation, explainability, tracking, inference, PostgreSQL prediction persistence, the FastAPI backend, and the Streamlit dashboard. |
| `models/` | Saved trained preprocessing + model pipelines (for example `churn_model.joblib`) and metadata. Artifacts are ignored by Git. |
| `tests/` | Automated pytest suites: module-level regression tests plus `tests/unit/` and `tests/integration/` covering data validation, EDA, preprocessing, model behavior, SHAP, MLflow, inference, API, dashboard, storage, monitoring/logging, live servers, PostgreSQL, Docker, docs, and CI workflow structure. |

## Getting started

Requires Python 3.11 or newer.

### 1. Create and activate a virtual environment

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

For development and tests (installs runtime plus notebook, pytest, httpx, and Ruff tooling):

```bash
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

Use `pip install -r requirements.txt` for runtime-only environments; the Docker image installs only runtime dependencies and does not need Jupyter or pytest.

### 3. Download the dataset

The raw CSV is not committed to Git. Download it from IBM's repository into `data/raw/`.

Windows (PowerShell):

```powershell
$url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
Invoke-WebRequest -Uri $url -OutFile "data/raw/Telco-Customer-Churn.csv"
(Get-FileHash "data/raw/Telco-Customer-Churn.csv" -Algorithm SHA256).Hash.ToLower()
```

macOS / Linux:

```bash
curl -L -o data/raw/Telco-Customer-Churn.csv \
  "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
shasum -a 256 data/raw/Telco-Customer-Churn.csv
```

Verify the SHA-256 checksum is:

```text
16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91
```

### 4. Open the exploratory notebook

Launch JupyterLab from the project root:

```bash
jupyter lab
```

Then open `notebooks/01_exploratory_analysis.ipynb`. It loads and validates `data/raw/Telco-Customer-Churn.csv`, checks missing values, duplicates, outliers, and class balance, explores customer patterns, and writes all figures to `docs/figures/`.

### 5. Run the checks

```bash
pytest
```

Focused suites and markers:

```bash
pytest tests/unit -q                  # fast pytest unit tests
pytest tests/unit/test_monitoring_unit.py tests/unit/test_logging_unit.py \
    tests/integration/test_monitoring_integration.py -ra  # monitoring + logging
pytest tests/unit/test_dashboard_unit.py tests/integration/test_api_security_integration.py -q  # CSV safety, literal search, auth, readiness
pytest -m "not integration" -q        # existing regression suite + unit tests
pytest -m "integration" -ra           # API/auth/dashboard/server/PostgreSQL integration tests
pytest -m "integration and postgres" -ra  # requires CHURN_TEST_POSTGRES_URL
```

Lint and formatting:

```bash
ruff check src tests
ruff format --check src tests
```

The tests can also run with the standard library test runner for the classic regression modules:

```bash
python -m unittest discover -s tests -v
```

### 6. Continuous integration

GitHub Actions runs on every push, pull request, and manual dispatch:

- **`.github/workflows/tests.yml`** — Ruff lint/format, the unit and regression suite on Python 3.12 using `requirements-dev.txt`, and integration tests with a live PostgreSQL 16 service plus live Uvicorn/Streamlit server checks.
- **`.github/workflows/docker.yml`** — validates `compose.yaml`, builds the runtime-only shared image, verifies application imports inside the container, and starts the API container to smoke-test `/health` and `/ready` runtime behavior (expected `503` unhealthy/not-ready without a baked model).

See [`docs/testing.md`](docs/testing.md) for the test layout, markers, PostgreSQL integration setup, and workflow details.

## Security and operational notes

- **API access:** set `CHURN_API_KEY` to require `X-API-Key` or `Authorization: Bearer` on scoring, monitoring, outcomes, and metrics routes. Health, readiness, and docs remain public. This is a single shared secret without user roles, expiry, or built-in rate limiting; use TLS and a gateway/reverse proxy for untrusted networks.
- **Model trust boundary:** joblib deserialization can execute arbitrary Python code. Only load artifacts produced by the trusted training pipeline and restrict write access to `CHURN_MODEL_PATH`/`models/`. The container mount is read-only.
- **Health exposure:** `/health` omits `model_path` and returns sanitized `model_error` values; internal paths and exception details remain only in server logs.
- **Database defaults:** Compose uses development-only PostgreSQL credentials and publishes all ports on `127.0.0.1` by default. Change credentials and bind addresses only behind a secure proxy; use TLS parameters and a least-privilege role for production PostgreSQL.
- **Dashboard exports:** CSV exports and templates prefix formula-like string cells with an apostrophe to prevent spreadsheet CSV injection; numeric negatives are preserved. History customer search is literal rather than regex-based.
- **Model caveat:** probabilities are uncalibrated and the binary label uses a fixed `0.5` threshold. Risk bands are presentation-only; use the service for retention prioritization, not automated adverse decisions.
- **Graceful degradation:** prediction persistence is best-effort, so scoring can succeed while PostgreSQL is down; monitor `/ready` and persistence failure logs when database availability matters.

## Suggested workflow

1. **Understand the data** in `notebooks/` and `docs/eda_report.md`, then start feature work from the data dictionary in `docs/data_dictionary.md`.
2. **Build on the feature pipeline** in `src/churn_prediction/features.py`; keep split-first preprocessing inside the scikit-learn `Pipeline` so training folds remain isolated.
3. **Tune and compare models** with `src/churn_prediction/train.py` using cross-validation and metrics that reflect the business goal (for example recall, PR-AUC, and ROC-AUC on likely churners, not accuracy alone). Review the tuned comparison in [`docs/model_comparison.md`](docs/model_comparison.md).
4. **Track and register runs** with MLflow via `train.py`; inspect the experiment and `champion` model version in the local `mlflow.db` store (see [`docs/mlflow_tracking.md`](docs/mlflow_tracking.md)). Never commit the local store or artifacts.
5. **Save artifacts** such as the fitted preprocessing + model pipeline in `models/`.
6. **Evaluate and explain** the final model with `evaluate.py` and `explain.py`, serve predictions with `predict.py` / `api.py` (see [`docs/api.md`](docs/api.md)), and explore or score customers interactively with `dashboard.py` (see [`docs/dashboard.md`](docs/dashboard.md)). Configure `DATABASE_URL` and start PostgreSQL (see [`docs/database.md`](docs/database.md)), or run the complete containerized stack with `docker compose up --build -d` (see [`docs/docker.md`](docs/docker.md)), to persist prediction requests, history, and outcomes. Use `GET /metrics`, `GET /monitoring/summary`, and `POST /monitoring/outcomes` for latency/error/drift/performance observability (see [`docs/monitoring.md`](docs/monitoring.md)).
7. **Add tests** for critical data rules and transformations before relying on the model.
8. **Update this README** and the roadmap whenever a phase is completed.

## Commit and push workflow

- Commit after each completed phase (or smaller logical change) with a meaningful message.
- Push to `origin/main` after each commit and verify the remote commit matches the local commit.
- Review `git status` and the staged diff before committing.
- Never commit raw or processed datasets, secrets, credentials, virtual environments, or large model artifacts; `.gitignore` covers these paths.

## Project conventions

- Keep `data/raw/` immutable; regenerate `interim/` and `processed/` data from code.
- Keep notebooks focused on exploration and storytelling; keep production logic in `src/`.
- Never commit datasets, model binaries, virtual environments, or `.env` files; see `.gitignore`.
- Pin exact package versions in `requirements.txt` once you move beyond the starter scaffold for reproducible environments.
- Optimize for the cost of false positives and false negatives in churn outreach, not accuracy alone.
