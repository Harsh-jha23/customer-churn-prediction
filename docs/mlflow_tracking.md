# MLflow Experiment Tracking and Model Registry

This project uses MLflow to track every tuned candidate model and to version the cross-validation-selected churn pipeline. The integration lives in [`src/churn_prediction/tracking.py`](../src/churn_prediction/tracking.py) and is called automatically by [`src/churn_prediction/train.py`](../src/churn_prediction/train.py).

## Local backend

By default MLflow stores everything locally under the project root:

- **Tracking and registry database:** `mlflow.db` (SQLite)
- **Artifacts:** `mlartifacts/`
- **Experiment name:** `telco-churn-model-selection`
- **Registered model:** `telco-churn-classifier`
- **Best-model alias:** `champion`

The database and artifact directory are **git-ignored**. No MLflow store, model binary, or run artifact is committed. The tracking URI can be overridden with the `MLFLOW_TRACKING_URI` environment variable or the `tracking_uri` / `mlflow_tracking_uri` arguments when calling the Python API.

A local SQLite backend is used instead of the legacy file store so both tracking and the MLflow Model Registry work without running a separate server.

## What gets logged

Each call to `python -m churn_prediction.train` creates a fresh experiment run for each candidate model:

- **Run name:** the candidate name — `Logistic Regression`, `Decision Tree`, `Random Forest`, or `XGBoost`.
- **Parameters:** `model_name`, `selection_metric`, `cv_folds`, `test_size`, `random_state`, and the selected hyperparameters for that candidate (without the scikit-learn `model__` prefix).
- **Metrics:** `cv_<metric>` means, `cv_<metric>_std` standard deviations, and `test_<metric>` held-out scores for precision, recall, F1-score, `average_precision` (PR-AUC), and `roc_auc`.
- **Tags:** `project`, `dataset`, `model_name`, `selection_metric`, and `is_best_model`.
- **Model artifact:** the complete fitted preprocessing + estimator `scikit-learn` `Pipeline` logged under the `model` artifact path, with an inferred input/output signature and a raw-feature `input_example`.

The comparison chart (`docs/figures/08_model_comparison.png`) is attached under `figures/` on the best run only.

Model selection remains unchanged: hyperparameters and the winning model are chosen from cross-validation ROC-AUC on the training split. Held-out test metrics are logged for reporting only and never influence which pipeline is registered or promoted.

## Model Registry

Only the CV-selected best pipeline is registered. Each training run adds a new version of `telco-churn-classifier` and moves the `champion` alias to that version:

- The new model version is linked to the best run and stores `model_family`, `selection_metric`, `cv_roc_auc`, and `source_run_id` tags plus a description with the selected CV score.
- The `champion` alias always points at the most recent CV-selected model version; older versions remain available for rollback and comparison.
- The best model URI is `models:/telco-churn-classifier/<version>`, and the alias URI is `models:/telco-churn-classifier@champion`.
- The best run carries `registered_model_name`, `registered_model_version`, and `registered_model_alias` tags linking it to the registry version.

MLflow `sklearn` pipelines are logged with the `cloudpickle` serialization format so the complete custom preprocessing + estimator pipeline can be loaded directly with `mlflow.sklearn.load_model()`.

## Inspecting runs

Run the pipeline from the project root:

```powershell
# Windows (PowerShell)
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m churn_prediction.train
```

Launch the MLflow UI to browse the experiment, runs, artifacts, and registered model versions:

```powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri "sqlite:///mlflow.db" --default-artifact-root "mlartifacts" --port 5000
```

On macOS/Linux:

```bash
PYTHONPATH=src .venv/bin/python -m churn_prediction.train
.venv/bin/mlflow ui --backend-store-uri "sqlite:///mlflow.db" --default-artifact-root "mlartifacts" --port 5000
```

Then open <http://127.0.0.1:5000>. A run can also be inspected programmatically:

```python
from mlflow.tracking import MlflowClient

client = MlflowClient(tracking_uri="sqlite:///mlflow.db")
experiment = client.get_experiment_by_name("telco-churn-model-selection")
runs = client.search_runs([experiment.experiment_id])
champion = client.get_model_version_by_alias("telco-churn-classifier", "champion")
print(champion.name, champion.version, champion.run_id)
```

## Reproduce checks

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest tests\test_tracking.py tests\test_train.py
```

`tests/test_tracking.py` uses isolated temporary SQLite stores to verify experiment/run creation, parameters, metrics, tags, artifact logging, model reload equivalence, registry versioning, alias promotion, input validation, and the `train_model` integration without touching the project-local `mlflow.db`.
