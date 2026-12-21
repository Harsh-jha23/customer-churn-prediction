"""MLflow experiment tracking and model registry integration."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient

from .config import (
    CV_FOLDS,
    DATASET_NAME,
    MLFLOW_ARTIFACT_DIR,
    MLFLOW_BEST_MODEL_ALIAS,
    MLFLOW_DB_PATH,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_REGISTERED_MODEL_NAME,
    PRIMARY_METRIC,
    RANDOM_STATE,
    TEST_SIZE,
)
from .evaluate import METRIC_NAMES

MODEL_ARTIFACT_NAME = "model"
MODEL_SERIALIZATION_FORMAT = "cloudpickle"


@dataclass(frozen=True)
class MlflowTrackingResult:
    """Summary of an MLflow experiment run group and registered best model."""

    tracking_uri: str
    experiment_id: str
    experiment_name: str
    run_ids: dict[str, str]
    logged_model_uris: dict[str, str]
    best_model_name: str
    registered_model_name: str
    registered_model_version: str
    registered_model_alias: str
    model_uri: str


def resolve_tracking_uri(tracking_uri: str | Path | None = None) -> str:
    """Resolve the MLflow tracking URI.

    Priority: explicit argument, ``MLFLOW_TRACKING_URI`` environment variable,
    then the project-local SQLite database at ``mlflow.db``.
    """
    if tracking_uri is not None:
        if isinstance(tracking_uri, Path):
            return f"sqlite:///{tracking_uri.resolve().as_posix()}"
        uri = str(tracking_uri).strip()
        if not uri:
            raise ValueError("tracking_uri cannot be an empty string.")
        return uri

    environment_value = os.environ.get("MLFLOW_TRACKING_URI")
    if environment_value:
        return environment_value
    return f"sqlite:///{MLFLOW_DB_PATH.resolve().as_posix()}"


def configure_mlflow(
    tracking_uri: str | Path | None = None,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    artifact_location: str | Path | None = None,
) -> str:
    """Configure MLflow and return the active experiment id.

    A local SQLite store is used by default so both tracking and the model
    registry work without a separate server. If the experiment does not exist,
    it is created with the supplied artifact location, or the project-local
    ``mlartifacts/`` directory for local SQLite backends.
    """
    if not isinstance(experiment_name, str) or not experiment_name.strip():
        raise ValueError("experiment_name must be a non-empty string.")

    resolved_uri = resolve_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(resolved_uri)
    client = MlflowClient(tracking_uri=resolved_uri)

    existing = client.get_experiment_by_name(experiment_name)
    if existing is not None and existing.lifecycle_stage != "deleted":
        experiment_id = existing.experiment_id
    else:
        if artifact_location is not None:
            artifact_uri = Path(artifact_location).resolve().as_uri()
        elif resolved_uri.startswith("sqlite:"):
            artifact_uri = MLFLOW_ARTIFACT_DIR.resolve().as_uri()
        else:
            artifact_uri = None
        experiment_id = client.create_experiment(
            experiment_name,
            artifact_location=artifact_uri,
            tags={
                "project": "customer-churn-prediction",
                "dataset": DATASET_NAME,
            },
        )

    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


def _normalize_param_value(value: Any) -> str:
    """Convert a hyperparameter value to the string MLflow accepts."""
    if value is None:
        return "None"
    if isinstance(value, bool):
        return str(value)
    return str(value)


def _validate_tracking_inputs(
    cv_results: pd.DataFrame,
    test_results: pd.DataFrame,
    fitted_models: Mapping[str, object],
    best_params: Mapping[str, Mapping[str, object]],
    best_model_name: str,
    chart_path: str | Path | None,
    input_example: pd.DataFrame | None,
) -> list[str]:
    """Validate result tables and return the model names to log."""
    if not isinstance(cv_results, pd.DataFrame) or cv_results.empty:
        raise ValueError("cv_results must be a non-empty DataFrame indexed by model name.")
    if not isinstance(test_results, pd.DataFrame) or test_results.empty:
        raise ValueError("test_results must be a non-empty DataFrame indexed by model name.")
    if not isinstance(fitted_models, Mapping) or not fitted_models:
        raise ValueError("fitted_models must map model names to fitted pipelines.")
    if not isinstance(best_params, Mapping):
        raise TypeError("best_params must map model names to parameter dictionaries.")

    model_names = [str(name) for name in cv_results.index]
    known_metrics = set(METRIC_NAMES)
    for table_name, table in (("cv_results", cv_results), ("test_results", test_results)):
        missing_metrics = sorted(known_metrics - set(table.columns))
        if missing_metrics:
            raise ValueError(f"{table_name} is missing metric columns: {missing_metrics}")
    if best_model_name not in model_names:
        raise ValueError(f"best_model_name {best_model_name!r} is not present in cv_results.")
    if best_model_name not in fitted_models:
        raise KeyError(f"Missing fitted pipeline for {best_model_name!r}.")
    if best_model_name not in best_params:
        raise KeyError(f"Missing best parameters for {best_model_name!r}.")

    for model_name in model_names:
        if model_name not in test_results.index:
            raise KeyError(f"Missing test metrics for model {model_name!r}.")
        if model_name not in fitted_models:
            raise KeyError(f"Missing fitted pipeline for model {model_name!r}.")
        if model_name not in best_params:
            raise KeyError(f"Missing best parameters for model {model_name!r}.")

    if chart_path is not None:
        chart = Path(chart_path)
        if not chart.is_file():
            raise FileNotFoundError(f"Comparison chart not found at {chart}.")
    if input_example is not None:
        if not isinstance(input_example, pd.DataFrame):
            raise TypeError("input_example must be a pandas DataFrame when provided.")
        if input_example.empty:
            raise ValueError("input_example must contain at least one row when provided.")

    return model_names


def log_training_results(
    cv_results: pd.DataFrame,
    test_results: pd.DataFrame,
    fitted_models: Mapping[str, object],
    best_params: Mapping[str, Mapping[str, object]],
    best_model_name: str,
    *,
    chart_path: str | Path | None = None,
    input_example: pd.DataFrame | None = None,
    tracking_uri: str | Path | None = None,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    artifact_location: str | Path | None = None,
    registered_model_name: str = MLFLOW_REGISTERED_MODEL_NAME,
    registered_model_alias: str = MLFLOW_BEST_MODEL_ALIAS,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
    test_size: float = TEST_SIZE,
    primary_metric: str = PRIMARY_METRIC,
) -> MlflowTrackingResult:
    """Log each candidate model run and register the best pipeline in MLflow.

    Every candidate gets its own run in the experiment with its selected
    hyperparameters, cross-validation mean/std metrics, held-out test metrics,
    metadata tags, and a logged scikit-learn pipeline artifact. The CV-selected
    best pipeline is also registered as a new version of
    ``registered_model_name`` and promoted with the ``registered_model_alias``
    alias. The comparison chart is attached to the best run.
    """
    model_names = _validate_tracking_inputs(
        cv_results,
        test_results,
        fitted_models,
        best_params,
        best_model_name,
        chart_path,
        input_example,
    )
    if not isinstance(registered_model_name, str) or not registered_model_name.strip():
        raise ValueError("registered_model_name must be a non-empty string.")

    resolved_uri = resolve_tracking_uri(tracking_uri)
    experiment_id = configure_mlflow(
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        artifact_location=artifact_location,
    )
    client = MlflowClient(tracking_uri=resolved_uri)

    run_ids: dict[str, str] = {}
    logged_model_uris: dict[str, str] = {}
    registered_version: str | None = None
    best_model_uri: str | None = None

    for model_name in model_names:
        is_best = model_name == best_model_name
        params: dict[str, str] = {
            "model_name": model_name,
            "selection_metric": primary_metric,
            "cv_folds": _normalize_param_value(cv_folds),
            "test_size": _normalize_param_value(test_size),
            "random_state": _normalize_param_value(random_state),
        }
        for parameter, value in best_params[model_name].items():
            params[parameter.removeprefix("model__")] = _normalize_param_value(value)

        metrics: dict[str, float] = {}
        for metric in METRIC_NAMES:
            metrics[f"cv_{metric}"] = float(cv_results.loc[model_name, metric])
            std_column = f"{metric}_std"
            if std_column in cv_results.columns:
                metrics[f"cv_{metric}_std"] = float(cv_results.loc[model_name, std_column])
            metrics[f"test_{metric}"] = float(test_results.loc[model_name, metric])

        tags = {
            "model_name": model_name,
            "dataset": DATASET_NAME,
            "selection_metric": primary_metric,
            "is_best_model": str(is_best).lower(),
        }

        with mlflow.start_run(
            experiment_id=experiment_id,
            run_name=model_name,
            tags=tags,
        ) as run:
            run_id = run.info.run_id
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)

            model_info = mlflow.sklearn.log_model(
                sk_model=fitted_models[model_name],
                name=MODEL_ARTIFACT_NAME,
                registered_model_name=registered_model_name if is_best else None,
                input_example=input_example,
                serialization_format=MODEL_SERIALIZATION_FORMAT,
            )
            logged_model_uris[model_name] = str(model_info.model_uri)
            run_ids[model_name] = run_id

            if is_best:
                version = getattr(model_info, "registered_model_version", None)
                if version is None:
                    raise RuntimeError(
                        "MLflow did not return a registered model version for the best model."
                    )
                registered_version = str(version)
                best_model_uri = f"models:/{registered_model_name}/{registered_version}"
                mlflow.set_tag("registered_model_name", registered_model_name)
                mlflow.set_tag("registered_model_version", registered_version)
                mlflow.set_tag("registered_model_alias", registered_model_alias)

                client.update_model_version(
                    registered_model_name,
                    registered_version,
                    description=(
                        f"CV-selected {best_model_name} churn pipeline "
                        f"(cv_{primary_metric}="
                        f"{float(cv_results.loc[model_name, primary_metric]):.6f})."
                    ),
                )
                client.set_model_version_tag(
                    registered_model_name,
                    registered_version,
                    "model_family",
                    best_model_name,
                )
                client.set_model_version_tag(
                    registered_model_name,
                    registered_version,
                    "selection_metric",
                    primary_metric,
                )
                client.set_model_version_tag(
                    registered_model_name,
                    registered_version,
                    f"cv_{primary_metric}",
                    f"{float(cv_results.loc[model_name, primary_metric]):.6f}",
                )
                client.set_model_version_tag(
                    registered_model_name,
                    registered_version,
                    "source_run_id",
                    run_id,
                )
                client.set_registered_model_alias(
                    registered_model_name,
                    registered_model_alias,
                    registered_version,
                )

                if chart_path is not None:
                    mlflow.log_artifact(str(chart_path), artifact_path="figures")

    if registered_version is None or best_model_uri is None:
        raise RuntimeError("Best model was not registered in the MLflow Model Registry.")

    return MlflowTrackingResult(
        tracking_uri=resolved_uri,
        experiment_id=experiment_id,
        experiment_name=experiment_name,
        run_ids=run_ids,
        logged_model_uris=logged_model_uris,
        best_model_name=best_model_name,
        registered_model_name=registered_model_name,
        registered_model_version=registered_version,
        registered_model_alias=registered_model_alias,
        model_uri=best_model_uri,
    )
