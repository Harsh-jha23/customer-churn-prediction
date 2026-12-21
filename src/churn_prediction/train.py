"""Model training, cross-validation tuning, comparison, and persistence."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import (
    CV_FOLDS,
    EDA_FIGURES_DIR,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_REGISTERED_MODEL_NAME,
    MODELS_DIR,
    PRIMARY_METRIC,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from .data import clean_telco_churn, load_raw_data
from .evaluate import METRIC_NAMES, evaluate_model, plot_model_comparison
from .features import FEATURE_COLUMNS, build_model_pipeline, split_train_test
from .tracking import log_training_results

MODEL_NAMES = ("Logistic Regression", "Decision Tree", "Random Forest", "XGBoost")
MODEL_ARTIFACT_NAME = "churn_model.joblib"
MODEL_COMPARISON_FIGURE = EDA_FIGURES_DIR / "08_model_comparison.png"
SCORING_METRICS = {metric: metric for metric in METRIC_NAMES}


def compute_scale_pos_weight(y_train: pd.Series) -> float:
    """Return the negative-to-positive class ratio for XGBoost.

    This ratio is computed from the training split only and is equivalent to
    balancing the positive class weight against the majority class.
    """
    target = pd.Series(y_train)
    positives = int((target == 1).sum())
    negatives = int((target == 0).sum())
    invalid = int(((target != 0) & (target != 1)).sum())
    if invalid or positives == 0 or negatives == 0:
        raise ValueError("Both binary classes (0 and 1) are required to compute scale_pos_weight.")
    return negatives / positives


def build_candidate_models(
    random_state: int = RANDOM_STATE,
    scale_pos_weight: float = 1.0,
) -> dict[str, Pipeline]:
    """Return unfitted preprocessing + estimator pipelines for the candidates.

    The linear and tree models use ``class_weight="balanced"`` and XGBoost uses
    ``scale_pos_weight`` to account for the 26.5% churn rate found during EDA.
    Callers should pass the training-split class ratio for XGBoost; the default
    of ``1.0`` is intended only for standalone construction and inspection.
    """
    return {
        "Logistic Regression": build_model_pipeline(
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            )
        ),
        "Decision Tree": build_model_pipeline(
            DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=20,
                class_weight="balanced",
                random_state=random_state,
            )
        ),
        "Random Forest": build_model_pipeline(
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            )
        ),
        "XGBoost": build_model_pipeline(
            XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=1,
                scale_pos_weight=scale_pos_weight,
                tree_method="hist",
                eval_metric="logloss",
                n_jobs=-1,
                random_state=random_state,
            )
        ),
    }


def build_param_grids() -> dict[str, dict[str, list[object]]]:
    """Return the cross-validation hyperparameter grids for each candidate model."""
    return {
        "Logistic Regression": {
            # scikit-learn >=1.10 uses alpha = 1 / C for L2 regularization.
            "model__alpha": [0.01, 0.1, 1.0, 10.0],
        },
        "Decision Tree": {
            "model__criterion": ["gini", "entropy"],
            "model__max_depth": [4, 6, 8, None],
            "model__min_samples_leaf": [10, 20, 40],
        },
        "Random Forest": {
            "model__max_depth": [None, 8, 14],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", "log2"],
        },
        "XGBoost": {
            "model__max_depth": [3, 4, 6],
            "model__learning_rate": [0.05, 0.1],
            "model__n_estimators": [150, 300],
            "model__subsample": [0.8, 1.0],
            "model__min_child_weight": [1, 5],
        },
    }


def tune_model(
    pipeline: Pipeline,
    param_grid: dict[str, list[object]],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
    scoring: str = PRIMARY_METRIC,
    n_jobs: int = 1,
) -> GridSearchCV:
    """Tune one preprocessing + estimator pipeline with stratified k-fold CV.

    The entire pipeline is cross-validated, so imputers, encoders, and scalers
    are fitted inside each training fold and never see the validation fold.
    Multiple metrics are recorded, and the search refits on the full training
    set using the parameter setting that maximizes ``scoring``.
    """
    if scoring not in SCORING_METRICS:
        raise KeyError(
            f"Scoring metric '{scoring}' was not found; available metrics: {list(SCORING_METRICS)}"
        )

    cross_validation = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=random_state,
    )
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=SCORING_METRICS,
        refit=scoring,
        cv=cross_validation,
        n_jobs=n_jobs,
        error_score="raise",
    )
    search.fit(x_train, y_train)
    return search


def train_and_compare_models(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    cv_folds: int = CV_FOLDS,
    param_grids: dict[str, dict[str, list[object]]] | None = None,
    n_jobs: int = 1,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Pipeline],
    dict[str, dict[str, object]],
]:
    """Tune all candidates with cross-validation and compare them on test data.

    The data is split once with stratification. Each pipeline is tuned with
    ``cv_folds``-fold stratified cross-validation on ``X_train`` (preprocessing
    included in every fold), refit on all of ``X_train``, and then evaluated
    once on ``X_test`` for reporting. Model selection should use
    ``cv_results`` rather than the held-out test table to avoid test leakage.

    Returns:
        ``(cv_results, test_results, fitted_models, best_params)`` where
        ``cv_results`` contains mean CV metrics and ``*_std`` columns,
        ``test_results`` contains held-out test metrics, ``fitted_models`` maps
        model names to refitted pipelines, and ``best_params`` maps model names
        to their selected hyperparameters.
    """
    x_train, x_test, y_train, y_test = split_train_test(
        df,
        target=target,
        test_size=test_size,
        random_state=random_state,
    )

    scale_pos_weight = compute_scale_pos_weight(y_train)
    candidates = build_candidate_models(
        random_state=random_state,
        scale_pos_weight=scale_pos_weight,
    )
    grids = build_param_grids() if param_grids is None else param_grids
    missing_grids = [name for name in candidates if name not in grids]
    if missing_grids:
        raise KeyError(f"Missing parameter grids for models: {missing_grids}")

    cv_rows = []
    test_rows = []
    fitted_models: dict[str, Pipeline] = {}
    best_params: dict[str, dict[str, object]] = {}

    for model_name, pipeline in candidates.items():
        search = tune_model(
            pipeline,
            param_grid=grids[model_name],
            x_train=x_train,
            y_train=y_train,
            cv_folds=cv_folds,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        best_index = search.best_index_
        cv_row: dict[str, object] = {"model": model_name}
        for metric in METRIC_NAMES:
            cv_row[metric] = float(search.cv_results_[f"mean_test_{metric}"][best_index])
            cv_row[f"{metric}_std"] = float(search.cv_results_[f"std_test_{metric}"][best_index])
        cv_rows.append(cv_row)

        best_pipeline = search.best_estimator_
        test_metrics = evaluate_model(best_pipeline, x_test, y_test)
        test_rows.append({"model": model_name, **test_metrics})
        fitted_models[model_name] = best_pipeline
        best_params[model_name] = dict(search.best_params_)

    cv_columns = [
        "model",
        *METRIC_NAMES,
        *(f"{metric}_std" for metric in METRIC_NAMES),
    ]
    cv_results = pd.DataFrame(cv_rows, columns=cv_columns).set_index("model")
    test_results = pd.DataFrame(
        test_rows,
        columns=["model", *METRIC_NAMES],
    ).set_index("model")
    return cv_results, test_results, fitted_models, best_params


def select_best_model(
    results: pd.DataFrame,
    metric: str = PRIMARY_METRIC,
) -> str:
    """Return the model name with the highest score for ``metric``."""
    if metric not in results.columns:
        raise KeyError(
            f"Metric '{metric}' was not found; available metrics: {list(results.columns)}"
        )
    if results.empty:
        raise ValueError("Cannot select a best model from empty results.")
    return str(results[metric].idxmax())


def save_model(model: Pipeline, path: str | Path) -> Path:
    """Persist a fitted pipeline to disk with joblib compression."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination, compress=3)
    return destination


def _build_input_example(df: pd.DataFrame) -> pd.DataFrame:
    """Return a small raw-feature frame for MLflow signature inference."""
    return df.loc[:, list(FEATURE_COLUMNS)].head(2).copy()


def _format_params(params: dict[str, object]) -> str:
    """Format sklearn pipeline parameters without the ``model__`` prefix."""
    return ", ".join(f"{name.removeprefix('model__')}={value!r}" for name, value in params.items())


def train_model(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
    models_dir: Path = MODELS_DIR,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    metric: str = PRIMARY_METRIC,
    cv_folds: int = CV_FOLDS,
    param_grids: dict[str, dict[str, list[object]]] | None = None,
    n_jobs: int = 1,
    track_mlflow: bool = True,
    mlflow_tracking_uri: str | Path | None = None,
    mlflow_experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    mlflow_artifact_location: str | Path | None = None,
    registered_model_name: str = MLFLOW_REGISTERED_MODEL_NAME,
    chart_path: str | Path | None = None,
) -> Path:
    """Tune the candidate models, select the best by CV, and save its pipeline.

    Selection uses the cross-validation score for ``metric`` (ROC-AUC by
    default) on the training split; held-out test metrics are not used to pick
    the winner. The returned artifact is a fitted preprocessing + estimator
    pipeline. When ``track_mlflow`` is true (the default), all candidate runs
    are logged to MLflow and the selected best model is registered in the
    Model Registry. Pass ``track_mlflow=False`` for isolated offline tests.
    """
    cv_results, test_results, fitted_models, best_params = train_and_compare_models(
        df,
        target=target,
        test_size=test_size,
        random_state=random_state,
        cv_folds=cv_folds,
        param_grids=param_grids,
        n_jobs=n_jobs,
    )
    best_model_name = select_best_model(cv_results, metric=metric)
    artifact_path = save_model(
        fitted_models[best_model_name],
        Path(models_dir) / MODEL_ARTIFACT_NAME,
    )
    if track_mlflow:
        log_training_results(
            cv_results,
            test_results,
            fitted_models,
            best_params,
            best_model_name,
            chart_path=chart_path,
            input_example=_build_input_example(df),
            tracking_uri=mlflow_tracking_uri,
            experiment_name=mlflow_experiment_name,
            artifact_location=mlflow_artifact_location,
            registered_model_name=registered_model_name,
            cv_folds=cv_folds,
            random_state=random_state,
            test_size=test_size,
            primary_metric=metric,
        )
    return artifact_path


def main() -> None:
    """Tune and compare all candidate models on the local IBM churn dataset."""
    df = clean_telco_churn(load_raw_data())
    cv_results, test_results, fitted_models, best_params = train_and_compare_models(df)

    print(f"{CV_FOLDS}-fold cross-validation results on training data (positive class = Churn):")
    print(cv_results[[*METRIC_NAMES, f"{PRIMARY_METRIC}_std"]].round(4).to_string())
    print("\nSelected hyperparameters by CV ROC-AUC:")
    for model_name, params in best_params.items():
        print(f"  {model_name}: {_format_params(params)}")

    print("\nHeld-out test results for tuned models (positive class = Churn):")
    print(test_results.round(4).to_string())

    best_model_name = select_best_model(cv_results)
    print(f"\nBest model by CV {PRIMARY_METRIC}: {best_model_name}")
    print(f"Best hyperparameters: {_format_params(best_params[best_model_name])}")

    artifact_path = save_model(
        fitted_models[best_model_name],
        MODELS_DIR / MODEL_ARTIFACT_NAME,
    )
    figure_path = plot_model_comparison(test_results, MODEL_COMPARISON_FIGURE)
    tracking = log_training_results(
        cv_results,
        test_results,
        fitted_models,
        best_params,
        best_model_name,
        chart_path=figure_path,
        input_example=_build_input_example(df),
    )

    print(f"Saved best pipeline: {artifact_path}")
    print(f"Saved comparison chart: {figure_path}")
    print(f"\nMLflow tracking URI: {tracking.tracking_uri}")
    print(f"MLflow experiment: {tracking.experiment_name} (id={tracking.experiment_id})")
    for model_name, run_id in tracking.run_ids.items():
        marker = " (best)" if model_name == tracking.best_model_name else ""
        print(f"  {model_name}{marker}: run_id={run_id}")
    print(
        f"Registered model: {tracking.registered_model_name} "
        f"version {tracking.registered_model_version} "
        f"(alias: {tracking.registered_model_alias})"
    )
    print(f"Registered model URI: {tracking.model_uri}")


if __name__ == "__main__":
    main()
