"""Model training, comparison, and persistence entry points."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .config import (
    EDA_FIGURES_DIR,
    MODELS_DIR,
    PRIMARY_METRIC,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from .data import clean_telco_churn, load_raw_data
from .evaluate import METRIC_NAMES, evaluate_model, plot_model_comparison
from .features import build_model_pipeline, split_train_test

MODEL_NAMES = ("Logistic Regression", "Decision Tree", "Random Forest")
MODEL_ARTIFACT_NAME = "churn_model.joblib"
MODEL_COMPARISON_FIGURE = EDA_FIGURES_DIR / "08_model_comparison.png"


def build_candidate_models(
    random_state: int = RANDOM_STATE,
) -> dict[str, Pipeline]:
    """Return unfitted preprocessing + estimator pipelines for the baselines.

    All three models use ``class_weight="balanced"`` to account for the 26.5%
    churn rate found during EDA. Hyperparameters are fixed in advance so the
    comparison is reproducible and does not tune on the test set.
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
    }


def train_and_compare_models(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Train all candidate models and compare them on the held-out test set.

    The data is split once with stratification. Each pipeline fits its
    preprocessing steps on ``X_train`` only, then predicts on ``X_test``.

    Returns:
        ``(results, fitted_models)`` where ``results`` has one row per model
        and columns ``precision``, ``recall``, ``f1``, and ``roc_auc``.
    """
    x_train, x_test, y_train, y_test = split_train_test(
        df,
        target=target,
        test_size=test_size,
        random_state=random_state,
    )

    rows = []
    fitted_models: dict[str, Pipeline] = {}
    for model_name, pipeline in build_candidate_models(random_state=random_state).items():
        pipeline.fit(x_train, y_train)
        metrics = evaluate_model(pipeline, x_test, y_test)
        rows.append({"model": model_name, **metrics})
        fitted_models[model_name] = pipeline

    results = pd.DataFrame(rows, columns=["model", *METRIC_NAMES]).set_index("model")
    return results, fitted_models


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


def train_model(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
    models_dir: Path = MODELS_DIR,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    metric: str = PRIMARY_METRIC,
) -> Path:
    """Train the candidate models, select the best one, and save its pipeline.

    Selection uses ``metric`` (ROC-AUC by default) on the held-out test set.
    The returned artifact is a fitted preprocessing + estimator pipeline.
    """
    results, fitted_models = train_and_compare_models(
        df,
        target=target,
        test_size=test_size,
        random_state=random_state,
    )
    best_model_name = select_best_model(results, metric=metric)
    return save_model(
        fitted_models[best_model_name],
        Path(models_dir) / MODEL_ARTIFACT_NAME,
    )


def main() -> None:
    """Train and compare all models on the local IBM churn dataset."""
    df = clean_telco_churn(load_raw_data())
    results, fitted_models = train_and_compare_models(df)

    print("Test-set model comparison (positive class = Churn):")
    print(results.round(4).to_string())

    best_model_name = select_best_model(results)
    print(f"\nBest model by {PRIMARY_METRIC}: {best_model_name}")

    artifact_path = save_model(
        fitted_models[best_model_name],
        MODELS_DIR / MODEL_ARTIFACT_NAME,
    )
    figure_path = plot_model_comparison(results, MODEL_COMPARISON_FIGURE)
    print(f"Saved best pipeline: {artifact_path}")
    print(f"Saved comparison chart: {figure_path}")


if __name__ == "__main__":
    main()
