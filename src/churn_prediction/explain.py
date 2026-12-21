"""SHAP explainability for global feature importance and individual predictions."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .config import EDA_FIGURES_DIR, MODELS_DIR
from .data import clean_telco_churn, load_raw_data
from .features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, split_train_test
from .train import MODEL_ARTIFACT_NAME

DEFAULT_MODEL_PATH = MODELS_DIR / MODEL_ARTIFACT_NAME
SHAP_GLOBAL_IMPORTANCE_FIGURE = EDA_FIGURES_DIR / "09_shap_global_importance.png"
SHAP_SUMMARY_FIGURE = EDA_FIGURES_DIR / "10_shap_beeswarm.png"
SHAP_HIGH_RISK_FIGURE = EDA_FIGURES_DIR / "11_shap_waterfall_high_risk.png"
SHAP_LOW_RISK_FIGURE = EDA_FIGURES_DIR / "12_shap_waterfall_low_risk.png"


def _select_feature_frame(x_data: pd.DataFrame) -> pd.DataFrame:
    """Validate and select raw customer feature columns for explanation."""
    if not isinstance(x_data, pd.DataFrame):
        raise TypeError("x_data must be a pandas DataFrame with customer features.")
    if x_data.empty:
        raise ValueError("x_data must contain at least one customer row.")
    missing = [column for column in FEATURE_COLUMNS if column not in x_data.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    return x_data.loc[:, list(FEATURE_COLUMNS)].copy()


def _pipeline_components(pipeline: object) -> tuple[object, XGBClassifier]:
    """Return the fitted preprocessor and XGBoost estimator from a pipeline."""
    if not isinstance(pipeline, Pipeline):
        raise TypeError("pipeline must be a scikit-learn Pipeline.")
    if "preprocessor" not in pipeline.named_steps or "model" not in pipeline.named_steps:
        raise ValueError("pipeline must contain 'preprocessor' and 'model' steps.")
    model = pipeline.named_steps["model"]
    if not isinstance(model, XGBClassifier):
        raise TypeError("SHAP TreeExplainer currently expects the selected XGBoost model.")
    return pipeline.named_steps["preprocessor"], model


def _source_feature_groups(preprocessor: object) -> tuple[list[str], list[list[int]]]:
    """Map processed one-hot/scaled columns back to the 19 original features."""
    processed_names = [str(name) for name in preprocessor.get_feature_names_out()]
    indices_by_source: dict[str, list[int]] = {}

    for index, processed_name in enumerate(processed_names):
        if "__" not in processed_name:
            raise ValueError(f"Unexpected processed feature name: {processed_name!r}")
        prefix, feature_part = processed_name.split("__", 1)
        if prefix == "num":
            source_feature = feature_part
        elif prefix == "cat":
            matches = [
                feature
                for feature in CATEGORICAL_FEATURES
                if feature_part.startswith(f"{feature}_")
            ]
            if not matches:
                raise ValueError(
                    f"Could not map processed categorical feature {processed_name!r} "
                    "to an original feature."
                )
            source_feature = max(matches, key=len)
        else:
            raise ValueError(f"Unexpected preprocessing branch in {processed_name!r}")

        if source_feature not in FEATURE_COLUMNS:
            raise ValueError(f"Unknown source feature {source_feature!r}")
        indices_by_source.setdefault(source_feature, []).append(index)

    source_names = [feature for feature in FEATURE_COLUMNS if feature in indices_by_source]
    unused = [feature for feature in FEATURE_COLUMNS if feature not in indices_by_source]
    if unused:
        raise ValueError(f"Processed output is missing source features: {unused}")
    groups = [indices_by_source[feature] for feature in source_names]
    return source_names, groups


def compute_shap_explanation(
    pipeline: Pipeline,
    x_data: pd.DataFrame,
    instance_names: list[str] | None = None,
) -> shap.Explanation:
    """Compute grouped SHAP values on the original 19 customer features.

    Tree SHAP values are computed on the 46 model-ready columns (scaled numeric
    features and one-hot indicators) in log-odds space, then one-hot columns
    belonging to the same original feature are summed. This preserves exact
    additivity: ``base_value + sum(grouped SHAP values)`` equals the model's
    raw margin prediction for each customer.

    Args:
        pipeline: Fitted preprocessing + XGBoost ``Pipeline``.
        x_data: Customer rows containing at least the raw feature columns.
        instance_names: Optional labels for rows in charts and summaries.

    Returns:
        A grouped ``shap.Explanation`` with shape ``(n_rows, 19)`` in log-odds.
    """
    features = _select_feature_frame(x_data)
    preprocessor, model = _pipeline_components(pipeline)

    transformed = np.asarray(preprocessor.transform(features))
    processed_names = [str(name) for name in preprocessor.get_feature_names_out()]
    source_names, index_groups = _source_feature_groups(preprocessor)

    explainer = shap.TreeExplainer(model, feature_names=processed_names)
    raw_explanation = explainer(transformed)
    raw_values = np.asarray(raw_explanation.values, dtype=float)
    if raw_values.ndim != 2 or raw_values.shape[1] != len(processed_names):
        raise ValueError(
            f"Unexpected SHAP value shape {raw_values.shape}; "
            f"expected ({len(features)}, {len(processed_names)})."
        )

    grouped_values = np.column_stack(
        [raw_values[:, indices].sum(axis=1) for indices in index_groups]
    )
    base_values = np.asarray(raw_explanation.base_values, dtype=float)
    if base_values.size == 1:
        base_values = np.full(len(features), float(base_values.reshape(-1)[0]))
    else:
        base_values = base_values.reshape(-1)
        if base_values.shape != (len(features),):
            raise ValueError(
                f"Unexpected SHAP base value shape {base_values.shape}; "
                f"expected ({len(features)},)."
            )

    if instance_names is None:
        instance_names = [str(value) for value in features.index]
    if len(instance_names) != len(features):
        raise ValueError("instance_names must match the number of customer rows.")

    return shap.Explanation(
        values=grouped_values,
        base_values=base_values,
        data=features.loc[:, source_names].to_numpy(dtype=object),
        instance_names=list(instance_names),
        feature_names=source_names,
        output_names="Churn log-odds",
    )


def global_feature_importance(explanation: shap.Explanation) -> pd.DataFrame:
    """Summarize global feature importance from grouped SHAP values.

    Returns a DataFrame sorted by descending ``mean_abs_shap`` with columns
    ``feature``, ``mean_abs_shap``, and ``mean_signed_shap``.
    """
    values = np.asarray(explanation.values, dtype=float)
    if values.ndim != 2:
        raise ValueError("explanation.values must be a 2D array.")
    feature_names = [str(name) for name in explanation.feature_names]
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": np.mean(np.abs(values), axis=0),
            "mean_signed_shap": np.mean(values, axis=0),
        }
    )
    return importance.sort_values(
        "mean_abs_shap",
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)


def individual_contributions(
    explanation: shap.Explanation,
    row_position: int,
    top_n: int | None = None,
) -> pd.DataFrame:
    """Return sorted original-feature SHAP contributions for one customer row."""
    values = np.asarray(explanation.values, dtype=float)
    if values.ndim != 2:
        raise ValueError("explanation.values must be a 2D array.")
    if not 0 <= row_position < values.shape[0]:
        raise IndexError("row_position is out of range for the explanation.")
    if top_n is not None and top_n <= 0:
        raise ValueError("top_n must be a positive integer when provided.")

    feature_names = [str(name) for name in explanation.feature_names]
    contributions = pd.DataFrame(
        {
            "feature": feature_names,
            "value": explanation.data[row_position],
            "shap_value": values[row_position],
        }
    )
    contributions["abs_shap_value"] = contributions["shap_value"].abs()
    contributions["direction"] = [
        "increases churn" if value > 0 else "decreases churn" if value < 0 else "neutral"
        for value in contributions["shap_value"]
    ]
    contributions = contributions.sort_values(
        "abs_shap_value",
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)
    if top_n is not None:
        contributions = contributions.head(top_n).reset_index(drop=True)
    return contributions


def explain_customer(pipeline: Pipeline, customer: pd.DataFrame) -> dict[str, object]:
    """Explain one customer's predicted churn risk in original-feature log-odds.

    Returns predicted label/probability, base and predicted log-odds, and a
    sorted DataFrame of per-feature SHAP contributions.
    """
    if not isinstance(customer, pd.DataFrame):
        raise TypeError("customer must be a pandas DataFrame with one row.")
    if len(customer) != 1:
        raise ValueError("customer must contain exactly one row.")

    features = _select_feature_frame(customer)
    explanation = compute_shap_explanation(pipeline, features)
    probabilities = np.asarray(pipeline.predict_proba(features), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("pipeline.predict_proba must return probabilities for both classes.")
    predicted_labels = np.asarray(pipeline.predict(features))
    base_log_odds = float(explanation.base_values[0])
    prediction_log_odds = float(base_log_odds + np.sum(explanation.values[0]))

    return {
        "predicted_label": int(predicted_labels[0]),
        "predicted_probability": float(probabilities[0, 1]),
        "base_log_odds": base_log_odds,
        "prediction_log_odds": prediction_log_odds,
        "contributions": individual_contributions(explanation, row_position=0),
    }


def plot_global_importance(
    importance: pd.DataFrame,
    output_path: str | Path,
    max_features: int | None = None,
    model_name: str = "XGBoost",
) -> Path:
    """Save a horizontal bar chart of mean absolute grouped SHAP values."""
    required = {"feature", "mean_abs_shap"}
    missing = sorted(required - set(importance.columns))
    if missing:
        raise ValueError(f"Missing columns for global importance plot: {missing}")
    if importance.empty:
        raise ValueError("Cannot plot an empty feature importance table.")
    if max_features is not None and max_features <= 0:
        raise ValueError("max_features must be a positive integer when provided.")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    plot_data = (
        importance.head(max_features) if max_features is not None else importance
    ).sort_values("mean_abs_shap", ascending=True)
    height = max(4.5, 0.34 * len(plot_data) + 1.4)

    figure, axis = plt.subplots(figsize=(10, height))
    bars = axis.barh(
        plot_data["feature"],
        plot_data["mean_abs_shap"],
        color="#4C78A8",
        height=0.7,
    )
    axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    axis.set_xlim(0.0, float(plot_data["mean_abs_shap"].max()) * 1.16)
    axis.set_xlabel("Mean |SHAP value| (log-odds contribution to churn)")
    axis.set_title(f"Global SHAP feature importance — {model_name}")
    axis.grid(axis="x", alpha=0.3)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)

    figure.tight_layout()
    figure.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return destination


def plot_global_beeswarm(
    explanation: shap.Explanation,
    output_path: str | Path,
    max_display: int = 12,
) -> Path:
    """Save a SHAP beeswarm plot showing global magnitude and direction."""
    if len(explanation) == 0:
        raise ValueError("Cannot plot an empty SHAP explanation.")
    if max_display <= 0:
        raise ValueError("max_display must be a positive integer.")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    figure = plt.gcf()
    figure.set_size_inches(10, 6.5)
    if figure.axes:
        figure.axes[0].set_title(
            "SHAP summary: direction and magnitude of churn drivers",
            loc="left",
            fontsize=12,
        )
        figure.axes[0].set_xlabel("SHAP value (log-odds contribution to churn)")
    figure.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close("all")
    return destination


def plot_customer_waterfall(
    explanation: shap.Explanation,
    row_position: int,
    output_path: str | Path,
    title: str | None = None,
    max_display: int = 10,
) -> Path:
    """Save a SHAP waterfall plot explaining one customer's prediction."""
    if not 0 <= row_position < len(explanation):
        raise IndexError("row_position is out of range for the explanation.")
    if max_display <= 0:
        raise ValueError("max_display must be a positive integer.")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    shap.plots.waterfall(
        explanation[row_position],
        max_display=max_display,
        show=False,
    )
    figure = plt.gcf()
    figure.set_size_inches(10, 6)
    if title:
        figure.suptitle(title, fontsize=12)
    figure.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close("all")
    return destination


def generate_explainability_artifacts(
    pipeline: Pipeline,
    x_data: pd.DataFrame,
    y_data: object | None = None,
    figures_dir: str | Path = EDA_FIGURES_DIR,
    model_name: str = "XGBoost",
) -> dict[str, object]:
    """Generate global and individual SHAP figures and summary tables.

    The highest- and lowest-risk rows in ``x_data`` are chosen deterministically
    for individual waterfall explanations. If ``y_data`` is supplied, the true
    outcome is included for those examples.
    """
    features = _select_feature_frame(x_data)
    explanation = compute_shap_explanation(pipeline, features)
    importance = global_feature_importance(explanation)
    probabilities = np.asarray(pipeline.predict_proba(features), dtype=float)[:, 1]
    predicted_labels = np.asarray(pipeline.predict(features))

    actual_labels: np.ndarray | None = None
    if y_data is not None:
        y_array = np.asarray(y_data)
        if y_array.ndim != 1 or len(y_array) != len(features):
            raise ValueError("y_data must be one-dimensional and aligned with x_data rows.")
        actual_labels = y_array.astype(int)

    high_risk_position = int(np.argmax(probabilities))
    low_risk_position = int(np.argmin(probabilities))
    destination_dir = Path(figures_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)

    figure_paths = {
        "global_importance": plot_global_importance(
            importance,
            destination_dir / SHAP_GLOBAL_IMPORTANCE_FIGURE.name,
            model_name=model_name,
        ),
        "summary_beeswarm": plot_global_beeswarm(
            explanation,
            destination_dir / SHAP_SUMMARY_FIGURE.name,
        ),
    }

    def example_payload(row_position: int) -> dict[str, object]:
        probability = float(probabilities[row_position])
        return {
            "row_position": row_position,
            "instance": str(explanation.instance_names[row_position]),
            "predicted_label": int(predicted_labels[row_position]),
            "predicted_probability": probability,
            "actual_label": (
                int(actual_labels[row_position]) if actual_labels is not None else None
            ),
            "base_log_odds": float(explanation.base_values[row_position]),
            "prediction_log_odds": float(
                explanation.base_values[row_position] + np.sum(explanation.values[row_position])
            ),
            "contributions": individual_contributions(explanation, row_position),
        }

    high_risk = example_payload(high_risk_position)
    low_risk = example_payload(low_risk_position)
    figure_paths["high_risk_waterfall"] = plot_customer_waterfall(
        explanation,
        high_risk_position,
        destination_dir / SHAP_HIGH_RISK_FIGURE.name,
        title=(
            f"High-risk customer {high_risk['instance']} — "
            f"predicted churn {high_risk['predicted_probability']:.1%}"
        ),
    )
    figure_paths["low_risk_waterfall"] = plot_customer_waterfall(
        explanation,
        low_risk_position,
        destination_dir / SHAP_LOW_RISK_FIGURE.name,
        title=(
            f"Low-risk customer {low_risk['instance']} — "
            f"predicted churn {low_risk['predicted_probability']:.1%}"
        ),
    )

    return {
        "explanation": explanation,
        "importance": importance,
        "probabilities": probabilities,
        "high_risk": high_risk,
        "low_risk": low_risk,
        "figure_paths": figure_paths,
    }


def main() -> None:
    """Generate SHAP explainability figures and summaries for the saved model."""
    if not DEFAULT_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Saved model not found at {DEFAULT_MODEL_PATH}. "
            "Run `python -m churn_prediction.train` before SHAP explainability."
        )

    df = clean_telco_churn(load_raw_data())
    _, x_test, _, y_test = split_train_test(df)
    pipeline = joblib.load(DEFAULT_MODEL_PATH)

    customers = df.loc[x_test.index, list(FEATURE_COLUMNS)].copy()
    customers.index = pd.Index(
        df.loc[x_test.index, "customerID"].astype(str).to_numpy(),
        name="customerID",
    )
    artifacts = generate_explainability_artifacts(
        pipeline,
        customers,
        y_data=y_test,
    )

    importance = artifacts["importance"]
    if not isinstance(importance, pd.DataFrame):
        raise TypeError("Global importance result was not a DataFrame.")
    print("Global SHAP feature importance (held-out test set, log-odds):")
    print(importance.head(10).round(4).to_string(index=False))

    for key, label in (("high_risk", "High-risk"), ("low_risk", "Low-risk")):
        info = artifacts[key]
        if not isinstance(info, dict):
            raise TypeError(f"Unexpected example payload for {key}.")
        actual = info["actual_label"]
        actual_text = "unknown" if actual is None else ("churn" if int(actual) == 1 else "retained")
        contributions = info["contributions"]
        if not isinstance(contributions, pd.DataFrame):
            raise TypeError("Contribution result was not a DataFrame.")
        display = contributions.head(8).copy()
        for column in ("shap_value", "abs_shap_value"):
            display[column] = display[column].round(4)
        print(
            f"\n{label} customer {info['instance']}: "
            f"predicted churn {float(info['predicted_probability']):.1%} "
            f"(actual: {actual_text})"
        )
        print(display.to_string(index=False))

    figure_paths = artifacts["figure_paths"]
    if not isinstance(figure_paths, dict):
        raise TypeError("Figure path result was not a dictionary.")
    print("\nSaved SHAP figures:")
    for name, path in figure_paths.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
