"""Fast unit tests for inference, features, and model helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from churn_prediction import features, train
from churn_prediction.data import clean_telco_churn
from churn_prediction.evaluate import METRIC_NAMES, evaluate_model
from churn_prediction.features import FEATURE_COLUMNS
from churn_prediction.predict import (
    PredictionError,
    load_model,
    predict_churn,
)
from tests.helpers import make_customer_frame

pytestmark = pytest.mark.unit


class FakeModel:
    """Deterministic model returning configured class probabilities."""

    def __init__(self, probabilities: object) -> None:
        self.probabilities = probabilities
        self.seen_columns: list[str] | None = None

    def predict_proba(self, customers: pd.DataFrame) -> np.ndarray:
        self.seen_columns = list(customers.columns)
        return np.asarray(self.probabilities)


class FailingModel:
    def predict_proba(self, customers: pd.DataFrame) -> np.ndarray:
        raise RuntimeError("inference exploded")


class NoPredictProbaModel:
    pass


class WrongClassesModel:
    def __init__(self) -> None:
        self.classes_ = [1, 0]

    def predict_proba(self, customers: pd.DataFrame) -> np.ndarray:
        return np.ones((len(customers), 2)) / 2


class FixedPredictionModel:
    def predict(self, x_data: object) -> np.ndarray:
        return np.array([1, 1, 0, 0])

    def predict_proba(self, x_data: object) -> np.ndarray:
        return np.array([[0.1, 0.9], [0.2, 0.8], [0.7, 0.3], [0.9, 0.1]])


def test_predict_churn_returns_aligned_probabilities_and_labels() -> None:
    frame = make_customer_frame(n_rows=3)
    frame.index = [10, 20, 30]
    model = FakeModel([[0.4, 0.6], [0.9, 0.1], [0.5, 0.5]])

    result = predict_churn(model, frame)

    assert list(result.index) == [10, 20, 30]
    assert list(result.columns) == [
        "customerID",
        "churn_probability",
        "churn_prediction",
        "churn_label",
    ]
    np.testing.assert_allclose(result["churn_probability"], [0.6, 0.1, 0.5])
    assert result["churn_prediction"].tolist() == [True, False, True]
    assert result["churn_label"].tolist() == ["Yes", "No", "Yes"]
    assert model.seen_columns == list(FEATURE_COLUMNS)


def test_predict_churn_uses_threshold_and_ignores_extra_columns() -> None:
    frame = make_customer_frame(n_rows=1, include_id=False)
    frame["ignored_column"] = "value"
    model = FakeModel([[0.5, 0.5]])

    default = predict_churn(model, frame)
    above = predict_churn(model, frame, threshold=0.51)

    assert "customerID" not in default.columns
    assert model.seen_columns == list(FEATURE_COLUMNS)
    assert default["churn_prediction"].tolist() == [True]
    assert above["churn_prediction"].tolist() == [False]


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"customers": []}, TypeError, "DataFrame"),
        ({"customers": make_customer_frame(n_rows=1).iloc[0:0]}, ValueError, "at least one row"),
        (
            {"customers": make_customer_frame(n_rows=1).drop(columns=["tenure"])},
            ValueError,
            "Missing",
        ),
        ({"customers": make_customer_frame(n_rows=1), "threshold": "0.5"}, TypeError, "numeric"),
        (
            {"customers": make_customer_frame(n_rows=1), "threshold": 0},
            ValueError,
            "between 0 and 1",
        ),
        (
            {"customers": make_customer_frame(n_rows=1), "threshold": 1},
            ValueError,
            "between 0 and 1",
        ),
    ],
)
def test_predict_churn_validates_inputs(
    kwargs: dict[str, object], error: type[Exception], match: str
) -> None:
    kwargs.setdefault("model", FakeModel([[0.5, 0.5]]))
    with pytest.raises(error, match=match):
        predict_churn(**kwargs)


def test_predict_churn_wraps_model_errors_and_invalid_probabilities() -> None:
    frame = make_customer_frame(n_rows=2)
    bad_outputs = [
        [[0.4, 0.6]],
        [[0.4, 0.6, 0.0], [0.2, 0.8, 0.0]],
        [[0.4], [0.2]],
        [[0.4, np.nan], [0.2, 0.8]],
        [[0.4, -0.1], [0.2, 0.8]],
        [[0.4, 1.2], [0.2, 0.8]],
    ]

    with pytest.raises(PredictionError, match="failed to generate"):
        predict_churn(FailingModel(), frame)
    for output in bad_outputs:
        with pytest.raises(PredictionError):
            predict_churn(FakeModel(output), frame)
    with pytest.raises(TypeError, match="predict_proba"):
        predict_churn(NoPredictProbaModel(), frame)


def test_load_model_validates_artifacts(tmp_path) -> None:
    import joblib

    with pytest.raises(FileNotFoundError, match="not found"):
        load_model(tmp_path / "missing.joblib")
    with pytest.raises(TypeError, match="model_path"):
        load_model(123)

    no_proba_path = tmp_path / "no_proba.joblib"
    joblib.dump(NoPredictProbaModel(), no_proba_path)
    with pytest.raises(TypeError, match="predict_proba"):
        load_model(no_proba_path)

    wrong_classes_path = tmp_path / "wrong_classes.joblib"
    joblib.dump(WrongClassesModel(), wrong_classes_path)
    with pytest.raises(ValueError, match="classes"):
        load_model(wrong_classes_path)


def test_fitted_pipeline_saves_reloads_and_scores(fitted_pipeline, tmp_path) -> None:
    assert isinstance(fitted_pipeline, Pipeline)
    assert list(fitted_pipeline.classes_) == [0, 1]

    artifact = train.save_model(fitted_pipeline, tmp_path / "nested" / "model.joblib")
    loaded = load_model(artifact)
    frame = make_customer_frame(n_rows=4)

    expected = fitted_pipeline.predict_proba(frame.loc[:, list(FEATURE_COLUMNS)])[:, 1]
    result = predict_churn(loaded, frame)

    assert artifact.is_file()
    np.testing.assert_allclose(result["churn_probability"], expected)
    assert result["churn_probability"].between(0, 1).all()


def test_feature_helpers_encode_and_split_without_leakage() -> None:
    frame = make_customer_frame(n_rows=40, include_target=True)

    x_data, y_data = features.split_features_target(frame)
    encoded = features.encode_target(y_data)
    x_train, x_test, y_train, y_test = features.split_train_test(frame, test_size=0.25)

    assert set(x_data.columns) == set(FEATURE_COLUMNS)
    assert "customerID" not in x_data.columns
    assert encoded.dtype == "int8"
    assert x_train.index.intersection(x_test.index).empty
    assert set(y_train.unique()) == {0, 1}
    assert set(y_test.unique()) == {0, 1}
    with pytest.raises(KeyError, match="Churn"):
        features.split_features_target(frame.drop(columns=["Churn"]))
    with pytest.raises(ValueError, match="unexpected labels"):
        features.encode_target(pd.Series(["No", "Maybe"], name="Churn"))


def test_train_and_evaluate_helpers_select_and_score() -> None:
    frame = make_customer_frame(n_rows=80, include_target=True)
    x_train, x_test, y_train, y_test = features.split_train_test(frame, test_size=0.25)

    assert train.compute_scale_pos_weight(pd.Series([0, 0, 0, 1])) == 3.0
    with pytest.raises(ValueError, match="Both binary classes"):
        train.compute_scale_pos_weight(pd.Series([0, 0, 0]))
    assert set(train.build_candidate_models()) == set(train.MODEL_NAMES)
    assert set(train.build_param_grids()) == set(train.MODEL_NAMES)

    candidates = train.build_candidate_models()
    best = train.select_best_model(pd.DataFrame({"roc_auc": [0.81, 0.87]}, index=["A", "B"]))
    assert best == "B"
    with pytest.raises(ValueError, match="empty"):
        train.select_best_model(pd.DataFrame({"roc_auc": []}))

    pipeline = candidates["Logistic Regression"]
    pipeline.fit(x_train, y_train)
    metrics = evaluate_model(pipeline, x_test, y_test)
    assert list(metrics) == list(METRIC_NAMES)
    assert all(0.0 <= value <= 1.0 for value in metrics.values())


def test_evaluate_model_accepts_probabilities_and_rejects_scoreless_model() -> None:
    y_true = pd.Series([1, 0, 1, 0])

    metrics = evaluate_model(FixedPredictionModel(), None, y_true)

    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)

    class NoScoreModel:
        def predict(self, x_data: object) -> np.ndarray:
            return np.array([0, 1, 0, 1])

    with pytest.raises(ValueError, match="predict_proba or decision_function"):
        evaluate_model(NoScoreModel(), None, y_true)


def test_clean_telco_churn_fixes_blank_charges_for_zero_tenure() -> None:
    frame = make_customer_frame(n_rows=2, include_target=True)
    frame["TotalCharges"] = ["   ", "250.0"]
    frame.loc[0, "tenure"] = 0

    cleaned = clean_telco_churn(frame)

    assert cleaned["TotalCharges"].dtype == "float64"
    assert cleaned["TotalCharges"].tolist() == [0.0, 250.0]
    assert frame["TotalCharges"].tolist() == ["   ", "250.0"]

    bad = frame.copy()
    bad.loc[1, "TotalCharges"] = "   "
    with pytest.raises(ValueError, match="non-zero tenure"):
        clean_telco_churn(bad)
