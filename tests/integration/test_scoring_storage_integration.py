"""Pytest integration tests for model inference, risk bands, and dashboard storage."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from churn_prediction import dashboard
from churn_prediction.predict import CHURN_LABEL_COLUMN, predict_churn
from churn_prediction.storage import (
    PredictionHistory,
    PredictionRequest,
    PredictionStore,
    add_risk_columns,
    classify_risk,
)
from tests.helpers import make_customer_frame

pytestmark = pytest.mark.integration


def test_dashboard_batch_flow_scores_and_persists_history(
    fitted_pipeline, sqlite_store: PredictionStore
) -> None:
    customers = make_customer_frame(n_rows=4)
    predictions = add_risk_columns(predict_churn(fitted_pipeline, customers))

    saved = sqlite_store.save_predictions(
        predictions,
        source="Batch upload",
        customer_details=customers,
        mode="batch",
        endpoint="dashboard:batch",
        model_name=dashboard._model_label(fitted_pipeline),
    )

    history = sqlite_store.load_history()
    requests = sqlite_store.load_requests()

    assert saved.request_id == requests["request_id"].iloc[0]
    assert len(history) == 4
    assert history["customerID"].tolist() == customers["customerID"].tolist()
    assert history["churn_probability"].tolist() == pytest.approx(
        predictions["churn_probability"].tolist()
    )
    assert history["risk_category"].tolist() == [
        classify_risk(value) for value in predictions["churn_probability"].tolist()
    ]
    assert history["churn_label"].tolist() == predictions[CHURN_LABEL_COLUMN].tolist()
    assert history["source"].tolist() == ["Batch upload"] * 4
    assert history["timestamp"].nunique() == 1
    assert requests["mode"].tolist() == ["batch"]
    assert requests["endpoint"].tolist() == ["dashboard:batch"]
    assert requests["model_name"].tolist() == ["Pipeline(LogisticRegression)"]
    assert requests["record_count"].tolist() == [4]

    with Session(sqlite_store.engine) as session:
        request_row = session.scalars(select(PredictionRequest)).one()
        history_rows = session.scalars(
            select(PredictionHistory).order_by(PredictionHistory.id.asc())
        ).all()
        assert request_row.record_count == 4
        assert isinstance(request_row.request_payload, list)
        assert request_row.request_payload[0]["customerID"] == customers["customerID"].iloc[0]
        assert history_rows[0].customer_features["Contract"] == customers["Contract"].iloc[0]
        assert history_rows[0].customer_features["tenure"] == customers["tenure"].iloc[0]


def test_dashboard_history_filter_and_batch_template(
    fitted_pipeline, sqlite_store: PredictionStore
) -> None:
    customers = make_customer_frame(n_rows=3)
    scored = customers.copy()
    scored["churn_probability"] = [0.1, 0.3, 0.9]
    scored["risk_category"] = scored["churn_probability"].map(classify_risk)
    scored["churn_label"] = ["No", "No", "Yes"]
    sqlite_store.save_predictions(
        scored[["customerID", "churn_probability", "churn_label"]],
        source="Dashboard",
        customer_details=customers,
        mode="batch",
        endpoint="dashboard:batch",
    )

    history = sqlite_store.load_history()
    minimum, maximum = dashboard._history_date_filter(history)
    template = dashboard._batch_template(scored).decode("utf-8")

    assert minimum.tz is not None and maximum.tz is not None
    assert minimum <= maximum
    header = template.splitlines()[0].split(",")
    assert header[0] == "customerID"
    assert "Contract" in header
    assert "MonthlyCharges" in header
    assert len(template.splitlines()) == 3


def test_dashboard_single_score_can_be_persisted_and_cleared(
    fitted_pipeline, sqlite_store: PredictionStore
) -> None:
    customer = make_customer_frame(n_rows=1)
    predictions = add_risk_columns(predict_churn(fitted_pipeline, customer))

    sqlite_store.save_predictions(
        predictions,
        source="Single customer",
        customer_details=customer,
        mode="single",
        endpoint="dashboard:single",
        model_name=dashboard._model_label(fitted_pipeline),
    )

    history = sqlite_store.load_history()
    assert len(history) == 1
    assert history["risk_category"].iloc[0] == classify_risk(
        float(history["churn_probability"].iloc[0])
    )
    assert sqlite_store.clear_history() == 1
    assert sqlite_store.load_history().empty
    assert sqlite_store.load_requests().empty


def test_storage_validation_rejects_mismatched_details(
    fitted_pipeline, sqlite_store: PredictionStore
) -> None:
    customer = make_customer_frame(n_rows=2)
    predictions = predict_churn(fitted_pipeline, customer)
    detail_subset = pd.DataFrame({"Contract": ["One year"]}, index=[0])

    with pytest.raises(ValueError, match="same number of rows"):
        sqlite_store.save_predictions(
            predictions,
            source="Batch upload",
            customer_details=detail_subset,
        )
    assert sqlite_store.load_history().empty


def test_store_engine_path_round_trip_without_prebuilt_store(
    fitted_pipeline, tmp_path: Path
) -> None:
    database_url = f"sqlite:///{(tmp_path / 'direct.db').as_posix()}"
    customers = make_customer_frame(n_rows=2)
    predictions = predict_churn(fitted_pipeline, customers)
    store = PredictionStore(database_url)
    try:
        store.save_predictions(
            predictions,
            source="Test",
            customer_details=customers,
            mode="batch",
            endpoint="pytest:direct",
        )
        assert len(store.load_history()) == 2
        assert len(store.load_requests()) == 1
    finally:
        store.close()
