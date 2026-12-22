"""Tests for PostgreSQL-backed prediction request/history storage."""

import os
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

import pandas as pd
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateTable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from churn_prediction.config import DATABASE_URL_ENV_VAR, DEFAULT_DATABASE_URL
from churn_prediction.storage import (
    HISTORY_COLUMNS,
    REQUEST_COLUMNS,
    Base,
    PredictionHistory,
    PredictionStore,
    PredictionStoreError,
    create_database_engine,
    resolve_database_url,
)
from tests.helpers import make_customer_frame


def _sqlite_url(path: Path) -> str:
    return f"sqlite:///{path.as_posix()}"


class TestDatabaseConfiguration(unittest.TestCase):
    def test_resolve_database_url_prefers_env_and_upgrades_postgres_driver(self) -> None:
        with mock.patch.dict(
            os.environ,
            {DATABASE_URL_ENV_VAR: "postgres://user:secret@db.example:5432/churn"},
            clear=False,
        ):
            url = resolve_database_url()
        self.assertEqual(url, "postgresql+psycopg://user:secret@db.example:5432/churn")

        legacy = resolve_database_url("postgresql://user:secret@localhost/churn")
        self.assertEqual(legacy, "postgresql+psycopg://user:secret@localhost/churn")

    def test_resolve_database_url_defaults_when_env_missing(self) -> None:
        env = {key: value for key, value in os.environ.items() if key != DATABASE_URL_ENV_VAR}
        with mock.patch.dict(os.environ, env, clear=True):
            url = resolve_database_url()
        self.assertEqual(url, DEFAULT_DATABASE_URL)
        self.assertTrue(url.startswith("postgresql+psycopg://"))

    def test_resolve_database_url_rejects_invalid_urls(self) -> None:
        for value in ("", "   ", "mysql://user:pass@localhost/db", "not a url"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "DATABASE_URL"):
                resolve_database_url(value)

    def test_create_database_engine_uses_psycopg_connect_timeout(self) -> None:
        engine = create_database_engine("postgresql+psycopg://user:secret@localhost:5432/churn")
        try:
            self.assertEqual(engine.dialect.name, "postgresql")
            self.assertEqual(engine.dialect.driver, "psycopg")
        finally:
            engine.dispose()

    def test_postgresql_schema_ddl_uses_native_uuid_jsonb_and_cascade(self) -> None:
        ddl = "\n".join(
            str(CreateTable(table).compile(dialect=postgresql.dialect()))
            for table in Base.metadata.sorted_tables
        )
        self.assertEqual(
            set(Base.metadata.tables),
            {"prediction_requests", "prediction_history", "prediction_outcomes"},
        )
        self.assertIn("prediction_requests", ddl)
        self.assertIn("prediction_history", ddl)
        self.assertIn("prediction_outcomes", ddl)
        self.assertIn("request_id UUID NOT NULL", ddl)
        self.assertIn("TIMESTAMP WITH TIME ZONE", ddl)
        self.assertIn("request_payload JSONB", ddl)
        self.assertIn("customer_features JSONB NOT NULL", ddl)
        self.assertIn("actual_churn BOOLEAN NOT NULL", ddl)
        self.assertIn("id BIGSERIAL NOT NULL", ddl)
        self.assertIn(
            "FOREIGN KEY(request_id) REFERENCES prediction_requests (request_id) ON DELETE CASCADE",
            ddl,
        )
        self.assertIn(
            "FOREIGN KEY(history_id) REFERENCES prediction_history (id) ON DELETE CASCADE",
            ddl,
        )


class TestPredictionStore(unittest.TestCase):
    def test_save_load_roundtrip_persists_requests_history_and_features(self) -> None:
        customer_details = make_customer_frame(n_rows=2)
        predictions = pd.DataFrame(
            {
                "customerID": customer_details["customerID"],
                "churn_probability": [0.08, 0.88],
                "churn_label": ["No", "Yes"],
                "churn_prediction": [False, True],
            }
        )
        request_id = uuid.uuid4()
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = PredictionStore(_sqlite_url(Path(tmp_dir) / "history.db"))
            try:
                saved = store.save_predictions(
                    predictions,
                    source="Batch upload",
                    customer_details=customer_details,
                    mode="batch",
                    endpoint="/predict/batch",
                    model_name="models/churn_model.joblib",
                    request_payload=[{"batch": True}],
                    request_id=request_id,
                    timestamp="2026-01-02T03:04:05Z",
                )
                history = store.load_history()
                requests = store.load_requests()
                with Session(store.engine) as session:
                    stored_features = session.get(PredictionHistory, 1).customer_features
            finally:
                store.close()

        self.assertEqual(saved.request_id, str(request_id))
        self.assertEqual(len(saved.records), 2)
        self.assertEqual(list(history.columns), list(HISTORY_COLUMNS))
        self.assertEqual(len(history), 2)
        self.assertEqual(history["request_id"].tolist(), [str(request_id)] * 2)
        self.assertEqual(history["customerID"].tolist(), customer_details["customerID"].tolist())
        self.assertEqual(history["risk_category"].tolist(), ["Low", "Critical"])
        self.assertEqual(history["source"].unique().tolist(), ["Batch upload"])
        self.assertEqual(history["contract"].tolist(), customer_details["Contract"].tolist())
        self.assertEqual(history["tenure"].tolist(), customer_details["tenure"].tolist())
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(history["timestamp"]))
        self.assertEqual(history["timestamp"].iloc[0], pd.Timestamp("2026-01-02T03:04:05Z"))
        self.assertEqual(history["decision_threshold"].tolist(), [0.5, 0.5])
        self.assertEqual(
            history["churn_prediction"].tolist(),
            [False, True],
        )

        self.assertEqual(list(requests.columns), list(REQUEST_COLUMNS))
        self.assertEqual(len(requests), 1)
        request = requests.iloc[0]
        self.assertEqual(request["mode"], "batch")
        self.assertEqual(request["endpoint"], "/predict/batch")
        self.assertEqual(request["model_name"], "models/churn_model.joblib")
        self.assertEqual(request["record_count"], 2)
        self.assertEqual(request["request_payload"], [{"batch": True}])
        self.assertEqual(request["timestamp"], pd.Timestamp("2026-01-02T03:04:05Z"))
        self.assertEqual(stored_features["customerID"], customer_details["customerID"].iloc[0])
        self.assertEqual(stored_features["Contract"], customer_details["Contract"].iloc[0])
        self.assertEqual(stored_features["tenure"], customer_details["tenure"].iloc[0])

    def test_single_prediction_without_id_generates_traceable_row_id(self) -> None:
        predictions = pd.DataFrame({"churn_probability": [0.31], "churn_label": ["No"]})
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = PredictionStore(_sqlite_url(Path(tmp_dir) / "single.db"))
            try:
                saved = store.save_predictions(predictions, source="API", mode="single")
                history = store.load_history()
                requests = store.load_requests()
            finally:
                store.close()

        self.assertEqual(len(history), 1)
        self.assertEqual(history["customerID"].tolist(), ["row-1"])
        self.assertEqual(history["risk_category"].tolist(), ["Moderate"])
        self.assertEqual(history["request_id"].tolist(), [saved.request_id])
        self.assertEqual(len(requests), 1)
        self.assertIsNone(requests["request_payload"].iloc[0])

    def test_clear_history_removes_history_and_parent_requests(self) -> None:
        predictions = pd.DataFrame(
            {
                "customerID": ["A-001", "B-002"],
                "churn_probability": [0.12, 0.62],
                "churn_label": ["No", "Yes"],
            }
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = PredictionStore(_sqlite_url(Path(tmp_dir) / "clear.db"))
            try:
                store.save_predictions(predictions, source="Test")
                store.save_predictions(predictions.iloc[:1], source="Test")
                deleted = store.clear_history()
                remaining_history = store.load_history()
                remaining_requests = store.load_requests()
            finally:
                store.close()

        self.assertEqual(deleted, 3)
        self.assertTrue(remaining_history.empty)
        self.assertEqual(list(remaining_history.columns), list(HISTORY_COLUMNS))
        self.assertTrue(remaining_requests.empty)
        self.assertEqual(list(remaining_requests.columns), list(REQUEST_COLUMNS))

    def test_empty_store_returns_typed_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = PredictionStore(_sqlite_url(Path(tmp_dir) / "empty.db"))
            try:
                history = store.load_history()
                requests = store.load_requests()
                self.assertTrue(store.ping())
            finally:
                store.close()

        self.assertTrue(history.empty)
        self.assertEqual(list(history.columns), list(HISTORY_COLUMNS))
        self.assertTrue(requests.empty)
        self.assertEqual(list(requests.columns), list(REQUEST_COLUMNS))

    def test_initialization_failure_wraps_database_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_parent = Path(tmp_dir) / "missing" / "history.db"
            with self.assertRaisesRegex(PredictionStoreError, "prediction database"):
                PredictionStore(_sqlite_url(missing_parent))

    def test_operation_failures_raise_store_error(self) -> None:
        predictions = pd.DataFrame({"churn_probability": [0.31], "churn_label": ["No"]})
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = PredictionStore(_sqlite_url(Path(tmp_dir) / "errors.db"))
            try:
                with (
                    mock.patch(
                        "churn_prediction.storage.Session",
                        side_effect=SQLAlchemyError("boom"),
                    ),
                    self.assertRaisesRegex(PredictionStoreError, "save prediction history"),
                ):
                    store.save_predictions(predictions, source="Test")
                with (
                    mock.patch(
                        "churn_prediction.storage.Session",
                        side_effect=SQLAlchemyError("boom"),
                    ),
                    self.assertRaisesRegex(PredictionStoreError, "load prediction history"),
                ):
                    store.load_history()
                with (
                    mock.patch(
                        "churn_prediction.storage.Session",
                        side_effect=SQLAlchemyError("boom"),
                    ),
                    self.assertRaisesRegex(PredictionStoreError, "load prediction requests"),
                ):
                    store.load_requests()
                with (
                    mock.patch(
                        "churn_prediction.storage.Session",
                        side_effect=SQLAlchemyError("boom"),
                    ),
                    self.assertRaisesRegex(PredictionStoreError, "clear prediction history"),
                ):
                    store.clear_history()
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
