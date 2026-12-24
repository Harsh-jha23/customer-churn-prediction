"""Tests for the FastAPI churn prediction backend."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from churn_prediction.api import MAX_BATCH_SIZE, create_app
from churn_prediction.features import build_model_pipeline
from churn_prediction.storage import PredictionStore, PredictionStoreError, classify_risk
from tests.helpers import make_customer_frame, make_customer_payload


class BrokenModel:
    """Model whose inference fails at request time."""

    def predict_proba(self, customers):
        raise RuntimeError("boom")


class BadOutputModel:
    """Model that returns malformed probabilities."""

    def predict_proba(self, customers):
        return np.array([[0.5, 0.5, 0.0]] * len(customers))


class TestChurnAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp_dir.name)
        cls.model_path = cls.root / "model.joblib"
        frame = make_customer_frame(n_rows=60, include_target=True)
        features = frame.drop(columns=["customerID", "Churn"])
        target = frame["Churn"].map({"No": 0, "Yes": 1})
        cls.pipeline = build_model_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced")
        )
        cls.pipeline.fit(features, target)
        joblib.dump(cls.pipeline, cls.model_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_dir.cleanup()

    def _client(self) -> TestClient:
        app = create_app(model_path=self.model_path)
        return TestClient(app, raise_server_exceptions=False)

    def test_health_reports_loaded_model_and_threshold(self) -> None:
        with self._client() as client:
            response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "healthy")
        self.assertTrue(body["model_loaded"])
        self.assertNotIn("model_path", body)
        self.assertEqual(body["model_type"], "Pipeline(LogisticRegression)")
        self.assertIsNone(body["model_error"])
        self.assertIn("prediction_store_available", body)
        self.assertEqual(body["decision_threshold"], 0.5)

    def test_single_prediction_matches_pipeline_output(self) -> None:
        payload = make_customer_payload()
        features = pd.DataFrame([payload]).drop(columns=["customerID"])
        expected_probability = float(self.pipeline.predict_proba(features)[0, 1])

        with self._client() as client:
            response = client.post("/predict", json=payload)

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["customerID"], "0001-TEST")
        self.assertAlmostEqual(body["churn_probability"], expected_probability)
        self.assertEqual(body["churn_prediction"], expected_probability >= 0.5)
        self.assertEqual(body["churn_label"], "Yes" if expected_probability >= 0.5 else "No")
        self.assertEqual(body["decision_threshold"], 0.5)

        without_id = make_customer_payload()
        without_id.pop("customerID")
        with self._client() as client:
            response = client.post("/predict", json=without_id)
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["customerID"])

    def test_batch_prediction_preserves_order_and_matches_single(self) -> None:
        first = make_customer_payload(customerID="A-001", tenure=1)
        second = make_customer_payload(customerID="B-002", tenure=48, Contract="Two year")
        payload = {"customers": [first, second]}

        with self._client() as client:
            batch_response = client.post("/predict/batch", json=payload)
            first_response = client.post("/predict", json=first)
            second_response = client.post("/predict", json=second)

        self.assertEqual(batch_response.status_code, 200)
        body = batch_response.json()
        self.assertEqual(body["count"], 2)
        self.assertEqual(body["decision_threshold"], 0.5)
        predictions = body["predictions"]
        self.assertEqual([item["customerID"] for item in predictions], ["A-001", "B-002"])
        self.assertAlmostEqual(
            predictions[0]["churn_probability"],
            first_response.json()["churn_probability"],
        )
        self.assertAlmostEqual(
            predictions[1]["churn_probability"],
            second_response.json()["churn_probability"],
        )

    def test_validation_errors_are_structured_and_reject_bad_input(self) -> None:
        invalid_payloads = [
            {**make_customer_payload(), "tenure": -1},
            {**make_customer_payload(), "Contract": "Weekly"},
            {**make_customer_payload(), "SeniorCitizen": 2},
            {**make_customer_payload(), "MonthlyCharges": "not-a-number"},
            {**make_customer_payload(), "customerID": "   "},
            {**make_customer_payload(), "unexpected": "value"},
            {key: value for key, value in make_customer_payload().items() if key != "tenure"},
        ]
        with self._client() as client:
            for payload in invalid_payloads:
                with self.subTest(payload=payload):
                    response = client.post("/predict", json=payload)
                    self.assertEqual(response.status_code, 422)
                    body = response.json()
                    self.assertEqual(body["error"], "validation_error")
                    self.assertEqual(body["detail"], "Request validation failed.")
                    self.assertTrue(body["errors"])
                    for issue in body["errors"]:
                        self.assertIn("field", issue)
                        self.assertIn("message", issue)
                        self.assertIn("type", issue)

            malformed = client.post(
                "/predict",
                content="{not-json",
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(malformed.status_code, 422)
            self.assertEqual(malformed.json()["error"], "validation_error")

            empty_batch = client.post("/predict/batch", json={"customers": []})
            self.assertEqual(empty_batch.status_code, 422)
            self.assertEqual(empty_batch.json()["error"], "validation_error")

            oversized_batch = client.post(
                "/predict/batch",
                json={"customers": [make_customer_payload()] * (MAX_BATCH_SIZE + 1)},
            )
            self.assertEqual(oversized_batch.status_code, 422)
            self.assertEqual(oversized_batch.json()["error"], "validation_error")

    def test_missing_model_returns_503_and_unhealthy_health(self) -> None:
        missing_path = self.root / "missing-model.joblib"
        app = create_app(model_path=missing_path)
        with TestClient(app, raise_server_exceptions=False) as client:
            health = client.get("/health")
            single = client.post("/predict", json=make_customer_payload())
            batch = client.post(
                "/predict/batch",
                json={"customers": [make_customer_payload()]},
            )

        self.assertEqual(health.status_code, 503)
        health_body = health.json()
        self.assertEqual(health_body["status"], "unhealthy")
        self.assertFalse(health_body["model_loaded"])
        self.assertIsNone(health_body["model_type"])
        self.assertIn("not found", health_body["model_error"].lower())
        for response in (single, batch):
            self.assertEqual(response.status_code, 503)
            body = response.json()
            self.assertEqual(body["error"], "model_unavailable")
            self.assertIn("not loaded", body["detail"].lower())

    def test_prediction_failures_return_structured_500(self) -> None:
        with self._client() as client:
            client.app.state.model = BrokenModel()
            broken = client.post("/predict", json=make_customer_payload())
            client.app.state.model = BadOutputModel()
            malformed = client.post(
                "/predict/batch",
                json={"customers": [make_customer_payload()]},
            )

        for response in (broken, malformed):
            self.assertEqual(response.status_code, 500)
            body = response.json()
            self.assertEqual(body["error"], "prediction_failed")
            self.assertIn("could not generate valid predictions", body["detail"].lower())
            self.assertNotIn("stack", str(body).lower())

    def test_unknown_route_returns_structured_404(self) -> None:
        with self._client() as client:
            response = client.get("/does-not-exist")
            openapi = client.get("/openapi.json")

        self.assertEqual(response.status_code, 404)
        body = response.json()
        self.assertEqual(body["error"], "http_error")
        self.assertEqual(body["detail"], "Not Found")
        self.assertEqual(openapi.status_code, 200)
        paths = openapi.json()["paths"]
        self.assertIn("/health", paths)
        self.assertIn("/predict", paths)
        self.assertIn("/predict/batch", paths)

    def test_create_app_uses_environment_model_path(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"CHURN_MODEL_PATH": str(self.model_path)},
            clear=False,
        ):
            app = create_app()
            with TestClient(app, raise_server_exceptions=False) as client:
                response = client.get("/health")
                resolved_path = client.app.state.model_path

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["model_type"], "Pipeline(LogisticRegression)")
        self.assertEqual(resolved_path, self.model_path)

    def test_predictions_are_persisted_to_prediction_store(self) -> None:
        payload = make_customer_payload(customerID="A-001")
        batch = [
            make_customer_payload(customerID="B-002", tenure=4),
            make_customer_payload(customerID="C-003", tenure=48, Contract="Two year"),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = PredictionStore(f"sqlite:///{(Path(tmp_dir) / 'api.db').as_posix()}")
            try:
                app = create_app(
                    model_path=self.model_path,
                    prediction_store=store,
                )
                with TestClient(app, raise_server_exceptions=False) as client:
                    single = client.post("/predict", json=payload)
                    batch_response = client.post("/predict/batch", json={"customers": batch})
                history = store.load_history()
                requests = store.load_requests()
            finally:
                store.close()

        self.assertEqual(single.status_code, 200)
        self.assertEqual(batch_response.status_code, 200)
        self.assertEqual(len(history), 3)
        self.assertEqual(history["customerID"].tolist(), ["A-001", "B-002", "C-003"])
        self.assertEqual(history["source"].unique().tolist(), ["API"])
        self.assertEqual(history["request_id"].nunique(), 2)
        self.assertTrue(history["timestamp"].notna().all())
        self.assertAlmostEqual(
            history["churn_probability"].iloc[0],
            single.json()["churn_probability"],
        )
        self.assertEqual(
            history["risk_category"].tolist(),
            [
                classify_risk(single.json()["churn_probability"]),
                *[
                    classify_risk(item["churn_probability"])
                    for item in batch_response.json()["predictions"]
                ],
            ],
        )
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests["endpoint"].tolist(), ["/predict", "/predict/batch"])
        self.assertEqual(requests["mode"].tolist(), ["single", "batch"])
        self.assertEqual(requests["record_count"].tolist(), [1, 2])
        self.assertEqual(requests["model_name"].tolist(), ["Pipeline(LogisticRegression)"] * 2)
        self.assertTrue((requests["decision_threshold"] == 0.5).all())

    def test_prediction_persistence_failure_does_not_fail_requests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = PredictionStore(f"sqlite:///{(Path(tmp_dir) / 'api.db').as_posix()}")
            try:
                app = create_app(model_path=self.model_path, prediction_store=store)
                with (
                    mock.patch.object(
                        store,
                        "save_predictions",
                        side_effect=PredictionStoreError("database down"),
                    ),
                    TestClient(app, raise_server_exceptions=False) as client,
                ):
                    single = client.post("/predict", json=make_customer_payload())
                    batch = client.post(
                        "/predict/batch",
                        json={"customers": [make_customer_payload()]},
                    )
            finally:
                store.close()

        self.assertEqual(single.status_code, 200)
        self.assertEqual(batch.status_code, 200)
        self.assertIn("churn_probability", single.json())
        self.assertEqual(batch.json()["count"], 1)

    def test_startup_survives_unavailable_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_parent = Path(tmp_dir) / "missing" / "history.db"
            invalid_url = f"sqlite:///{missing_parent.as_posix()}"
            with mock.patch.dict(os.environ, {"DATABASE_URL": invalid_url}, clear=False):
                app = create_app(model_path=self.model_path)
                with TestClient(app, raise_server_exceptions=False) as client:
                    health = client.get("/health")
                    response = client.post("/predict", json=make_customer_payload())
                    store_error = client.app.state.prediction_store_error
                    store_available = client.app.state.prediction_store is not None

        self.assertEqual(health.status_code, 200)
        self.assertEqual(response.status_code, 200)
        self.assertFalse(store_available)
        self.assertIsNotNone(store_error)


if __name__ == "__main__":
    unittest.main()
