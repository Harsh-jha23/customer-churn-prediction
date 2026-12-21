"""Tests for MLflow experiment tracking and model registry integration."""

import gc
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from churn_prediction import config, tracking, train
from churn_prediction.evaluate import METRIC_NAMES

COMPACT_GRIDS = {
    "Logistic Regression": {"model__alpha": [0.1, 1.0]},
    "Decision Tree": {
        "model__max_depth": [4, 8],
        "model__min_samples_leaf": [10, 20],
    },
    "Random Forest": {
        "model__max_depth": [4, 8],
        "model__min_samples_leaf": [2],
    },
    "XGBoost": {
        "model__max_depth": [2, 4],
        "model__n_estimators": [20, 40],
    },
}


def make_tracking_frame(n_rows: int = 100) -> pd.DataFrame:
    """Return a small, complete Telco-like frame with 25% churners."""
    index = np.arange(n_rows)
    return pd.DataFrame(
        {
            "customerID": [f"{value:04d}-TRACK" for value in index],
            "gender": np.where(index % 2 == 0, "Female", "Male"),
            "SeniorCitizen": (index % 5 == 0).astype(int),
            "Partner": np.where(index % 2 == 0, "Yes", "No"),
            "Dependents": np.where(index % 3 == 0, "Yes", "No"),
            "tenure": index % 72,
            "PhoneService": np.where(index % 2 == 0, "Yes", "No"),
            "MultipleLines": np.array(["No", "Yes", "No phone service"])[index % 3],
            "InternetService": np.array(["DSL", "Fiber optic", "No"])[index % 3],
            "OnlineSecurity": np.array(["No", "Yes", "No internet service"])[index % 3],
            "OnlineBackup": np.array(["No", "Yes", "No internet service"])[index % 3],
            "DeviceProtection": np.array(["No", "Yes", "No internet service"])[index % 3],
            "TechSupport": np.array(["No", "Yes", "No internet service"])[index % 3],
            "StreamingTV": np.array(["No", "Yes", "No internet service"])[index % 3],
            "StreamingMovies": np.array(["No", "Yes", "No internet service"])[index % 3],
            "Contract": np.array(["Month-to-month", "One year", "Two year"])[index % 3],
            "PaperlessBilling": np.where(index % 2 == 0, "Yes", "No"),
            "PaymentMethod": np.array(
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ]
            )[index % 4],
            "MonthlyCharges": 20.0 + (index % 10) * 9.5,
            "TotalCharges": 40.0 + index * 7.25,
            "Churn": np.where(index % 4 == 0, "Yes", "No"),
        }
    )


def make_tracking_environment(root: Path) -> tuple[str, Path]:
    """Return a SQLite tracking URI and artifact directory inside ``root``."""
    database_path = root / "mlflow.db"
    artifact_dir = root / "mlartifacts"
    return f"sqlite:///{database_path.as_posix()}", artifact_dir


def _dispose_mlflow_engines(uri: str) -> None:
    """Release SQLite file handles held by cached MLflow stores (Windows)."""
    client = MlflowClient(tracking_uri=uri)
    stores = [client._tracking_client.store]
    registry_client = client._get_registry_client()
    if hasattr(registry_client, "store"):
        stores.append(registry_client.store)
    for store in stores:
        engine = getattr(store, "engine", None)
        if engine is not None:
            engine.dispose()


@contextmanager
def temporary_tracking_dir():
    """Yield a temporary directory and release MLflow SQLite handles on exit."""
    root = Path(tempfile.mkdtemp(prefix="churn-mlflow-"))
    uri, _ = make_tracking_environment(root)
    try:
        yield str(root)
    finally:
        _dispose_mlflow_engines(uri)
        gc.collect()
        shutil.rmtree(root, ignore_errors=True)


class TestTrackingConfiguration(unittest.TestCase):
    def test_resolve_tracking_uri_priority(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"MLFLOW_TRACKING_URI": "http://mlflow.example.test"},
            clear=False,
        ):
            self.assertEqual(
                tracking.resolve_tracking_uri("http://explicit.test"),
                "http://explicit.test",
            )
            self.assertEqual(
                tracking.resolve_tracking_uri(),
                "http://mlflow.example.test",
            )

        with mock.patch.dict(os.environ, {}, clear=True):
            default_uri = tracking.resolve_tracking_uri()
            self.assertTrue(default_uri.startswith("sqlite:///"))
            self.assertTrue(default_uri.endswith("mlflow.db"))
            path_uri = tracking.resolve_tracking_uri(Path("custom_mlflow.db"))
            self.assertTrue(path_uri.startswith("sqlite:///"))
            self.assertTrue(path_uri.endswith("custom_mlflow.db"))
            with self.assertRaisesRegex(ValueError, "empty string"):
                tracking.resolve_tracking_uri("   ")

    def test_configure_mlflow_creates_and_reuses_experiment(self) -> None:
        with temporary_tracking_dir() as tmp_dir:
            root = Path(tmp_dir)
            uri, artifact_dir = make_tracking_environment(root)

            first_id = tracking.configure_mlflow(
                tracking_uri=uri,
                experiment_name="config-test",
                artifact_location=artifact_dir,
            )
            second_id = tracking.configure_mlflow(
                tracking_uri=uri,
                experiment_name="config-test",
                artifact_location=artifact_dir / "unused",
            )

            self.assertEqual(first_id, second_id)
            client = MlflowClient(tracking_uri=uri)
            experiment = client.get_experiment(first_id)
            self.assertEqual(experiment.name, "config-test")
            self.assertTrue(experiment.artifact_location.endswith("/mlartifacts"))
            self.assertEqual(experiment.tags.get("project"), "customer-churn-prediction")
            with self.assertRaisesRegex(ValueError, "experiment_name"):
                tracking.configure_mlflow(
                    tracking_uri=uri,
                    experiment_name="  ",
                )

    def test_local_sqlite_experiment_defaults_to_project_artifact_dir(self) -> None:
        with temporary_tracking_dir() as tmp_dir:
            root = Path(tmp_dir)
            uri, _ = make_tracking_environment(root)
            artifact_dir = root / "expected-artifacts"
            with mock.patch.object(tracking, "MLFLOW_ARTIFACT_DIR", artifact_dir):
                experiment_id = tracking.configure_mlflow(
                    tracking_uri=uri,
                    experiment_name="default-artifact-test",
                )
            client = MlflowClient(tracking_uri=uri)
            experiment = client.get_experiment(experiment_id)
            self.assertEqual(
                experiment.artifact_location,
                artifact_dir.resolve().as_uri(),
            )


class TestLogTrainingResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frame = make_tracking_frame()
        cls.input_example = cls.frame.drop(columns=["customerID", "Churn"]).head(2)
        (
            cls.cv_results,
            cls.test_results,
            cls.fitted_models,
            cls.best_params,
        ) = train.train_and_compare_models(
            cls.frame,
            cv_folds=2,
            random_state=42,
            param_grids=COMPACT_GRIDS,
        )
        cls.best_model_name = train.select_best_model(cls.cv_results)

    def _log(
        self,
        tmp_dir: str,
        *,
        experiment_name: str = "tracking-test",
        registered_model_name: str = "test-churn-model",
        chart_path: Path | None = None,
        results: tuple | None = None,
    ) -> tuple[tracking.MlflowTrackingResult, str, Path]:
        root = Path(tmp_dir)
        uri, artifact_dir = make_tracking_environment(root)
        cv_results, test_results, fitted_models, best_params = results or (
            self.cv_results,
            self.test_results,
            self.fitted_models,
            self.best_params,
        )
        result = tracking.log_training_results(
            cv_results,
            test_results,
            fitted_models,
            best_params,
            self.best_model_name,
            chart_path=chart_path,
            input_example=self.input_example,
            tracking_uri=uri,
            experiment_name=experiment_name,
            artifact_location=artifact_dir,
            registered_model_name=registered_model_name,
            cv_folds=2,
        )
        return result, uri, artifact_dir

    def test_logs_runs_params_metrics_tags_and_registers_best_model(self) -> None:
        with temporary_tracking_dir() as tmp_dir:
            chart_path = Path(tmp_dir) / "08_model_comparison.png"
            chart_path.write_bytes(b"\x89PNG\r\n\x1a\nfake-chart")
            result, uri, _ = self._log(tmp_dir, chart_path=chart_path)

            self.assertEqual(result.tracking_uri, uri)
            self.assertEqual(result.experiment_name, "tracking-test")
            self.assertEqual(list(result.run_ids), list(train.MODEL_NAMES))
            self.assertEqual(list(result.logged_model_uris), list(train.MODEL_NAMES))
            self.assertEqual(result.best_model_name, self.best_model_name)
            self.assertEqual(result.registered_model_name, "test-churn-model")
            self.assertEqual(result.registered_model_version, "1")
            self.assertEqual(result.registered_model_alias, "champion")
            self.assertEqual(result.model_uri, "models:/test-churn-model/1")

            client = MlflowClient(tracking_uri=uri)
            experiment = client.get_experiment(result.experiment_id)
            self.assertEqual(experiment.name, "tracking-test")
            runs = client.search_runs([result.experiment_id])
            self.assertEqual(len(runs), len(train.MODEL_NAMES))
            runs_by_name = {run.info.run_name: run for run in runs}

            for model_name in train.MODEL_NAMES:
                with self.subTest(model_name=model_name):
                    run = runs_by_name[model_name]
                    self.assertEqual(run.info.status, "FINISHED")
                    self.assertEqual(run.data.params["model_name"], model_name)
                    self.assertEqual(run.data.params["selection_metric"], config.PRIMARY_METRIC)
                    self.assertEqual(run.data.params["cv_folds"], "2")
                    self.assertEqual(run.data.params["random_state"], "42")
                    for parameter, value in self.best_params[model_name].items():
                        key = parameter.removeprefix("model__")
                        self.assertEqual(run.data.params[key], str(value))
                    for metric in METRIC_NAMES:
                        self.assertAlmostEqual(
                            run.data.metrics[f"cv_{metric}"],
                            float(self.cv_results.loc[model_name, metric]),
                        )
                        self.assertAlmostEqual(
                            run.data.metrics[f"cv_{metric}_std"],
                            float(self.cv_results.loc[model_name, f"{metric}_std"]),
                        )
                        self.assertAlmostEqual(
                            run.data.metrics[f"test_{metric}"],
                            float(self.test_results.loc[model_name, metric]),
                        )
                    expected_best = "true" if model_name == self.best_model_name else "false"
                    self.assertEqual(run.data.tags["is_best_model"], expected_best)
                    self.assertEqual(run.data.tags["dataset"], config.DATASET_NAME)
                    self.assertEqual(run.data.tags["selection_metric"], config.PRIMARY_METRIC)

            best_run_id = result.run_ids[self.best_model_name]
            best_run = client.get_run(best_run_id)
            self.assertEqual(best_run.data.tags["registered_model_name"], "test-churn-model")
            self.assertEqual(best_run.data.tags["registered_model_version"], "1")
            self.assertEqual(best_run.data.tags["registered_model_alias"], "champion")
            figure_artifacts = client.list_artifacts(best_run_id, "figures")
            self.assertEqual(
                [artifact.path for artifact in figure_artifacts],
                ["figures/08_model_comparison.png"],
            )

            versions = client.search_model_versions("name='test-churn-model'")
            self.assertEqual(len(versions), 1)
            version = versions[0]
            self.assertEqual(str(version.version), "1")
            self.assertEqual(version.run_id, best_run_id)
            self.assertEqual(str(version.status), "READY")
            self.assertEqual(version.tags["model_family"], self.best_model_name)
            self.assertEqual(version.tags["selection_metric"], config.PRIMARY_METRIC)
            self.assertEqual(version.tags["source_run_id"], best_run_id)
            self.assertAlmostEqual(
                float(version.tags["cv_roc_auc"]),
                float(self.cv_results.loc[self.best_model_name, config.PRIMARY_METRIC]),
            )
            self.assertIn(self.best_model_name, version.description)
            alias_version = client.get_model_version_by_alias("test-churn-model", "champion")
            self.assertEqual(str(alias_version.version), "1")

            mlflow.set_tracking_uri(uri)
            loaded_best = mlflow.sklearn.load_model(result.model_uri)
            sample = self.input_example
            original = self.fitted_models[self.best_model_name]
            np.testing.assert_allclose(
                loaded_best.predict_proba(sample),
                original.predict_proba(sample),
            )
            self.assertTrue(np.array_equal(loaded_best.predict(sample), original.predict(sample)))

            for model_name, model_uri in result.logged_model_uris.items():
                with self.subTest(logged_model=model_name):
                    loaded = mlflow.sklearn.load_model(model_uri)
                    self.assertTrue(
                        np.array_equal(
                            loaded.predict(sample),
                            self.fitted_models[model_name].predict(sample),
                        )
                    )

    def test_second_run_registers_new_version_and_moves_alias(self) -> None:
        with temporary_tracking_dir() as tmp_dir:
            first, uri, _ = self._log(tmp_dir, experiment_name="version-test")
            second, _, _ = self._log(tmp_dir, experiment_name="version-test")

            self.assertEqual(first.registered_model_version, "1")
            self.assertEqual(second.registered_model_version, "2")
            self.assertEqual(second.model_uri, "models:/test-churn-model/2")
            client = MlflowClient(tracking_uri=uri)
            versions = client.search_model_versions("name='test-churn-model'")
            self.assertEqual(sorted(str(version.version) for version in versions), ["1", "2"])
            by_version = {str(version.version): version for version in versions}
            self.assertEqual(by_version["1"].run_id, first.run_ids[self.best_model_name])
            self.assertEqual(by_version["2"].run_id, second.run_ids[self.best_model_name])
            alias_version = client.get_model_version_by_alias("test-churn-model", "champion")
            self.assertEqual(str(alias_version.version), "2")
            runs = client.search_runs([first.experiment_id])
            self.assertEqual(len(runs), 2 * len(train.MODEL_NAMES))

    def test_validates_inputs_before_logging(self) -> None:
        with temporary_tracking_dir() as tmp_dir:
            root = Path(tmp_dir)
            uri, artifact_dir = make_tracking_environment(root)
            common = {
                "tracking_uri": uri,
                "experiment_name": "validation-test",
                "artifact_location": artifact_dir,
            }
            missing_model = dict(self.fitted_models)
            del missing_model[self.best_model_name]
            cases = [
                (
                    KeyError,
                    "Missing fitted pipeline",
                    {
                        "cv_results": self.cv_results,
                        "test_results": self.test_results,
                        "fitted_models": missing_model,
                        "best_params": self.best_params,
                        "best_model_name": self.best_model_name,
                    },
                ),
                (
                    KeyError,
                    "Missing best parameters",
                    {
                        "cv_results": self.cv_results,
                        "test_results": self.test_results,
                        "fitted_models": self.fitted_models,
                        "best_params": {},
                        "best_model_name": self.best_model_name,
                    },
                ),
                (
                    ValueError,
                    "missing metric columns",
                    {
                        "cv_results": self.cv_results,
                        "test_results": self.test_results.drop(columns=["f1"]),
                        "fitted_models": self.fitted_models,
                        "best_params": self.best_params,
                        "best_model_name": self.best_model_name,
                    },
                ),
                (
                    ValueError,
                    "not present in cv_results",
                    {
                        "cv_results": self.cv_results,
                        "test_results": self.test_results,
                        "fitted_models": self.fitted_models,
                        "best_params": self.best_params,
                        "best_model_name": "Unknown Model",
                    },
                ),
                (
                    FileNotFoundError,
                    "Comparison chart not found",
                    {
                        "cv_results": self.cv_results,
                        "test_results": self.test_results,
                        "fitted_models": self.fitted_models,
                        "best_params": self.best_params,
                        "best_model_name": self.best_model_name,
                        "chart_path": root / "missing.png",
                    },
                ),
                (
                    TypeError,
                    "input_example must be a pandas DataFrame",
                    {
                        "cv_results": self.cv_results,
                        "test_results": self.test_results,
                        "fitted_models": self.fitted_models,
                        "best_params": self.best_params,
                        "best_model_name": self.best_model_name,
                        "input_example": [{"tenure": 1}],
                    },
                ),
                (
                    ValueError,
                    "at least one row",
                    {
                        "cv_results": self.cv_results,
                        "test_results": self.test_results,
                        "fitted_models": self.fitted_models,
                        "best_params": self.best_params,
                        "best_model_name": self.best_model_name,
                        "input_example": self.input_example.iloc[0:0],
                    },
                ),
            ]
            for error_type, message, arguments in cases:
                with (
                    self.subTest(message=message),
                    self.assertRaisesRegex(error_type, message),
                ):
                    tracking.log_training_results(**arguments, **common)
            client = MlflowClient(tracking_uri=uri)
            self.assertIsNone(client.get_experiment_by_name("validation-test"))

    def test_train_model_tracks_and_registers_best_pipeline(self) -> None:
        with temporary_tracking_dir() as tmp_dir:
            root = Path(tmp_dir)
            uri, artifact_dir = make_tracking_environment(root)
            artifact_path = train.train_model(
                self.frame,
                models_dir=root / "models",
                random_state=42,
                cv_folds=2,
                param_grids=COMPACT_GRIDS,
                track_mlflow=True,
                mlflow_tracking_uri=uri,
                mlflow_experiment_name="train-model-test",
                mlflow_artifact_location=artifact_dir,
                registered_model_name="test-train-model",
            )

            self.assertTrue(artifact_path.is_file())
            client = MlflowClient(tracking_uri=uri)
            experiment = client.get_experiment_by_name("train-model-test")
            self.assertIsNotNone(experiment)
            runs = client.search_runs([experiment.experiment_id])
            self.assertEqual(len(runs), len(train.MODEL_NAMES))
            versions = client.search_model_versions("name='test-train-model'")
            self.assertEqual(len(versions), 1)
            self.assertEqual(
                str(client.get_model_version_by_alias("test-train-model", "champion").version),
                "1",
            )
            mlflow.set_tracking_uri(uri)
            loaded = mlflow.sklearn.load_model("models:/test-train-model/1")
            saved = joblib.load(artifact_path)
            np.testing.assert_allclose(
                loaded.predict_proba(self.input_example),
                saved.predict_proba(self.input_example),
            )
            self.assertTrue(
                np.array_equal(
                    loaded.predict(self.input_example),
                    saved.predict(self.input_example),
                )
            )


if __name__ == "__main__":
    unittest.main()
