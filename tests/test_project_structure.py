"""Smoke tests for the project layout and shared path configuration."""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from churn_prediction import config


class TestProjectStructure(unittest.TestCase):
    def test_required_directories_exist(self) -> None:
        relative_dirs = [
            "data",
            "data/raw",
            "data/interim",
            "data/processed",
            "docs",
            "docs/figures",
            "notebooks",
            "src/churn_prediction",
            "models",
            "tests",
        ]
        for relative_dir in relative_dirs:
            with self.subTest(relative_dir=relative_dir):
                self.assertTrue((PROJECT_ROOT / relative_dir).is_dir())

    def test_required_project_files_exist(self) -> None:
        relative_files = [
            "README.md",
            "requirements.txt",
            ".gitignore",
            "docs/data_dictionary.md",
            "docs/eda_report.md",
            "docs/model_comparison.md",
            "docs/explainability.md",
            "docs/mlflow_tracking.md",
            "docs/api.md",
            "docs/dashboard.md",
            "docs/database.md",
            "compose.yaml",
            ".env.example",
        ]
        for relative_file in relative_files:
            with self.subTest(relative_file=relative_file):
                self.assertTrue((PROJECT_ROOT / relative_file).is_file())

    def test_config_paths_point_to_project_layout(self) -> None:
        self.assertEqual(config.PROJECT_ROOT, PROJECT_ROOT)
        self.assertEqual(config.RAW_DATA_DIR, PROJECT_ROOT / "data" / "raw")
        self.assertEqual(config.INTERIM_DATA_DIR, PROJECT_ROOT / "data" / "interim")
        self.assertEqual(config.PROCESSED_DATA_DIR, PROJECT_ROOT / "data" / "processed")
        self.assertEqual(config.MODELS_DIR, PROJECT_ROOT / "models")
        self.assertEqual(config.EDA_FIGURES_DIR, PROJECT_ROOT / "docs" / "figures")
        self.assertEqual(config.MLFLOW_DB_PATH, PROJECT_ROOT / "mlflow.db")
        self.assertEqual(config.MLFLOW_ARTIFACT_DIR, PROJECT_ROOT / "mlartifacts")
        self.assertEqual(config.MLFLOW_EXPERIMENT_NAME, "telco-churn-model-selection")
        self.assertEqual(config.MLFLOW_REGISTERED_MODEL_NAME, "telco-churn-classifier")
        self.assertEqual(config.MLFLOW_BEST_MODEL_ALIAS, "champion")
        self.assertEqual(config.DEFAULT_MODEL_PATH, PROJECT_ROOT / "models" / "churn_model.joblib")
        self.assertEqual(config.MODEL_PATH_ENV_VAR, "CHURN_MODEL_PATH")
        self.assertEqual(config.DEFAULT_DECISION_THRESHOLD, 0.5)
        self.assertEqual(config.DATABASE_URL_ENV_VAR, "DATABASE_URL")
        self.assertTrue(config.DEFAULT_DATABASE_URL.startswith("postgresql+psycopg://"))

    def test_dashboard_files_exist(self) -> None:
        relative_files = [
            "src/churn_prediction/dashboard.py",
            "src/churn_prediction/storage.py",
            "tests/test_dashboard.py",
            "tests/test_storage.py",
            ".streamlit/config.toml",
        ]
        for relative_file in relative_files:
            with self.subTest(relative_file=relative_file):
                self.assertTrue((PROJECT_ROOT / relative_file).is_file())


if __name__ == "__main__":
    unittest.main()
