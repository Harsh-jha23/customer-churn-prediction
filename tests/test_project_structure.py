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
            "requirements-dev.txt",
            ".gitignore",
            "docs/data_dictionary.md",
            "docs/eda_report.md",
            "docs/model_comparison.md",
            "docs/explainability.md",
            "docs/mlflow_tracking.md",
            "docs/api.md",
            "docs/dashboard.md",
            "docs/database.md",
            "docs/docker.md",
            "docs/monitoring.md",
            "docs/testing.md",
            "monitoring/README.md",
            "Dockerfile",
            ".dockerignore",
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
        self.assertEqual(config.API_KEY_ENV_VAR, "CHURN_API_KEY")
        self.assertEqual(config.DEFAULT_DECISION_THRESHOLD, 0.5)
        self.assertEqual(config.DATABASE_URL_ENV_VAR, "DATABASE_URL")
        self.assertTrue(config.DEFAULT_DATABASE_URL.startswith("postgresql+psycopg://"))
        self.assertEqual(config.LOG_LEVEL_ENV_VAR, "LOG_LEVEL")
        self.assertEqual(config.DEFAULT_LOG_LEVEL, "INFO")
        self.assertEqual(config.LOG_FORMAT_ENV_VAR, "LOG_FORMAT")
        self.assertEqual(config.DEFAULT_LOG_FORMAT, "json")
        self.assertEqual(config.REFERENCE_PROFILE_PATH_ENV_VAR, "CHURN_REFERENCE_PROFILE_PATH")
        self.assertEqual(
            config.DEFAULT_REFERENCE_PROFILE_PATH,
            PROJECT_ROOT / "monitoring" / "reference_profile.json",
        )
        self.assertEqual(config.MONITORING_WINDOW_SIZE_ENV_VAR, "CHURN_MONITORING_WINDOW_SIZE")
        self.assertEqual(config.DEFAULT_MONITORING_WINDOW_SIZE, 500)
        self.assertLess(config.DRIFT_WARNING_THRESHOLD, config.DRIFT_CRITICAL_THRESHOLD)

    def test_monitoring_modules_and_tests_exist(self) -> None:
        relative_files = [
            "src/churn_prediction/logging_config.py",
            "src/churn_prediction/monitoring.py",
            "tests/unit/test_logging_unit.py",
            "tests/unit/test_monitoring_unit.py",
            "tests/integration/test_monitoring_integration.py",
        ]
        for relative_file in relative_files:
            with self.subTest(relative_file=relative_file):
                self.assertTrue((PROJECT_ROOT / relative_file).is_file())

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

    def test_docker_files_define_stack_and_exclude_secrets_and_assets(self) -> None:
        dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
        compose = (PROJECT_ROOT / "compose.yaml").read_text(encoding="utf-8")
        dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
        docs = (PROJECT_ROOT / "docs" / "docker.md").read_text(encoding="utf-8")

        self.assertIn("FROM python:3.12-slim", dockerfile)
        self.assertIn("uvicorn", dockerfile)
        self.assertIn("churn_prediction.api:app", dockerfile)
        self.assertIn("USER app", dockerfile)
        self.assertIn("HEALTHCHECK", dockerfile)
        self.assertIn("/health", dockerfile)
        requirements = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertNotIn("pytest", requirements)
        self.assertNotIn("jupyterlab", requirements)

        for service in ("postgres:", "api:", "dashboard:"):
            self.assertIn(service, compose)
        self.assertIn("healthcheck:", compose)
        self.assertIn("/ready", compose)
        self.assertIn("depends_on:", compose)
        self.assertIn("condition: service_healthy", compose)
        self.assertIn("postgresql+psycopg://", compose)
        self.assertIn("./models:/app/models:ro", compose)
        self.assertIn("./monitoring:/app/monitoring:ro", compose)
        self.assertIn("./data:/app/data:ro", compose)
        self.assertIn("LOG_LEVEL", compose)
        self.assertIn("LOG_FORMAT", compose)
        self.assertIn("CHURN_REFERENCE_PROFILE_PATH", compose)
        self.assertIn("CHURN_MONITORING_WINDOW_SIZE", compose)
        self.assertIn("CHURN_API_KEY", compose)
        self.assertIn("127.0.0.1", compose)
        self.assertIn("churn_postgres_data", compose)
        self.assertIn("_stcore/health", compose)
        env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
        for variable in (
            "LOG_LEVEL=INFO",
            "LOG_FORMAT=json",
            "CHURN_REFERENCE_PROFILE_PATH=monitoring/reference_profile.json",
            "CHURN_MONITORING_WINDOW_SIZE=500",
            "CHURN_API_KEY=",
            "POSTGRES_BIND_ADDRESS=127.0.0.1",
        ):
            self.assertIn(variable, env_example)

        ignore_patterns = {line.strip() for line in dockerignore.splitlines() if line.strip()}
        for pattern in (".env", ".env.*", ".venv", "data", "models", "mlflow.db"):
            self.assertIn(pattern, ignore_patterns)

        self.assertIn("docker compose up --build -d", docs)
        self.assertIn("POSTGRES_PASSWORD", docs)

    def test_pytest_and_github_actions_workflows_exist(self) -> None:
        tests_workflow = (PROJECT_ROOT / ".github" / "workflows" / "tests.yml").read_text(
            encoding="utf-8"
        )
        docker_workflow = (PROJECT_ROOT / ".github" / "workflows" / "docker.yml").read_text(
            encoding="utf-8"
        )
        pyproject = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        testing_docs = (PROJECT_ROOT / "docs" / "testing.md").read_text(encoding="utf-8")

        self.assertTrue((PROJECT_ROOT / "tests" / "unit").is_dir())
        self.assertTrue((PROJECT_ROOT / "tests" / "integration").is_dir())
        self.assertTrue((PROJECT_ROOT / "tests" / "conftest.py").is_file())

        for workflow in (tests_workflow, docker_workflow):
            self.assertIn("push:", workflow)
            self.assertIn("pull_request:", workflow)
            self.assertIn("actions/checkout@v4", workflow)
        self.assertIn("actions/setup-python@v5", tests_workflow)
        self.assertIn("ruff check src tests", tests_workflow)
        self.assertIn("ruff format --check src tests", tests_workflow)
        self.assertIn('pytest -m "not integration"', tests_workflow)
        self.assertIn('pytest -m "integration"', tests_workflow)
        self.assertIn("services:", tests_workflow)
        self.assertIn("postgres:16-alpine", tests_workflow)
        self.assertIn("CHURN_TEST_POSTGRES_URL", tests_workflow)
        self.assertIn("requirements-dev.txt", tests_workflow)
        self.assertIn("docker compose config --quiet", docker_workflow)
        self.assertIn("docker build", docker_workflow)
        self.assertIn("churn_prediction.monitoring", docker_workflow)
        self.assertIn("churn_prediction.logging_config", docker_workflow)
        self.assertIn("/health", docker_workflow)

        for marker in ("unit:", "integration:", "postgres:"):
            self.assertIn(marker, pyproject)
        self.assertIn("CHURN_TEST_POSTGRES_URL", testing_docs)
        self.assertIn("docs/monitoring.md", testing_docs)


if __name__ == "__main__":
    unittest.main()
