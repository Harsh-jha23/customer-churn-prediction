"""Project-wide paths and shared configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"
EDA_FIGURES_DIR = DOCS_DIR / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
TESTS_DIR = PROJECT_ROOT / "tests"

# IBM Telco Customer Churn dataset
DATASET_NAME = "IBM Telco Customer Churn"
DATASET_SOURCE_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
RAW_DATA_FILE = "Telco-Customer-Churn.csv"
RAW_DATA_PATH = RAW_DATA_DIR / RAW_DATA_FILE

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"
TARGET_NEGATIVE_LABEL = "No"
TARGET_POSITIVE_LABEL = "Yes"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
# ROC-AUC measures ranking quality across all thresholds; PR-AUC, recall,
# precision, and F1 are also reported to reflect the imbalanced churn class.
PRIMARY_METRIC = "roc_auc"

# MLflow tracking and model registry (local SQLite backend)
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
MLFLOW_ARTIFACT_DIR = PROJECT_ROOT / "mlartifacts"
MLFLOW_EXPERIMENT_NAME = "telco-churn-model-selection"
MLFLOW_REGISTERED_MODEL_NAME = "telco-churn-classifier"
MLFLOW_BEST_MODEL_ALIAS = "champion"

# Inference and FastAPI backend
DEFAULT_MODEL_PATH = MODELS_DIR / "churn_model.joblib"
MODEL_PATH_ENV_VAR = "CHURN_MODEL_PATH"
DEFAULT_DECISION_THRESHOLD = 0.5
# Optional API key. When set, scoring and monitoring endpoints require
# X-API-Key (or Authorization: Bearer) while /health and /ready stay public.
API_KEY_ENV_VAR = "CHURN_API_KEY"

# Prediction history persistence (PostgreSQL via SQLAlchemy + psycopg 3)
DATABASE_URL_ENV_VAR = "DATABASE_URL"
DEFAULT_DATABASE_URL = "postgresql+psycopg://churn:churn@localhost:5432/churn_prediction"

# Structured logging and production monitoring
LOG_LEVEL_ENV_VAR = "LOG_LEVEL"
DEFAULT_LOG_LEVEL = "INFO"
LOG_FORMAT_ENV_VAR = "LOG_FORMAT"
DEFAULT_LOG_FORMAT = "json"
REFERENCE_PROFILE_PATH_ENV_VAR = "CHURN_REFERENCE_PROFILE_PATH"
DEFAULT_REFERENCE_PROFILE_PATH = PROJECT_ROOT / "monitoring" / "reference_profile.json"
MONITORING_WINDOW_SIZE_ENV_VAR = "CHURN_MONITORING_WINDOW_SIZE"
DEFAULT_MONITORING_WINDOW_SIZE = 500
DRIFT_WARNING_THRESHOLD = 0.1
DRIFT_CRITICAL_THRESHOLD = 0.25


def ensure_project_dirs() -> None:
    """Create the data and model directories if they do not exist."""
    for directory in (
        RAW_DATA_DIR,
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
