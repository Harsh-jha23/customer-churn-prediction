"""Project-wide paths and shared configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
TESTS_DIR = PROJECT_ROOT / "tests"

# Defaults to confirm or adjust once the dataset and target definition are chosen.
TARGET_COLUMN = "churn"
RANDOM_STATE = 42
TEST_SIZE = 0.2
# TODO: Replace with the metric that matches the business objective.
PRIMARY_METRIC = "roc_auc"


def ensure_project_dirs() -> None:
    """Create the data and model directories if they do not exist."""
    for directory in (
        RAW_DATA_DIR,
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
