# Customer Churn Prediction

A clean, reproducible starting point for a customer churn prediction machine learning project. The layout separates data, exploration, reusable source code, trained model artifacts, and tests so the project can grow without becoming messy.

> **Status:** Phase 1 (project scaffold) is complete. The folder layout, configuration, documentation, and smoke tests are in place. The modeling modules are documented placeholders to complete once the dataset and target definition are chosen.

## Repository

- GitHub: <https://github.com/Harsh-jha23/customer-churn-prediction>
- Default branch: `main`

## Roadmap

- [x] **Phase 1 — Project scaffold:** repository layout, dependencies, configuration, documentation, smoke tests, and Git setup.
- [ ] **Phase 2 — Data ingestion:** add the dataset, confirm the target definition, document the data dictionary, and add validation checks.
- [ ] **Phase 3 — Exploratory analysis:** univariate/bivariate analysis, class balance, leakage checks, and visualizations in `notebooks/`.
- [ ] **Phase 4 — Feature pipeline:** cleaning, encoding, scaling, and train/validation/test splits in `src/`.
- [ ] **Phase 5 — Model training:** baseline and comparison models with reproducible experiment settings.
- [ ] **Phase 6 — Evaluation:** business-aligned metrics, threshold selection, explainability, and error analysis.
- [ ] **Phase 7 — Prediction and handoff:** inference helpers, model card, and reproducible run instructions.

## Project structure

```text
customer-churn-prediction/
├── data/
│   ├── raw/                              # Original, immutable data (not committed)
│   ├── interim/                          # Intermediate cleaned/merged data (not committed)
│   ├── processed/                        # Model-ready features and splits (not committed)
│   └── README.md
├── notebooks/
│   └── 01_exploratory_analysis.ipynb     # Starter notebook for EDA
├── src/
│   └── churn_prediction/
│       ├── __init__.py
│       ├── config.py                     # Project paths and shared defaults
│       ├── data.py                       # Loading and validating raw data
│       ├── features.py                   # Feature engineering and preprocessing
│       ├── train.py                      # Training and saving models
│       ├── evaluate.py                   # Metrics and error analysis
│       └── predict.py                    # Scoring new customer records
├── models/                               # Trained model artifacts (not committed)
├── tests/
│   ├── __init__.py
│   └── test_project_structure.py
├── .gitignore
├── pyproject.toml                        # pytest and Ruff configuration
├── requirements.txt
└── README.md
```

## What each folder is for

| Folder | Purpose |
| --- | --- |
| `data/` | All dataset files. `raw/` holds the original, never-edited inputs; `interim/` holds in-progress cleaned data; `processed/` holds final model-ready tables and splits. Data files are ignored by Git. |
| `notebooks/` | Exploratory analysis, plots, and quick experiments. Move stable, reusable logic into `src/` instead of importing notebook code. |
| `src/` | The reusable Python package `churn_prediction`, split into focused modules for configuration, data loading, feature engineering, training, evaluation, and prediction. |
| `models/` | Saved trained pipelines, encoders, and model metadata (for example `.joblib` files). Artifacts are ignored by Git. |
| `tests/` | Automated checks for data validation, feature transformations, model behavior, and the project layout. |

## Getting started

Requires Python 3.11 or newer.

### 1. Create and activate a virtual environment

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Add the dataset

Place the original dataset in `data/raw/` (for example `data/raw/churn.csv`). Raw data is intentionally git-ignored. Update the default filename, target column, and required fields in `src/churn_prediction/config.py`, `data.py`, and `features.py` to match your dataset.

### 4. Open the starter notebook

Launch JupyterLab from the project root:

```bash
jupyter lab
```

Then open `notebooks/01_exploratory_analysis.ipynb`.

### 5. Run the checks

```bash
pytest
```

The smoke tests can also run with the standard library alone:

```bash
python -m unittest discover -s tests -v
```

## Suggested workflow

1. **Understand the data** in `notebooks/` and record key findings.
2. **Move reusable logic** for loading, cleaning, and feature engineering into `src/churn_prediction/`.
3. **Train and compare models** using `src/churn_prediction/train.py`, choosing metrics that reflect the business goal (for example recall on likely churners, not accuracy alone).
4. **Save artifacts** such as the fitted preprocessing + model pipeline in `models/`.
5. **Evaluate and explain** the final model with `evaluate.py` and `predict.py`.
6. **Add tests** for critical data rules and transformations before relying on the model.
7. **Update this README** and the roadmap whenever a phase is completed.

## Commit and push workflow

- Commit after each completed phase (or smaller logical change) with a meaningful message.
- Push to `origin/main` after each commit and verify the remote commit matches the local commit.
- Review `git status` and the staged diff before committing.
- Never commit raw or processed datasets, secrets, credentials, virtual environments, or large model artifacts; `.gitignore` covers these paths.

## Project conventions

- Keep `data/raw/` immutable; regenerate `interim/` and `processed/` data from code.
- Keep notebooks focused on exploration and storytelling; keep production logic in `src/`.
- Never commit datasets, model binaries, virtual environments, or `.env` files; see `.gitignore`.
- Pin exact package versions in `requirements.txt` once you move beyond the starter scaffold for reproducible environments.
- Optimize for the cost of false positives and false negatives in churn outreach, not accuracy alone.
