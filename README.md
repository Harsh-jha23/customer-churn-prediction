# Customer Churn Prediction

A clean, reproducible machine learning project for predicting customer churn using the **IBM Telco Customer Churn** dataset. The layout separates data, exploration, reference documentation, reusable source code, trained model artifacts, and tests so the project can grow without becoming messy.

> **Status:** Phase 2 (data ingestion) is complete. The IBM Telco Customer Churn CSV is loaded with pandas, validated, and typed by the `churn_prediction.data` module, with a full data dictionary and loader tests. Feature engineering and modeling modules remain documented placeholders for later phases.

## Repository

- GitHub: <https://github.com/Harsh-jha23/customer-churn-prediction>
- Default branch: `main`

## Roadmap

- [x] **Phase 1 — Project scaffold:** repository layout, dependencies, configuration, documentation, smoke tests, and Git setup.
- [x] **Phase 2 — Data ingestion:** add the IBM Telco Customer Churn dataset, loader, validation, typed cleaning, data dictionary, and tests.
- [ ] **Phase 3 — Exploratory analysis:** univariate/bivariate analysis, class balance, leakage checks, and visualizations in `notebooks/`.
- [ ] **Phase 4 — Feature pipeline:** cleaning, encoding, scaling, and train/validation/test splits in `src/`.
- [ ] **Phase 5 — Model training:** baseline and comparison models with reproducible experiment settings.
- [ ] **Phase 6 — Evaluation:** business-aligned metrics, threshold selection, explainability, and error analysis.
- [ ] **Phase 7 — Prediction and handoff:** inference helpers, model card, and reproducible run instructions.

## Dataset

The project uses the [IBM Telco Customer Churn dataset](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) (`Telco-Customer-Churn.csv`) from IBM's `telco-customer-churn-on-icp4d` repository.

- **Local raw path:** `data/raw/Telco-Customer-Churn.csv` (git-ignored)
- **Shape:** 7,043 customer records × 21 columns (20 input features + target)
- **SHA-256:** `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`
- **Raw pandas dtypes (pandas 3.x):** 18 `str`, 2 `int64` (`SeniorCitizen`, `tenure`), 1 `float64` (`MonthlyCharges`)
- **Type fix:** `TotalCharges` loads as text because 11 rows contain a blank space; all 11 have `tenure == 0`. The typed loader converts it to `float64` and maps those blanks to `0.0` after validation.
- **Target:** `Churn` is binary (`No` / `Yes`): 5,174 `No` (73.46%) and 1,869 `Yes` (26.54%), a moderately imbalanced target.
- **Data quality:** no duplicate rows or customer IDs, no `NaN` cells reported on raw load, and all 11 blank `TotalCharges` values belong to zero-tenure, non-churning customers.

See [`docs/data_dictionary.md`](docs/data_dictionary.md) for the explanation of every feature, the target variable, raw vs. prepared data types, quality checks, and early descriptive signals.

### Loading the data with pandas

```python
from churn_prediction.data import clean_telco_churn, load_raw_data, validate_telco_churn

raw_df = load_raw_data()          # pd.read_csv on data/raw/Telco-Customer-Churn.csv
validate_telco_churn(raw_df)      # schema, IDs, target labels, missing cells
df = clean_telco_churn(raw_df)    # typed copy; TotalCharges -> float64
```

The reusable loader, validator, and cleaning function live in `src/churn_prediction/data.py`, and the starter notebook loads the same file directly with pandas.

## Project structure

```text
customer-churn-prediction/
├── data/
│   ├── raw/                              # Original IBM CSV downloaded here (not committed)
│   ├── interim/                          # Intermediate cleaned/merged data (not committed)
│   ├── processed/                        # Model-ready features and splits (not committed)
│   └── README.md                         # Dataset source, checksum, and folder conventions
├── docs/
│   └── data_dictionary.md                # Feature definitions, dtypes, target, and quality notes
├── notebooks/
│   └── 01_exploratory_analysis.ipynb     # Loads the dataset with pandas and inspects its schema
├── src/
│   └── churn_prediction/
│       ├── __init__.py
│       ├── config.py                     # Project paths and dataset constants
│       ├── data.py                       # Loading, validation, and typed cleaning
│       ├── features.py                   # Feature engineering and preprocessing
│       ├── train.py                      # Training and saving models
│       ├── evaluate.py                   # Metrics and error analysis
│       └── predict.py                    # Scoring new customer records
├── models/                               # Trained model artifacts (not committed)
├── tests/
│   ├── __init__.py
│   ├── test_data.py                      # Loader, validation, and typing tests
│   └── test_project_structure.py         # Project layout smoke tests
├── .gitignore
├── pyproject.toml                        # pytest and Ruff configuration
├── requirements.txt
└── README.md
```

## What each folder is for

| Folder | Purpose |
| --- | --- |
| `data/` | All dataset files. `raw/` holds the original, never-edited IBM CSV; `interim/` holds in-progress cleaned data; `processed/` holds final model-ready tables and splits. Data files are ignored by Git. |
| `docs/` | Project reference documentation, including the data dictionary with every feature, target definition, data types, and data quality notes. |
| `notebooks/` | Data loading, exploratory analysis, plots, and quick experiments. The starter notebook loads the IBM dataset with pandas. Move stable, reusable logic into `src/` instead of importing notebook code. |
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

### 3. Download the dataset

The raw CSV is not committed to Git. Download it from IBM's repository into `data/raw/`.

Windows (PowerShell):

```powershell
$url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
Invoke-WebRequest -Uri $url -OutFile "data/raw/Telco-Customer-Churn.csv"
(Get-FileHash "data/raw/Telco-Customer-Churn.csv" -Algorithm SHA256).Hash.ToLower()
```

macOS / Linux:

```bash
curl -L -o data/raw/Telco-Customer-Churn.csv \
  "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
shasum -a 256 data/raw/Telco-Customer-Churn.csv
```

Verify the SHA-256 checksum is:

```text
16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91
```

### 4. Open the starter notebook

Launch JupyterLab from the project root:

```bash
jupyter lab
```

Then open `notebooks/01_exploratory_analysis.ipynb`. It loads `data/raw/Telco-Customer-Churn.csv` with pandas, prints the shape, and inspects dtypes, missing values, `TotalCharges`, and the churn distribution.

### 5. Run the checks

```bash
pytest
```

The tests can also run with the standard library test runner:

```bash
python -m unittest discover -s tests -v
```

## Suggested workflow

1. **Understand the data** in `notebooks/` and record key findings. Start with the existing data dictionary in `docs/`.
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
