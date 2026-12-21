# Data Dictionary — IBM Telco Customer Churn

## Dataset provenance

| Property | Value |
| --- | --- |
| Dataset | IBM Telco Customer Churn |
| Upstream repository | [`IBM/telco-customer-churn-on-icp4d`](https://github.com/IBM/telco-customer-churn-on-icp4d) |
| Source URL | <https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv> |
| Local raw file | `data/raw/Telco-Customer-Churn.csv` (git-ignored) |
| File size | 970,457 bytes |
| SHA-256 | `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91` |
| Shape | 7,043 rows × 21 columns (20 input features + 1 target) |
| License / reuse | The upstream README lists the code pattern under Apache 2.0. Confirm IBM's terms before redistributing the raw dataset. |

The raw CSV is intentionally **not committed** to this repository. Download it into `data/raw/`; the download commands and checksum are documented in the root [README](../README.md). For data-quality profiling, customer patterns, and visualizations, see the [EDA report](eda_report.md).

## Loading the data with pandas

```python
from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/raw/Telco-Customer-Churn.csv")
df = pd.read_csv(DATA_PATH)

print(df.shape)  # (7043, 21)
df.info()
```

In this environment (pandas 3.0.6), the raw load produces:

- **18 text columns** reported as `str` (pandas 2.x displays text columns as `object`)
- **2 integer columns** (`int64`): `SeniorCitizen`, `tenure`
- **1 floating-point column** (`float64`): `MonthlyCharges`

Project helpers wrap this flow in `src/churn_prediction/data.py`:

```python
from churn_prediction.data import clean_telco_churn, load_raw_data, validate_telco_churn

raw_df = load_raw_data()
validate_telco_churn(raw_df)
df = clean_telco_churn(raw_df)
```

`load_raw_data()` reads the CSV with `pandas.read_csv`, `validate_telco_churn()` checks the schema and key rules, and `clean_telco_churn()` returns a typed copy without modifying the raw file.

## Feature dictionary

The **Raw dtype** column reflects `pd.read_csv` before any cleaning. The **Prepared dtype / role** column is the recommended type and role for analysis and modeling.

| # | Column | Raw dtype | Prepared dtype / role | Observed values and summary | Explanation |
| ---: | --- | --- | --- | --- | --- |
| 1 | `customerID` | `str` | `string` — identifier; exclude from model | 7,043 unique values, no duplicates; e.g. `7590-VHVEG` | Unique customer identifier used for joins and traceability. It has no predictive meaning and must be dropped before modeling. |
| 2 | `gender` | `str` | `category` — demographic | Female 3,488; Male 3,555 | Customer's gender. |
| 3 | `SeniorCitizen` | `int64` | `category` (0/1) — demographic | 0: 5,901; 1: 1,142 | Whether the customer is a senior citizen (1 = yes, 0 = no). Numeric-coded but categorical, not a continuous quantity. |
| 4 | `Partner` | `str` | `category` — demographic | No 3,641; Yes 3,402 | Whether the customer has a partner. |
| 5 | `Dependents` | `str` | `category` — demographic | No 4,933; Yes 2,110 | Whether the customer has dependents. |
| 6 | `tenure` | `int64` | `int64` — numeric (account) | 0–72 months; mean 32.37; median 29 | Number of months the customer has stayed with the company. |
| 7 | `PhoneService` | `str` | `category` — service | No 682; Yes 6,361 | Whether the customer has phone service. |
| 8 | `MultipleLines` | `str` | `category` — service | No 3,390; Yes 2,971; No phone service 682 | Whether the customer has multiple phone lines. `No phone service` distinguishes customers with no phone service from those with a single line. |
| 9 | `InternetService` | `str` | `category` — service | Fiber optic 3,096; DSL 2,421; No 1,526 | Customer's internet service type, or `No` when the customer has no internet service. |
| 10 | `OnlineSecurity` | `str` | `category` — service | No 3,498; Yes 2,019; No internet service 1,526 | Whether the customer subscribes to an online security add-on. |
| 11 | `OnlineBackup` | `str` | `category` — service | No 3,088; Yes 2,429; No internet service 1,526 | Whether the customer subscribes to an online backup add-on. |
| 12 | `DeviceProtection` | `str` | `category` — service | No 3,095; Yes 2,422; No internet service 1,526 | Whether the customer has a device protection plan. |
| 13 | `TechSupport` | `str` | `category` — service | No 3,473; Yes 2,044; No internet service 1,526 | Whether the customer subscribes to technical support. |
| 14 | `StreamingTV` | `str` | `category` — service | No 2,810; Yes 2,707; No internet service 1,526 | Whether the customer uses the streaming TV service. |
| 15 | `StreamingMovies` | `str` | `category` — service | No 2,785; Yes 2,732; No internet service 1,526 | Whether the customer uses the streaming movies service. |
| 16 | `Contract` | `str` | `category` (ordinal) — account | Month-to-month 3,875; One year 1,473; Two year 1,695 | Contract term. The categories have a natural order by length, but are stored as text. |
| 17 | `PaperlessBilling` | `str` | `category` (binary) — billing | No 2,872; Yes 4,171 | Whether the customer uses paperless billing. |
| 18 | `PaymentMethod` | `str` | `category` (nominal) — billing | Electronic check 2,365; Mailed check 1,612; Bank transfer (automatic) 1,544; Credit card (automatic) 1,522 | Customer's payment method. |
| 19 | `MonthlyCharges` | `float64` | `float64` — numeric (billing) | 18.25–118.75; mean 64.76; median 70.35; no missing values | Amount charged to the customer monthly. |
| 20 | `TotalCharges` | `str` (raw) → `float64` (prepared) | `float64` — numeric (billing) | 7,032 parseable values: 18.80–8,684.80, mean 2,283.30, median 1,397.48; plus 11 blank strings | Total amount charged to the customer. The 11 blanks all belong to customers with `tenure == 0`; the prepared loader maps them to `0.0`. |
| 21 | `Churn` | `str` | `category` / binary — **target** | No 5,174 (73.46%); Yes 1,869 (26.54%) | Target variable: whether the customer churned (left the company). Positive class is `Yes`. |

After `clean_telco_churn()`, `TotalCharges` has 7,043 non-missing `float64` values with mean 2,279.73 and median 1,394.55 because the 11 zero-tenure blanks become `0.0`.

## Data types at a glance

| Raw pandas dtype | Columns | Meaning and modeling notes |
| --- | --- | --- |
| `str` (text) | 18 columns, including `customerID` and the target `Churn` | Text and categorical values. All are low-cardinality (2–4 levels) except `customerID`, which is unique. In pandas 2.x these columns appear as `object`. The Phase 4 preprocessing pipeline in `src/churn_prediction/features.py` imputes and one-hot encodes the 16 categorical features, while `customerID` is dropped before modeling. |
| `int64` (integer) | `SeniorCitizen`, `tenure` | `tenure` is a count of months (discrete numeric). `SeniorCitizen` is a 0/1 flag and should be treated as binary categorical, not as a continuous number. |
| `float64` (decimal) | `MonthlyCharges` | Continuous numeric value. `TotalCharges` becomes `float64` after typed cleaning. |

Additional notes:

- There are no date/time columns, boolean columns, or native `category` columns in the raw CSV.
- The three numeric quantities have very different scales: `tenure` spans 0–72, `MonthlyCharges` spans 18.25–118.75, and `TotalCharges` spans 0–8,684.80 after preparation. Linear and distance-based models will need scaling; tree-based models are less sensitive, but all models should use one consistent preprocessing pipeline.
- Monetary units are not documented in the CSV; treat charge values as amounts in the dataset's original units.

## Target variable: `Churn`

- **Definition:** whether the customer churned (left the company).
- **Raw values:** `No` or `Yes` (text).
- **Positive class:** `Yes` (encoded as `1` during modeling); `No` is encoded as `0`.
- **Class balance:** 5,174 `No` (73.46%) vs 1,869 `Yes` (26.54%), roughly 2.8 non-churners for every churner. This is a moderate class imbalance.
- **Modeling implications:** use a stratified train/test split, do not rely on accuracy alone, and evaluate precision, recall, F1, ROC-AUC, or PR-AUC for the churn class. Choose a probability threshold based on the relative cost of false positives (wasted retention offers) and false negatives (missed churners).
- **Leakage rule:** never use `Churn` as an input feature, and drop `customerID` before fitting.

## Data quality checks

- **Shape:** 7,043 rows × 21 columns.
- **Duplicates:** no duplicate rows and no duplicate `customerID` values.
- **Missing cells:** `df.isna()` reports zero missing cells in the raw load, but 11 `TotalCharges` entries are a single space (`" "`). All 11 rows have `tenure == 0` and `Churn == "No"`.
- **`TotalCharges` typing:** because of those 11 spaces, pandas reads `TotalCharges` as text. `clean_telco_churn()` converts it with `pd.to_numeric(..., errors="coerce")`, rejects any unparseable value, requires every blank to have `tenure == 0`, and then maps the blanks to `0.0`. The raw CSV is never edited.
- **Target labels:** only `Yes` and `No` appear, and no target values are missing.
- **Valid non-missing categories:** `No phone service` (682 rows) in `MultipleLines` corresponds to `PhoneService == "No"`. `No internet service` (1,526 rows) in the six internet add-on columns corresponds to `InternetService == "No"`. These are real category levels, not missing data.
- **Identifiers:** `customerID` is unique for every row; keep it for joins and traceability, but exclude it from model features.

## Early descriptive signals

These are descriptive patterns to investigate in Phase 3, not causal claims:

| Segment | Churn rate |
| --- | ---: |
| Contract: Month-to-month / One year / Two year | 42.7% / 11.3% / 2.8% |
| Internet service: Fiber optic / DSL / No internet | 41.9% / 19.0% / 7.4% |
| Payment method: Electronic check / Mailed check / Bank transfer / Credit card | 45.3% / 19.1% / 16.7% / 15.2% |
| Tenure: 0–6 / 7–12 / 13–24 / 25–48 / 49–72 months | 52.9% / 35.9% / 28.7% / 20.4% / 9.5% |
