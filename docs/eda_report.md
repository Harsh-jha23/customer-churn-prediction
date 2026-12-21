# Exploratory Data Analysis — IBM Telco Customer Churn

This report profiles the cleaned IBM Telco Customer Churn dataset: data quality (missing values, duplicates, outliers), class balance, customer patterns, and modeling implications. The executable version is [`notebooks/01_exploratory_analysis.ipynb`](../notebooks/01_exploratory_analysis.ipynb), and the reusable summarization and plotting code is in [`src/churn_prediction/eda.py`](../src/churn_prediction/eda.py).

- **Rows:** 7,043 customers
- **Columns:** 21 (customer ID + 19 predictive features + target `Churn`)
- **Raw file:** `data/raw/Telco-Customer-Churn.csv` (git-ignored)
- **Seed:** `RANDOM_STATE = 42` (for later modeling phases)
- **Data dictionary:** [`docs/data_dictionary.md`](data_dictionary.md)

## Executive summary

- **Missing values:** No `NaN` cells are reported by pandas on raw load or after cleaning. However, 11 raw `TotalCharges` entries are a single blank space (`" "`). All 11 belong to customers with `tenure == 0` and `Churn == "No"`; the typed loader maps them to `0.0`. No rows are dropped.
- **Duplicates:** 0 exact duplicate rows and 0 duplicate `customerID` values. Ignoring `customerID`, 33 attribute profiles occur more than once (73 rows, about 1% of data); 18 of those profiles contain both churn labels. These are distinct customers with identical attributes, not duplicate records.
- **Outliers:** Across the full dataset, 0 numeric values fall outside the 1.5×IQR fences or have `|z| > 3`. `TotalCharges` is right-skewed (skewness 0.96) but its maximum (8,684.80) is a legitimate long-tenure customer. Within the churned subgroup, boxplots flag 23 tenure values (70–72 months) and 109 `TotalCharges` values above 5,626.50 as groupwise tail points; these are legitimate high-tenure churners and should not be discarded as data errors.
- **Class imbalance:** `Churn = No` has 5,174 customers (73.46%); `Churn = Yes` has 1,869 (26.54%), a **2.77:1** imbalance. Accuracy alone is misleading; use stratified splits and evaluate PR-AUC, ROC-AUC, recall, precision, and F1 for the churn class.
- **Strongest churn signals:** `tenure` (rank-biserial −0.48; median 10 months for churners vs 38 for retained customers), `Contract` (Cramér's V 0.41), `OnlineSecurity` (0.35), `TechSupport` (0.34), `InternetService` (0.32), `PaymentMethod` (0.30), and `TotalCharges` (rank-biserial −0.30).
- **Highest-risk segment:** Month-to-month + Fiber optic + Electronic check = **60.4% churn** (n = 1,307). Adding `tenure <= 12` raises it to **71.2%** (n = 631).
- **Lowest-risk segment:** Two-year contract + no internet service = **0.8% churn** (n = 638). Two-year contracts overall churn at 2.8%.
- **Little or no signal:** `gender` (Cramér's V 0.008, p = 0.487), `PhoneService` (0.011, p = 0.339), and `MultipleLines` (0.040, p = 0.0035 but negligible effect).
- **Redundancy to handle in Phase 4:** `TotalCharges` correlates with `tenure` at 0.83 and is almost identical to `tenure × MonthlyCharges` (Pearson r = 0.9996; mean absolute difference 45.02, max 373.25). Verify whether to keep both in linear models or replace with an engineered average-monthly-charge feature.

---

## 1. Data quality

### 1.1 Missing values

| Check | Result | Treatment |
| --- | ---: | --- |
| Raw `NaN` cells | 0 | Nothing to impute |
| Cleaned `NaN` cells | 0 | Nothing to impute |
| Blank/whitespace `TotalCharges` strings (raw) | 11 | Mapped to `0.0` by `clean_telco_churn()` |
| Blank `TotalCharges` with `tenure == 0` | 11 of 11 | Rule validated before mapping |
| Blank `TotalCharges` with `Churn == "No"` | 11 of 11 | All are retained customers |
| Zero `TotalCharges` after cleaning | 11 | Same 11 zero-tenure customers |
| `No phone service` in `MultipleLines` | 682 | Valid category level, not missing |
| `No internet service` in internet add-ons | 1,526 | Valid category level, not missing |

`TotalCharges` is read as text only because of those 11 blank strings. After cleaning it is `float64` with no missing values and mean 2,279.73, median 1,394.55. The 11 blank-charge customers have monthly charges ranging from 19.70 to 80.85 and zero tenure; they are kept and are not churners.

### 1.2 Duplicates

| Check | Result |
| --- | ---: |
| Exact duplicate rows (all 21 columns, including `customerID`) | 0 |
| Duplicate `customerID` values | 0 |
| Repeated profiles ignoring `customerID` | 33 profiles, 73 rows |
| Repeated profiles containing both churn labels | 18 profiles, 42 rows |
| Profile group sizes (ignoring `customerID`) | 27 pairs, 5 triples, 1 group of four |

There are no duplicate records in the data-entry sense. The repeated 19-feature profiles belong to different customers and should be kept; they indicate that some customers with identical observed attributes still have different churn outcomes, which caps how well any model can separate them.

### 1.3 Outliers

Numeric summary across all 7,043 rows:

| Feature | Min | Q1 | Median | Mean | Q3 | Max | Skew | 1.5×IQR fences | IQR outliers | `\|z\| > 3` | Max `\|z\|` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `tenure` | 0.00 | 9.00 | 29.00 | 32.37 | 55.00 | 72.00 | 0.24 | −60.00 to 124.00 | 0 | 0 | 1.61 |
| `MonthlyCharges` | 18.25 | 35.50 | 70.35 | 64.76 | 89.85 | 118.75 | −0.22 | −46.02 to 171.38 | 0 | 0 | 1.79 |
| `TotalCharges` | 0.00 | 398.55 | 1,394.55 | 2,279.73 | 3,786.60 | 8,684.80 | 0.96 | −4,683.52 to 8,868.67 | 0 | 0 | 2.83 |

Interpretation:

- **No overall outliers:** no value is outside the full-sample 1.5×IQR fences, and no standardized score exceeds 3 in magnitude.
- **Right skew in `TotalCharges`:** expected because total spend accumulates with tenure; the maximum 8,684.80 belongs to a long-tenure customer. The 11 zero values are the imputed blanks for zero-tenure customers, not data errors.
- **Groupwise tail points:** when whiskers are computed separately by churn status, the `Churn = Yes` group flags 23 `tenure` values (70–72 months; upper fence 69.50) and 109 `TotalCharges` values above 5,626.50 (minimum flagged 5,638.30, maximum 8,684.80) as points beyond its whiskers. The retained group has no groupwise outliers, and `MonthlyCharges` has none in either group. These long-tenure churners are plausible and informative, so keep them. Tree-based models are robust to these tails; for linear or distance-based models, consider `log1p(TotalCharges)` or robust scaling.

### 1.4 Class imbalance

| Churn | Customers | Share |
| --- | ---: | ---: |
| `No` | 5,174 | 73.46% |
| `Yes` | 1,869 | 26.54% |
| **Total** | **7,043** | **100.00%** |

The non-churners outnumber churners **2.77 to 1**. A model that predicts `No` for everyone would score 73.46% accuracy while catching zero churners. Phase 4/5 should therefore:

- use a **stratified** train/test split so both sets keep the 26.54% churn rate;
- track **PR-AUC, ROC-AUC, recall, precision, F1, and confusion-matrix counts** for `Yes`;
- consider class weights, probability-threshold tuning, or training-only resampling rather than optimizing accuracy.

---

## 2. Customer patterns

### 2.1 Numeric features by churn

| Feature | Retained mean | Churned mean | Retained median | Churned median | Mann-Whitney p | Rank-biserial r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tenure` | 37.57 | 17.98 | 38.00 | 10.00 | 2.42e-208 | −0.480 |
| `MonthlyCharges` | 61.27 | 74.44 | 64.43 | 79.65 | 3.31e-54 | 0.242 |
| `TotalCharges` | 2,549.91 | 1,531.80 | 1,679.52 | 703.55 | 5.68e-83 | −0.301 |

- **Churners are much newer customers:** median tenure 10 months vs 38 months, and mean tenure 18.0 vs 37.6. Tenure has the strongest univariate association with churn.
- **Churners pay more per month:** median `MonthlyCharges` 79.65 vs 64.43, consistent with fiber-optic and add-on-heavy plans being higher risk.
- **Churners have lower lifetime charges:** median `TotalCharges` 703.55 vs 1,679.52, mostly because they have not stayed long enough to accumulate high totals.

Pearson correlations among numeric features and churn (`Churn` coded `Yes = 1`):

| | `tenure` | `MonthlyCharges` | `TotalCharges` | `SeniorCitizen` | `Churn (Yes=1)` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tenure` | 1.00 | 0.25 | 0.83 | 0.02 | −0.35 |
| `MonthlyCharges` | 0.25 | 1.00 | 0.65 | 0.22 | 0.19 |
| `TotalCharges` | 0.83 | 0.65 | 1.00 | 0.10 | −0.20 |
| `SeniorCitizen` | 0.02 | 0.22 | 0.10 | 1.00 | 0.15 |
| `Churn (Yes=1)` | −0.35 | 0.19 | −0.20 | 0.15 | 1.00 |

**Derived-feature finding:** `TotalCharges` is almost exactly `tenure × MonthlyCharges` (r = 0.9996; mean absolute difference 45.02; max absolute difference 373.25). It is largely a deterministic combination of tenure and monthly price. For linear models this creates multicollinearity; for any model, consider comparing `TotalCharges` against an average-monthly-charge feature (`TotalCharges / tenure` with an explicit rule for `tenure == 0`).

### 2.2 Categorical features and churn

All 16 categorical features, sorted by effect size. Cramér's V comes from a chi-square test of independence on the full contingency table; levels list churn rate with customer count. Very small p-values reflect the large sample size, so effect size is more useful than significance alone.

| Feature | Cramér's V | p-value | Churn rate by level (n) |
| --- | ---: | ---: | --- |
| `Contract` | 0.410 | 5.86e-258 | Month-to-month 42.7% (3,875); One year 11.3% (1,473); Two year 2.8% (1,695) |
| `OnlineSecurity` | 0.347 | 2.66e-185 | No 41.8% (3,498); Yes 14.6% (2,019); No internet service 7.4% (1,526) |
| `TechSupport` | 0.343 | 1.44e-180 | No 41.6% (3,473); Yes 15.2% (2,044); No internet service 7.4% (1,526) |
| `InternetService` | 0.322 | 9.57e-160 | Fiber optic 41.9% (3,096); DSL 19.0% (2,421); No 7.4% (1,526) |
| `PaymentMethod` | 0.303 | 3.68e-140 | Electronic check 45.3% (2,365); Mailed check 19.1% (1,612); Bank transfer 16.7% (1,544); Credit card 15.2% (1,522) |
| `OnlineBackup` | 0.292 | 2.08e-131 | No 39.9% (3,088); Yes 21.5% (2,429); No internet service 7.4% (1,526) |
| `DeviceProtection` | 0.282 | 5.51e-122 | No 39.1% (3,095); Yes 22.5% (2,422); No internet service 7.4% (1,526) |
| `StreamingTV` | 0.231 | 5.53e-82 | No 33.5% (2,810); Yes 30.1% (2,707); No internet service 7.4% (1,526) |
| `StreamingMovies` | 0.231 | 2.67e-82 | No 33.7% (2,785); Yes 29.9% (2,732); No internet service 7.4% (1,526) |
| `PaperlessBilling` | 0.191 | 4.07e-58 | Yes 33.6% (4,171); No 16.3% (2,872) |
| `Dependents` | 0.164 | 4.92e-43 | No 31.3% (4,933); Yes 15.5% (2,110) |
| `SeniorCitizen` | 0.150 | 1.51e-36 | 1 (senior) 41.7% (1,142); 0 23.6% (5,901) |
| `Partner` | 0.150 | 2.14e-36 | No 33.0% (3,641); Yes 19.7% (3,402) |
| `MultipleLines` | 0.040 | 0.0035 | Yes 28.6% (2,971); No 25.0% (3,390); No phone service 24.9% (682) |
| `PhoneService` | 0.011 | 0.339 | Yes 26.7% (6,361); No 24.9% (682) |
| `gender` | 0.008 | 0.487 | Female 26.9% (3,488); Male 26.2% (3,555) |

Key patterns:

- **Contract length is the strongest categorical signal.** Month-to-month customers churn at 42.7%, about 3.8× one-year customers (11.3%) and 15× two-year customers (2.8%).
- **Fiber optic is the highest-risk internet service.** It churns at 41.9% vs DSL 19.0% and no internet 7.4%. The gap persists inside every contract type (see section 2.4).
- **Electronic check is the highest-risk payment method.** It churns at 45.3%; automatic payment methods are 15.2–16.7%.
- **Security and support add-ons are associated with lower churn.** Among internet users, OnlineSecurity is 14.6% (subscribed) vs 41.8% (not subscribed), TechSupport is 15.2% vs 41.6%, OnlineBackup is 21.5% vs 39.9%, and DeviceProtection is 22.5% vs 39.1%. Streaming TV/movies show much smaller gaps (30.1% vs 33.5% and 29.9% vs 33.7%). These are associations and are likely confounded with contract type, tenure, and service bundle.
- **Household and demographic patterns:** senior citizens 41.7% vs 23.6%; no partner 33.0% vs 19.7%; no dependents 31.3% vs 15.5%. `gender` and `PhoneService` show no meaningful difference, and `MultipleLines` has a negligible effect size.
- **Paperless billing** is associated with higher churn (33.6% vs 16.3%), possibly because it tracks month-to-month and younger/electronic-check customers.

### 2.3 Tenure buckets

| Tenure bucket (months) | Customers | Churn rate |
| --- | ---: | ---: |
| 0–6 | 1,481 | 52.94% |
| 7–12 | 705 | 35.89% |
| 13–24 | 1,024 | 28.71% |
| 25–48 | 1,594 | 20.39% |
| 49–72 | 2,239 | 9.51% |

Churn risk falls steadily with tenure: 52.9% in the first six months vs 9.5% after four years. Early-lifecycle customers are the clearest retention priority.

### 2.4 Combined risk segments

Churn rate by contract and internet service (rate, with n):

| Contract | Fiber optic | DSL | No internet | Overall by contract |
| --- | --- | --- | --- | ---: |
| Month-to-month | 54.6% (2,128) | 32.2% (1,223) | 18.9% (524) | 42.7% |
| One year | 19.3% (539) | 9.3% (570) | 2.5% (364) | 11.3% |
| Two year | 7.2% (429) | 1.9% (628) | 0.8% (638) | 2.8% |

Notable segments:

| Segment | Customers | Share | Churners | Churn rate |
| --- | ---: | ---: | ---: | ---: |
| **All customers (baseline)** | 7,043 | 100.00% | 1,869 | 26.54% |
| Month-to-month + Fiber optic + Electronic check + tenure ≤ 12 | 631 | 8.96% | 449 | 71.16% |
| Month-to-month + Fiber optic + Electronic check | 1,307 | 18.56% | 789 | 60.37% |
| Month-to-month + tenure ≤ 6 | 1,413 | 20.06% | 780 | 55.20% |
| Month-to-month + Fiber optic | 2,128 | 30.21% | 1,162 | 54.61% |
| Electronic check | 2,365 | 33.58% | 1,071 | 45.29% |
| Month-to-month | 3,875 | 55.02% | 1,655 | 42.71% |
| Fiber optic | 3,096 | 43.96% | 1,297 | 41.89% |
| Two year + No internet | 638 | 9.06% | 5 | 0.78% |

The highest-risk combination is a new month-to-month fiber customer paying by electronic check: 71.2% churn in a group of 631 customers (8.96% of the dataset). The lowest-risk combination is a two-year customer with no internet service: 0.8% churn in 638 customers. These segments are descriptive, not causal; they should guide feature engineering and threshold/business analysis rather than become hard-coded rules.

---

## 3. Visualizations

All figures are generated by `generate_eda_figures()` in `src/churn_prediction/eda.py` and saved under `docs/figures/`.

### 3.1 Class imbalance

![Churn class balance](figures/01_target_imbalance.png)

*5,174 non-churners (73.46%) vs 1,869 churners (26.54%); 2.77 non-churners per churner.*

### 3.2 Numeric distributions by churn

![Numeric feature distributions by churn](figures/02_numeric_distributions_by_churn.png)

*Churners concentrate at low tenure, higher monthly charges, and lower total charges. `TotalCharges` is strongly right-skewed.*

### 3.3 Numeric boxplots by churn

![Numeric feature boxplots by churn](figures/03_numeric_boxplots_by_churn.png)

*Boxes span Q1–Q3; diamonds show means; dots are points beyond group-specific whiskers. There are no full-sample IQR or `|z| > 3` outliers, but the churned subgroup shows 23 high-tenure points and 109 high-`TotalCharges` points — all legitimate customers.*

### 3.4 Key categorical churn rates

![Categorical churn rates](figures/04_categorical_churn_rates.png)

*Dashed line is the overall 26.5% churn rate. Contract, internet service, payment method, and the security/support add-ons separate churn rates most strongly.*

### 3.5 Tenure buckets and risk segments

![Tenure and risk segments](figures/05_tenure_and_risk_segments.png)

*Churn falls from 52.9% in the first six months to 9.5% after four years. The combined month-to-month + fiber + electronic-check + new-customer segment reaches 71.2% churn.*

### 3.6 Contract and internet service interaction

![Churn heatmap by contract and internet service](figures/06_contract_internet_heatmap.png)

*Fiber optic is the highest-churn internet type within every contract, and month-to-month fiber is the highest-risk cell at 54.6%. Two-year contracts consistently have the lowest churn.*

### 3.7 Association ranking and correlations

![Feature associations and numeric correlations](figures/07_associations_and_correlations.png)

*Left: univariate effect sizes with churn (Cramér's V for categorical features; |rank-biserial r| for numeric features — both 0–1 scales, each from a different test). Right: Pearson correlations among numeric features and churn. `tenure` and `TotalCharges` are strongly correlated (0.83).*

---

## 4. Data leakage and modeling notes

- **Drop `customerID`:** 7,043 unique identifiers with no predictive meaning; keeping it would add noise and risk leakage.
- **Never use `Churn` as a feature:** only as the target. All EDA segment definitions that use `Churn` are descriptive and must not become model inputs.
- **Sentinel categories are real levels:** keep `No phone service` and `No internet service` as explicit categories (or map them consistently), not as missing values. They distinguish service non-subscribers from add-on non-subscribers.
- **Encode types deliberately:** `SeniorCitizen` is integer-coded but binary categorical; `Contract` has a natural order (`Month-to-month < One year < Two year`) but is stored as text; all other categoricals are nominal.
- **Handle the `TotalCharges` relationship:** the feature is nearly `tenure × MonthlyCharges` (r = 0.9996). Linear models may suffer from multicollinearity; tree models can still use it, but test whether a derived average-monthly-charge feature or dropping one of the three improves generalization.
- **Zero-tenure rule:** 11 customers have `tenure == 0` and cleaned `TotalCharges == 0.0`. Any ratio such as `TotalCharges / tenure` needs explicit handling (for example, set to `MonthlyCharges` or use a missing flag) to avoid division by zero.
- **Do not drop groupwise tail points:** the 23 long-tenure churners and 109 high-`TotalCharges` churners are valid customers and may carry useful signal. Transform rather than delete if needed.
- **Correlation is not causation:** plan retention experiments or causal analysis before acting on segment differences. The add-on associations in particular may reflect contract/tenure confounding.

---

## 5. Recommendations for Phase 4 (feature pipeline)

1. **Split first, then preprocess:** stratified train/test split (for example 80/20 with `RANDOM_STATE = 42`), fit all encoders/scalers on the training fold only.
2. **Drop identifiers and target leakage:** remove `customerID` and keep `Churn` only as the label.
3. **Preprocess numeric features:** standardize or robust-scale `tenure`, `MonthlyCharges`, and `TotalCharges` for linear/distance models; consider `log1p(TotalCharges)` to reduce right skew. Tree models are less sensitive but benefit from a consistent pipeline.
4. **Encode categorical features:** one-hot encode nominal features with `handle_unknown="ignore"`; treat `SeniorCitizen` as binary categorical; for `Contract`, test ordinal encoding against one-hot encoding.
5. **Engineer candidate features and validate their value:** tenure buckets (0–6, 7–12, 13–24, 25–48, 49–72), add-on count (security, backup, device protection, tech support), automatic-payment flag, and average monthly charges from `TotalCharges / tenure` with a zero-tenure rule. Test whether they add signal beyond the raw features and whether `TotalCharges` remains redundant.
6. **Handle imbalance thoughtfully:** use `class_weight="balanced"` (or model-specific equivalents) and tune the probability threshold against retention costs; do not rely on accuracy. Evaluate ROC-AUC, PR-AUC, recall, precision, F1, and confusion-matrix counts for the churn class.
7. **Validate the pipeline with tests:** check schema, missing/sentinel categories, unseen category handling, transformed shapes, and deterministic splits.

---

## 6. Reproducibility

From the project root, with dependencies installed:

```bash
# Run the interactive notebook
jupyter lab notebooks/01_exploratory_analysis.ipynb
```

Regenerate all figures from the raw dataset:

```powershell
# Windows (PowerShell)
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m churn_prediction.eda
```

```bash
# macOS / Linux
PYTHONPATH=src .venv/bin/python -m churn_prediction.eda
```

Run the test suite:

```bash
pytest
# or, using only the standard library runner:
python -m unittest discover -s tests -v
```
