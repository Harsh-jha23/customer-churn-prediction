# SHAP Explainability — IBM Telco Customer Churn

This report explains the cross-validation-selected **XGBoost** churn model with SHAP (SHapley Additive exPlanations). It shows which features drive churn risk across the held-out test set and how individual customer predictions are built from feature contributions.

The executable entry point is:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m churn_prediction.explain
```

Run `python -m churn_prediction.train` first if `models/churn_model.joblib` does not exist.

## Setup

- **Explained model:** the tuned XGBoost pipeline saved by `churn_prediction.train` (`learning_rate=0.05`, `max_depth=3`, `min_child_weight=5`, `n_estimators=150`, `subsample=0.8`), fitted on the training split only.
- **Explanation data:** the **1,409 held-out test customers** (374 churners) from the same stratified split (`random_state=42`). The test set is used only after model selection and was not used to tune or choose the model.
- **Explainer:** `shap.TreeExplainer` on the fitted XGBoost estimator. The preprocessing pipeline transforms raw customer features into 46 model-ready columns (3 scaled numeric features and 43 one-hot categorical indicators) before SHAP is computed.
- **Grouping back to business features:** SHAP values for one-hot indicators belonging to the same original feature are summed, producing contributions for the original **19 customer features**. Summing preserves exact additivity in log-odds space:
  `base_log_odds + sum(grouped SHAP values) = predicted log-odds`, and `sigmoid(predicted log-odds) = predicted churn probability`.
- **Units:** SHAP values are in **log-odds** (the XGBoost raw margin), not probabilities. A positive value pushes the prediction toward churn; a negative value pushes it toward retention.
- **Reference level:** the model's base log-odds is **0.0133** (`sigmoid(0.0133) ≈ 0.5033`). XGBoost's `scale_pos_weight = 2.7686` was used to handle class imbalance, so predicted probabilities are ranking-oriented and are **not calibrated** to true churn rates yet.

## Global feature importance

Global importance is the mean absolute grouped SHAP value across the 1,409 test customers, sorted from most to least influential:

| Rank | Feature | Mean &#124;SHAP&#124; (log-odds) | Mean signed SHAP |
| ---: | --- | ---: | ---: |
| 1 | `Contract` | 0.7526 | -0.1727 |
| 2 | `tenure` | 0.4382 | -0.1333 |
| 3 | `InternetService` | 0.2630 | -0.0592 |
| 4 | `OnlineSecurity` | 0.2525 | -0.0505 |
| 5 | `MonthlyCharges` | 0.2090 | -0.0670 |
| 6 | `TechSupport` | 0.1891 | -0.0448 |
| 7 | `PaymentMethod` | 0.1826 | -0.0383 |
| 8 | `PaperlessBilling` | 0.1265 | -0.0246 |
| 9 | `TotalCharges` | 0.1221 | -0.0445 |
| 10 | `MultipleLines` | 0.1056 | -0.0101 |
| 11 | `StreamingMovies` | 0.0841 | -0.0147 |
| 12 | `StreamingTV` | 0.0703 | -0.0066 |
| 13 | `OnlineBackup` | 0.0663 | -0.0054 |
| 14 | `Dependents` | 0.0501 | -0.0094 |
| 15 | `SeniorCitizen` | 0.0391 | -0.0047 |
| 16 | `gender` | 0.0141 | -0.0004 |
| 17 | `PhoneService` | 0.0117 | -0.0039 |
| 18 | `DeviceProtection` | 0.0046 | +0.0003 |
| 19 | `Partner` | 0.0023 | -0.0001 |

![Global SHAP feature importance](figures/09_shap_global_importance.png)

![SHAP beeswarm summary](figures/10_shap_beeswarm.png)

**What the global view shows**

- **Contract structure is the dominant driver.** `Contract` has the largest mean absolute impact (**0.7526**), roughly 1.7× the next feature. The beeswarm shows month-to-month contracts on the high-risk (positive SHAP) side and two-year contracts on the protective (negative SHAP) side.
- **Tenure is the second major driver.** Short-tenure customers receive positive contributions while long-tenure customers receive strongly negative ones. Together, `Contract` and `tenure` account for a large share of the model's ranking signal.
- **Service and support features follow.** `InternetService`, `OnlineSecurity`, `MonthlyCharges`, `TechSupport`, and `PaymentMethod` form the next tier (mean |SHAP| 0.18–0.26). Fiber-optic service, no online security or tech support, electronic-check payment, and higher monthly charges push risk up.
- **Several features add little signal.** `gender`, `PhoneService`, `DeviceProtection`, and `Partner` each have mean |SHAP| below 0.015, consistent with the EDA's association findings.
- **Direction needs the beeswarm.** Mean signed SHAP is a single net average across a mixed cohort, so it can be small or negative even when a feature strongly raises risk for specific values. The beeswarm and individual waterfall plots show the value-specific direction. Grey dots in the beeswarm are categorical feature values; numeric features are colored by value.

## Individual customer prediction explanations

Two deterministic examples are selected from the held-out test set: the customer with the highest predicted churn probability and the customer with the lowest. Their waterfall plots start from the **base log-odds 0.0133** and add feature contributions one at a time to reach the final prediction.

### High-risk customer `5178-LMXOP`

**Predicted churn: 95.8%** (`predicted label = churn`, actual outcome: **churn**); final log-odds **3.1279**.

Profile: month-to-month contract, tenure 1 month, fiber-optic internet, electronic-check payment, monthly charges 95.1, total charges 95.1, no online security or tech support, no online backup, paperless billing, and streaming TV/movies.

| Feature | Customer value | SHAP (log-odds) | Effect |
| --- | --- | ---: | --- |
| `tenure` | 1 | +0.7975 | increases churn |
| `Contract` | Month-to-month | +0.5413 | increases churn |
| `TotalCharges` | 95.1 | +0.2718 | increases churn |
| `InternetService` | Fiber optic | +0.2309 | increases churn |
| `TechSupport` | No | +0.1922 | increases churn |
| `OnlineSecurity` | No | +0.1915 | increases churn |
| `PaymentMethod` | Electronic check | +0.1728 | increases churn |
| `MultipleLines` | Yes | +0.1578 | increases churn |
| `MonthlyCharges` | 95.1 | +0.1499 | increases churn |
| `PaperlessBilling` | Yes | +0.1090 | increases churn |

Nearly every major risk factor points in the same direction for this new, month-to-month fiber customer. The remaining features contribute smaller positive terms, with only `PhoneService` (-0.0053) and `gender` (-0.0044) slightly protective.

![High-risk customer waterfall](figures/11_shap_waterfall_high_risk.png)

### Low-risk customer `1927-QEWMY`

**Predicted churn: 1.0%** (`predicted label = retained`, actual outcome: **retained**); final log-odds **-4.6308**.

Profile: two-year contract, tenure 72 months, no internet service, monthly charges 20.5, total charges 1502.25, credit-card automatic payment, no paperless billing, no multiple lines, and not a senior citizen.

| Feature | Customer value | SHAP (log-odds) | Effect |
| --- | --- | ---: | --- |
| `Contract` | Two year | -1.4274 | decreases churn |
| `tenure` | 72 | -1.1940 | decreases churn |
| `OnlineSecurity` | No internet service | -0.3650 | decreases churn |
| `MonthlyCharges` | 20.5 | -0.3556 | decreases churn |
| `InternetService` | No | -0.2540 | decreases churn |
| `TotalCharges` | 1502.25 | -0.2386 | decreases churn |
| `PaymentMethod` | Credit card (automatic) | -0.2089 | decreases churn |
| `TechSupport` | No internet service | -0.2057 | decreases churn |
| `PaperlessBilling` | No | -0.1383 | decreases churn |
| `MultipleLines` | No | -0.1051 | decreases churn |

The long two-year contract and 72-month tenure dominate the explanation, with smaller protective contributions from low monthly charges and the absence of internet service. Only `Dependents=No` (+0.0433) and `DeviceProtection=No internet service` (+0.0132) nudge risk upward.

![Low-risk customer waterfall](figures/12_shap_waterfall_low_risk.png)

## Python API

The reusable helpers live in [`src/churn_prediction/explain.py`](../src/churn_prediction/explain.py):

```python
import joblib

from churn_prediction.config import MODELS_DIR
from churn_prediction.data import clean_telco_churn, load_raw_data
from churn_prediction.explain import (
    compute_shap_explanation,
    explain_customer,
    global_feature_importance,
)
from churn_prediction.features import FEATURE_COLUMNS
from churn_prediction.train import MODEL_ARTIFACT_NAME

df = clean_telco_churn(load_raw_data())
model = joblib.load(MODELS_DIR / MODEL_ARTIFACT_NAME)

# Global feature importance over any batch of customers
customers = df.loc[:, list(FEATURE_COLUMNS)].head(100)
explanation = compute_shap_explanation(model, customers)
importance = global_feature_importance(explanation)
print(importance.head(10))

# Explain one customer's prediction
customer = df.loc[:, list(FEATURE_COLUMNS)].iloc[[0]]
result = explain_customer(model, customer)
print(result["predicted_probability"])
print(result["contributions"].head(8))
```

`compute_shap_explanation()` validates raw feature columns, transforms them through the fitted pipeline, computes Tree SHAP values, and groups one-hot columns back to the 19 source features. `explain_customer()` returns the predicted label, churn probability, base and predicted log-odds, and a sorted contribution table for one row. `generate_explainability_artifacts()` builds all four PNG figures and the summary tables used in this report.

## Reproduction

```powershell
# 1. Install dependencies (includes shap>=0.46)
pip install -r requirements.txt

# 2. Tune and save the selected XGBoost pipeline (about 5 minutes)
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m churn_prediction.train

# 3. Generate SHAP figures and console summaries
.\.venv\Scripts\python.exe -m churn_prediction.explain
```

Generated artifacts:

- `docs/figures/09_shap_global_importance.png` — global mean absolute SHAP importance bar chart
- `docs/figures/10_shap_beeswarm.png` — global SHAP beeswarm showing direction and magnitude
- `docs/figures/11_shap_waterfall_high_risk.png` — individual explanation for the highest-risk test customer
- `docs/figures/12_shap_waterfall_low_risk.png` — individual explanation for the lowest-risk test customer

## Interpretation limits

- **SHAP explains the model, not causality.** A high SHAP value means the feature moved this model's prediction for this customer; it does not prove that changing the feature would cause churn to change.
- **Contributions are additive in log-odds, not probability.** The waterfall reaches `f(x)` in log-odds; apply the sigmoid to get the churn probability. Base and final log-odds can be negative.
- **Probabilities are not calibrated.** XGBoost was weighted with `scale_pos_weight`, so use the ranking for outreach prioritization and calibrate or choose an operating threshold before making probability-based cost decisions.
- **Grouped one-hot contributions** sum the encoded indicators for each original categorical feature. Category reference levels and correlated features affect how SHAP splits credit between features; read related features such as `Contract`, `tenure`, and `TotalCharges` together.
- **Current scope:** `TreeExplainer` is implemented for the selected XGBoost pipeline. If a linear or forest model is selected later, the explainability helpers should be extended with the appropriate explainer and tests.
