# Tuned Model Comparison — IBM Telco Customer Churn

This report compares four churn classifiers — Logistic Regression, Decision Tree, Random Forest, and XGBoost — trained with the leakage-safe preprocessing pipeline in [`src/churn_prediction/features.py`](../src/churn_prediction/features.py), tuned with stratified cross-validation, and evaluated by [`src/churn_prediction/evaluate.py`](../src/churn_prediction/evaluate.py). Runs, metrics, pipeline artifacts, and the registered best model version are tracked in MLflow via [`src/churn_prediction/tracking.py`](../src/churn_prediction/tracking.py); see [`mlflow_tracking.md`](mlflow_tracking.md). The executable entry point is:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m churn_prediction.train
```

## Experiment setup

- **Dataset:** cleaned IBM Telco Customer Churn data, 7,043 customers, 19 input features.
- **Split:** one stratified 80/20 train/test split (`random_state=42`), giving **5,634 training rows** and **1,409 test rows**. The test set contains 374 churners (26.54%); no customer appears in both partitions.
- **Preprocessing:** fitted inside each model `Pipeline` on the training fold only: median imputation and standard scaling for the 3 numeric features; most-frequent imputation and one-hot encoding (`handle_unknown="ignore"`) for the 16 categorical features; `customerID` dropped and target encoded `No=0`, `Yes=1`. Because preprocessing is part of the pipeline, it is refit inside every cross-validation fold and never learns from validation rows.
- **Class imbalance:** Logistic Regression, Decision Tree, and Random Forest use `class_weight="balanced"`. XGBoost uses `scale_pos_weight = 2.7686`, the negative-to-positive ratio computed from the **training split only** (`random_state=42`), to give churners more weight.
- **Tuning:** each candidate is tuned with 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on the training split only. Preprocessing and estimator are tuned together as one pipeline.
- **Metric selection:** `PRIMARY_METRIC = "roc_auc"` drives `GridSearchCV` refit and model selection because ROC-AUC measures ranking quality across all thresholds. Precision, recall, F1-score, and PR-AUC (average precision) are also recorded during cross-validation because churners are a 26.54% minority and business decisions depend on the precision/recall trade-off.
- **No test leakage:** hyperparameters and the winning model are selected from cross-validation scores on the training split. The held-out test set is evaluated once for each tuned pipeline for reporting only; it is not used to choose features, hyperparameters, or the winner.
- **Threshold:** precision, recall, and F1-score use the default classifier decision threshold (`0.5`). ROC-AUC and PR-AUC use predicted churn probabilities/scores.

### Search spaces

| Model | Tuned hyperparameters | Candidates |
| --- | --- | ---: |
| Logistic Regression | `alpha` (L2 regularization, `alpha = 1/C`): `[0.01, 0.1, 1.0, 10.0]` | 4 |
| Decision Tree | `criterion`: `[gini, entropy]`; `max_depth`: `[4, 6, 8, None]`; `min_samples_leaf`: `[10, 20, 40]` | 24 |
| Random Forest | `max_depth`: `[None, 8, 14]`; `min_samples_leaf`: `[1, 2, 4]`; `max_features`: `[sqrt, log2]` with `n_estimators=300` fixed | 18 |
| XGBoost | `max_depth`: `[3, 4, 6]`; `learning_rate`: `[0.05, 0.1]`; `n_estimators`: `[150, 300]`; `subsample`: `[0.8, 1.0]`; `min_child_weight`: `[1, 5]` | 48 |

All candidates use fixed `random_state=42`. XGBoost uses `tree_method="hist"`, `eval_metric="logloss"`, `colsample_bytree=0.8`, and `scale_pos_weight` matching the training class ratio.

## Cross-validation results

Scores are fold means on the training split from the best hyperparameter setting for each model; `ROC-AUC` includes one standard deviation across the 5 folds.

| Model | Precision | Recall | F1-score | PR-AUC | ROC-AUC | Selected hyperparameters |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Logistic Regression | 0.5162 | 0.8000 | 0.6274 | 0.6590 | 0.8462 ± 0.0127 | `alpha=0.1` |
| Decision Tree | 0.5043 | 0.7953 | 0.6170 | 0.6167 | 0.8285 ± 0.0119 | `criterion='gini'`, `max_depth=6`, `min_samples_leaf=40` |
| Random Forest | 0.5279 | 0.7967 | **0.6348** | 0.6605 | 0.8472 ± 0.0095 | `max_depth=8`, `max_features='sqrt'`, `min_samples_leaf=4` |
| **XGBoost** | 0.5227 | **0.8067** | 0.6343 | **0.6706** | **0.8495 ± 0.0111** | `learning_rate=0.05`, `max_depth=3`, `min_child_weight=5`, `n_estimators=150`, `subsample=0.8` |

**XGBoost is selected** because it has the highest cross-validated ROC-AUC (**0.8495**), the configured primary metric, and also the highest cross-validated PR-AUC (**0.6706**) and recall (**0.8067**). Random Forest is a close second on CV ROC-AUC (**0.8472**) and has the highest CV F1-score (**0.6348**), a difference of only about 0.0005 over XGBoost.

## Held-out test results

The tuned pipelines were refit on all 5,634 training rows and evaluated once on the 1,409 held-out rows.

| Model | Precision | Recall | F1-score | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.5034 | 0.7834 | 0.6130 | 0.6271 | 0.8408 |
| Decision Tree | **0.5305** | 0.7674 | 0.6273 | 0.6237 | 0.8325 |
| Random Forest | 0.5184 | 0.7914 | 0.6265 | 0.6502 | 0.8425 |
| **XGBoost** | 0.5164 | **0.8021** | **0.6283** | **0.6607** | **0.8465** |

### XGBoost test confusion counts

Positive class = churn (`Yes`); the test set has 374 churners and 1,035 retained customers.

| Model | True positives | False positives | False negatives | True negatives |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 300 | 281 | 74 | 754 |

XGBoost catches **300 of 374** test churners (**80.2%** recall) and misses **74**. Its **0.5164** precision means that 281 of the 581 customers flagged for retention outreach would not have churned.

### XGBoost training vs. test scores

| Metric | Training | Held-out test | Gap |
| --- | ---: | ---: | ---: |
| ROC-AUC | 0.8704 | 0.8465 | 0.0239 |
| PR-AUC | 0.7052 | 0.6607 | 0.0444 |

![Tuned model comparison on the held-out test set](figures/08_model_comparison.png)

*Grouped bars show held-out test precision, recall, F1-score, PR-AUC, and ROC-AUC for each tuned model. The figure is generated by `plot_model_comparison()` from the evaluation metrics.*

## Interpretation

- **XGBoost is the best overall choice on the suitable metrics.** It leads the cross-validation table on ROC-AUC (**0.8495**) and PR-AUC (**0.6706**) and repeats the lead on the held-out test set with **0.8465** ROC-AUC, **0.6607** PR-AUC, and the highest test recall (**0.8021**). Its test F1 (**0.6283**) is also the highest, but by a very narrow margin over Decision Tree (**0.6273**) and Random Forest (**0.6265**).
- **The AUC differences are real but modest.** XGBoost's test ROC-AUC is only **0.0040** above Random Forest (**0.8425**) and **0.0057** above Logistic Regression (**0.8408**); the CV standard deviations are roughly **0.010–0.013**. XGBoost is the best validated option, but the simpler Logistic Regression remains competitive if simplicity, calibration, or explainability matter more than the small AUC and PR-AUC gain.
- **PR-AUC confirms XGBoost's advantage on the minority class.** Because churners are 26.54% of the data, PR-AUC is more sensitive to false positives than ROC-AUC. XGBoost reaches **0.6607** test PR-AUC versus **0.6502** for Random Forest and **0.6271** for Logistic Regression, while Decision Tree trails at **0.6237**. All four are well above the **0.2654** no-skill PR-AUC baseline.
- **Hyperparameter tuning substantially improved Random Forest.** Compared with the Phase 5 baseline, tuned Random Forest test recall rose from **0.7059** to **0.7914**, F1 from **0.6111** to **0.6265**, and ROC-AUC from **0.8349** to **0.8425**. Limiting `max_depth=8`, using `min_samples_leaf=4`, and `max_features='sqrt'` reduced the severe overfitting seen in the unconstrained baseline.
- **Decision Tree gave up recall for precision under its tuned settings.** Its test precision improved from **0.5060** to **0.5305** and F1 from **0.6173** to **0.6273**, while recall fell from **0.7914** to **0.7674**. Decision Tree misses more churners than XGBoost, so its higher precision is not enough to outweigh XGBoost's better ranking and recall.
- **The operating threshold still matters more than small ranking differences.** At the default 0.5 threshold with class-balanced weighting, all models produce roughly 0.50–0.53 precision and 281 false positives for XGBoost. That is a deliberate trade-off to catch more churners, but the retained-customer/cost assumptions should set the actual outreach threshold in Phase 6. XGBoost's `scale_pos_weight` improves ranking and recall but makes its predicted probabilities uncalibrated for direct retention-probability estimates.
- **XGBoost generalizes reasonably well.** Its training ROC-AUC is **0.8704** versus **0.8465** on test, a **0.0239** gap, and its PR-AUC gap is **0.0444**. This is a healthier fit than the heavily overfit untuned Random Forest baseline from Phase 5, though the single test split still limits precision of the estimate.

## Limitations and next steps

- These results use one stratified train/test split and 5-fold CV; repeated cross-validation or nested CV would quantify fold and split variance more thoroughly.
- Precision, recall, and F1 use the default 0.5 threshold, and class weighting makes probabilities uncalibrated. Threshold selection, probability calibration, and retention-cost analysis belong to Phase 6.
- The EDA found that `TotalCharges` is nearly `tenure × MonthlyCharges` (r = 0.9996). Feature engineering decisions such as keeping it, dropping it, or deriving average monthly charges remain worth testing in a validation-safe experiment.
- Error analysis by tenure, contract, internet service, and payment method should guide how the selected XGBoost model is used in retention outreach. SHAP explainability is already implemented in [`explainability.md`](explainability.md).
- The grid spaces are deliberately compact for reproducible local tuning. Any expansion should continue to happen inside cross-validation, never on the held-out test set.

## Reproduce checks

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m churn_prediction.train
.\.venv\Scripts\python.exe -m pytest tests\test_train.py tests\test_evaluate.py tests\test_tracking.py
```

The training command tunes all four candidates with 5-fold cross-validation, prints the CV and held-out test tables plus selected hyperparameters, selects the best model by CV ROC-AUC, saves that fitted pipeline to `models/churn_model.joblib` (git-ignored), regenerates [`docs/figures/08_model_comparison.png`](figures/08_model_comparison.png), logs a run per candidate to the local MLflow experiment, and registers the selected pipeline as a version of `telco-churn-classifier` with the `champion` alias. Model artifacts, `mlflow.db`, and `mlartifacts/` are intentionally ignored by Git.
