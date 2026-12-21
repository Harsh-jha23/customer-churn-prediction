# Data

Datasets are stored here during the project but are **not committed to Git**.

## Current dataset: IBM Telco Customer Churn

| Property | Value |
| --- | --- |
| Raw file | `data/raw/Telco-Customer-Churn.csv` (git-ignored) |
| Source | [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) — `data/Telco-Customer-Churn.csv` |
| Shape | 7,043 rows × 21 columns (20 features + target `Churn`) |
| Raw file size | 970,457 bytes |
| SHA-256 | `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91` |
| Target | `Churn`: `Yes` (1,869; 26.54%) / `No` (5,174; 73.46%) |

See [`docs/data_dictionary.md`](../docs/data_dictionary.md) for the full feature dictionary, data types, target explanation, and data quality notes. Download commands and the checksum verification are in the root [`README.md`](../README.md).

## Folder layout

| Folder | Contents |
| --- | --- |
| `raw/` | Original, immutable data exactly as received. Never edit files in place. |
| `interim/` | Intermediate data after cleaning, type fixes, or merges. |
| `processed/` | Final model-ready features, labels, and train/validation/test splits. |

## Conventions

- Keep files in `raw/` immutable; create new dated or versioned files for new extracts.
- Rebuild `interim/` and `processed/` from code in `src/churn_prediction/` rather than editing by hand.
- Never stage raw or processed data files for Git. The `.gitignore` excludes everything under `raw/`, `interim/`, and `processed/` except `.gitkeep` placeholders; this README at `data/README.md` remains tracked.
