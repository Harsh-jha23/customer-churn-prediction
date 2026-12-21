# Data

Datasets are stored here during the project but are **not committed to Git**.

| Folder | Contents |
| --- | --- |
| `raw/` | Original, immutable data exactly as received. Never edit files in place. |
| `interim/` | Intermediate data after cleaning, type fixes, or merges. |
| `processed/` | Final model-ready features, labels, and train/validation/test splits. |

Conventions:

- Record the dataset source, collection date, license, and column definitions before modeling.
- Keep files in `raw/` immutable; create new dated or versioned files for new extracts.
- Rebuild `interim/` and `processed/` from code in `src/churn_prediction/` rather than editing by hand.
