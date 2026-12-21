"""Evaluation metrics and reporting helpers."""


def evaluate_model(model: object, x_test: object, y_test: object) -> dict[str, float]:
    """Compute and return evaluation metrics for the fitted churn model.

    TODO: Choose metrics that reflect the business goal, such as ROC-AUC,
    precision/recall for the churn class, and estimated retention savings.
    """
    raise NotImplementedError("Model evaluation has not been implemented yet.")
