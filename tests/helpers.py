"""Shared synthetic fixtures for prediction and API tests."""

from copy import deepcopy
from typing import Any

import pandas as pd

BASE_CUSTOMER: dict[str, Any] = {
    "customerID": "0001-TEST",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "No",
    "DeviceProtection": "Yes",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "One year",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Mailed check",
    "MonthlyCharges": 70.5,
    "TotalCharges": 845.0,
}


def make_customer_payload(**overrides: Any) -> dict[str, Any]:
    """Return a valid single-customer payload with optional overrides."""
    payload = deepcopy(BASE_CUSTOMER)
    payload.update(overrides)
    return payload


def make_customer_frame(
    n_rows: int = 60,
    *,
    include_id: bool = True,
    include_target: bool = False,
) -> pd.DataFrame:
    """Build a synthetic Telco-like frame with alternating churn labels."""
    rows: list[dict[str, Any]] = []
    for index in range(n_rows):
        row = make_customer_payload(
            customerID=f"{index:04d}-TEST",
            tenure=6 + index,
            MonthlyCharges=45.0 + index * 1.5,
            TotalCharges=300.0 + index * 25.0,
            Contract=("Month-to-month", "One year", "Two year")[index % 3],
            InternetService=("DSL", "Fiber optic", "No")[index % 3],
            PaymentMethod=(
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            )[index % 4],
            SeniorCitizen=index % 2,
            Partner=("Yes", "No")[index % 2],
            Dependents=("No", "Yes")[index % 2],
        )
        if include_target:
            row["Churn"] = "Yes" if index % 2 else "No"
        rows.append(row)
    frame = pd.DataFrame(rows)
    if not include_id:
        frame = frame.drop(columns=["customerID"])
    return frame
