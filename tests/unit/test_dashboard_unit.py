"""Fast unit tests for dashboard export and history-filter helpers."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from churn_prediction.dashboard import (
    _escape_csv_formula,
    _filter_history_by_customer,
    _frame_to_csv_bytes,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "value",
    ["=1+1", "+cmd|' /C calc'!A0", "-2+3", "-5", "@SUM(A1:A2)", "\t=1", "\r=1"],
)
def test_escape_csv_formula_prefixes_spreadsheet_formulas(value: str) -> None:
    assert _escape_csv_formula(value) == "'" + value


@pytest.mark.parametrize("value", ["A-001", "hello", 42, None, -5.5])
def test_escape_csv_formula_leaves_regular_values_unchanged(value: object) -> None:
    assert _escape_csv_formula(value) == value


def test_frame_to_csv_bytes_neutralizes_formula_strings_without_touching_numbers() -> None:
    frame = pd.DataFrame(
        {
            "customerID": ['=HYPERLINK("http://evil")', "A-001"],
            "tenure": [-5, 12],
            "note": ["@SUM(1,2)", "plain"],
        }
    )

    exported = pd.read_csv(io.BytesIO(_frame_to_csv_bytes(frame)), dtype=str)

    assert exported["customerID"].tolist() == ['\'=HYPERLINK("http://evil")', "A-001"]
    assert exported["note"].tolist() == ["'@SUM(1,2)", "plain"]
    assert exported["tenure"].tolist() == ["-5", "12"]


def test_filter_history_by_customer_treats_search_as_literal_text() -> None:
    history = pd.DataFrame(
        {
            "customerID": ["A-001", "A+001", "A.001", "B-002"],
            "churn_probability": [0.1, 0.2, 0.3, 0.4],
        }
    )

    assert _filter_history_by_customer(history, "a+001")["customerID"].tolist() == ["A+001"]
    assert _filter_history_by_customer(history, "A.001")["customerID"].tolist() == ["A.001"]
    assert _filter_history_by_customer(history, "[invalid").empty
    assert _filter_history_by_customer(history, "   ")["customerID"].tolist() == [
        "A-001",
        "A+001",
        "A.001",
        "B-002",
    ]
