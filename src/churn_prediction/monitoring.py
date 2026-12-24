"""Production monitoring for latency, errors, data drift, and model performance.

The module provides three building blocks:

* :class:`MetricsRegistry` — a small, dependency-free Prometheus-compatible
  registry for counters and latency histograms exposed by ``GET /metrics``.
* Drift profiling — ``build_reference_profile`` captures baseline feature
  distributions and ``compute_data_drift`` compares a recent window with
  Population Stability Index (PSI) per feature.
* :class:`MonitoringService` — the stateful service wired into FastAPI. It
  records prediction latency/errors, keeps a bounded recent-feature window for
  drift checks, and computes model performance from persisted outcome labels.

Metrics are process-local and reset on restart; outcomes, drift feature windows,
and prediction history are persisted in PostgreSQL. See ``docs/monitoring.md``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import (
    DEFAULT_MONITORING_WINDOW_SIZE,
    DEFAULT_REFERENCE_PROFILE_PATH,
    DRIFT_CRITICAL_THRESHOLD,
    DRIFT_WARNING_THRESHOLD,
    MONITORING_WINDOW_SIZE_ENV_VAR,
    PROJECT_ROOT,
    REFERENCE_PROFILE_PATH_ENV_VAR,
)
from .features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES
from .logging_config import log_event
from .storage import PredictionStore, PredictionStoreError

logger = logging.getLogger(__name__)

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
MISSING_CATEGORY = "<missing>"
PSI_EPSILON = 1e-6

METRIC_DEFINITIONS: dict[str, tuple[str, str]] = {
    "churn_prediction_requests_total": (
        "counter",
        "Total successful prediction requests by endpoint and mode.",
    ),
    "churn_prediction_rows_total": (
        "counter",
        "Total customer rows scored by endpoint and mode.",
    ),
    "churn_prediction_latency_seconds": (
        "histogram",
        "Model inference latency in seconds by endpoint and mode.",
    ),
    "churn_prediction_errors_total": (
        "counter",
        "Total prediction errors by endpoint and error type.",
    ),
    "churn_prediction_outcomes_total": (
        "counter",
        "Total observed churn outcome labels recorded for model performance.",
    ),
    "churn_http_requests_total": (
        "counter",
        "Total HTTP requests by method, normalized route, and status.",
    ),
    "churn_http_request_duration_seconds": (
        "histogram",
        "HTTP request duration in seconds by method, normalized route, and status.",
    ),
}

Labels = Mapping[str, str]


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _format_number(value: float) -> str:
    if not math.isfinite(value):
        return "0"
    return repr(float(value))


def _format_labels(labels: Labels | Sequence[tuple[str, str]] | None) -> str:
    if not labels:
        return ""
    items = labels.items() if isinstance(labels, Mapping) else labels
    rendered = []
    for key, value in sorted((str(key), str(value)) for key, value in items):
        escaped = value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
        rendered.append(f'{key}="{escaped}"')
    return "{" + ",".join(rendered) + "}"


def _labels_key(labels: Labels | None) -> tuple[tuple[str, str], ...]:
    if not labels:
        return ()
    return tuple(sorted((str(key), str(value)) for key, value in labels.items()))


@dataclass
class _HistogramState:
    boundaries: tuple[float, ...]
    bucket_counts: list[int] = field(default_factory=list)
    count: int = 0
    total: float = 0.0
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if not self.bucket_counts:
            self.bucket_counts = [0] * len(self.boundaries)


class MetricsRegistry:
    """Thread-safe in-process Prometheus counter and histogram registry."""

    def __init__(self, latency_buckets: Sequence[float] = LATENCY_BUCKETS) -> None:
        boundaries = tuple(sorted({float(bound) for bound in latency_buckets}))
        if not boundaries or any(bound <= 0 or not math.isfinite(bound) for bound in boundaries):
            raise ValueError("latency_buckets must contain positive finite numbers.")
        self._boundaries = (*boundaries, math.inf)
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._histograms: dict[tuple[str, tuple[tuple[str, str], ...]], _HistogramState] = {}
        self._lock = threading.Lock()

    def increment(
        self,
        name: str,
        labels: Labels | None = None,
        amount: float = 1.0,
    ) -> None:
        numeric = float(amount)
        if not math.isfinite(numeric) or numeric < 0:
            raise ValueError("Counter increment must be finite and non-negative.")
        key = (name, _labels_key(labels))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + numeric

    def observe(
        self,
        name: str,
        value: float,
        labels: Labels | None = None,
    ) -> None:
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0:
            raise ValueError("Histogram observations must be finite and non-negative.")
        key = (name, _labels_key(labels))
        with self._lock:
            state = self._histograms.get(key)
            if state is None:
                state = _HistogramState(boundaries=self._boundaries)
                self._histograms[key] = state
            state.count += 1
            state.total += numeric
            state.minimum = numeric if state.minimum is None else min(state.minimum, numeric)
            state.maximum = numeric if state.maximum is None else max(state.maximum, numeric)
            for index, boundary in enumerate(state.boundaries):
                if numeric <= boundary:
                    state.bucket_counts[index] += 1

    def counter_value(self, name: str, labels: Labels | None = None) -> float:
        key = (name, _labels_key(labels))
        with self._lock:
            return self._counters.get(key, 0.0)

    def counter_series(self, name: str) -> list[tuple[dict[str, str], float]]:
        with self._lock:
            entries = [
                (dict(label_items), value)
                for (metric_name, label_items), value in self._counters.items()
                if metric_name == name
            ]
        return sorted(entries, key=lambda item: sorted(item[0].items()))

    @staticmethod
    def _summarize_histogram(state: _HistogramState) -> dict[str, Any]:
        buckets = [
            {
                "le": "+Inf" if math.isinf(boundary) else boundary,
                "count": count,
            }
            for boundary, count in zip(state.boundaries, state.bucket_counts, strict=True)
        ]
        quantiles: dict[str, float | None] = {}
        for percentile in (0.5, 0.95, 0.99):
            if state.count == 0:
                quantiles[f"p{int(percentile * 100)}"] = None
                continue
            rank = percentile * state.count
            estimate: float | None = None
            for boundary, count in zip(state.boundaries, state.bucket_counts, strict=True):
                if count >= rank:
                    estimate = (
                        float(boundary)
                        if math.isfinite(boundary)
                        else float(state.maximum if state.maximum is not None else 0.0)
                    )
                    break
            quantiles[f"p{int(percentile * 100)}"] = estimate
        return {
            "count": state.count,
            "sum": state.total,
            "average": state.total / state.count if state.count else None,
            "minimum": state.minimum,
            "maximum": state.maximum,
            **quantiles,
            "buckets": buckets,
        }

    def histogram_summary(self, name: str) -> dict[str, Any]:
        with self._lock:
            states = [
                state for (metric_name, _), state in self._histograms.items() if metric_name == name
            ]
        return self._aggregate_histograms(states)

    def histogram_series(self, name: str) -> list[tuple[dict[str, str], dict[str, Any]]]:
        with self._lock:
            entries = [
                (dict(label_items), state)
                for (metric_name, label_items), state in self._histograms.items()
                if metric_name == name
            ]
        return sorted(
            ((labels, self._summarize_histogram(state)) for labels, state in entries),
            key=lambda item: sorted(item[0].items()),
        )

    def _aggregate_histograms(self, states: Sequence[_HistogramState]) -> dict[str, Any]:
        if not states:
            empty = _HistogramState(boundaries=self._boundaries)
            return self._summarize_histogram(empty)
        combined = _HistogramState(boundaries=self._boundaries)
        for state in states:
            combined.count += state.count
            combined.total += state.total
            if state.minimum is not None:
                combined.minimum = (
                    state.minimum
                    if combined.minimum is None
                    else min(combined.minimum, state.minimum)
                )
            if state.maximum is not None:
                combined.maximum = (
                    state.maximum
                    if combined.maximum is None
                    else max(combined.maximum, state.maximum)
                )
            for index, count in enumerate(state.bucket_counts):
                combined.bucket_counts[index] += count
        return self._summarize_histogram(combined)

    def render_prometheus(self) -> str:
        """Render counters and histograms in Prometheus text exposition format."""
        lines: list[str] = []
        for name, (metric_type, help_text) in METRIC_DEFINITIONS.items():
            if name in {
                "churn_prediction_latency_seconds",
                "churn_http_request_duration_seconds",
            }:
                continue
            lines.extend([f"# HELP {name} {help_text}", f"# TYPE {name} {metric_type}"])
            for labels, value in self.counter_series(name):
                lines.append(f"{name}{_format_labels(labels)} {_format_number(value)}")

        for name in (
            "churn_prediction_latency_seconds",
            "churn_http_request_duration_seconds",
        ):
            _, help_text = METRIC_DEFINITIONS[name]
            lines.extend([f"# HELP {name} {help_text}", f"# TYPE {name} histogram"])
            with self._lock:
                entries = [
                    (dict(label_items), state)
                    for (metric_name, label_items), state in self._histograms.items()
                    if metric_name == name
                ]
            for labels, state in sorted(entries, key=lambda item: sorted(item[0].items())):
                for boundary, count in zip(state.boundaries, state.bucket_counts, strict=True):
                    label_text = _format_labels(
                        [
                            *sorted(labels.items()),
                            ("le", "+Inf" if math.isinf(boundary) else str(boundary)),
                        ]
                    )
                    lines.append(f"{name}_bucket{label_text} {_format_number(float(count))}")
                lines.append(f"{name}_sum{_format_labels(labels)} {_format_number(state.total)}")
                lines.append(
                    f"{name}_count{_format_labels(labels)} {_format_number(float(state.count))}"
                )
        return "\n".join(lines) + "\n"


def _numeric_values(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def _categorical_values(series: pd.Series) -> pd.Series:
    values = series.astype("string").fillna(MISSING_CATEGORY).astype(str)
    values = values.where(values.str.len() > 0, MISSING_CATEGORY)
    return values


def _numeric_bin_proportions(values: np.ndarray, interior_edges: Sequence[float]) -> np.ndarray:
    edges = np.asarray([-math.inf, *interior_edges, math.inf], dtype=float)
    counts, _ = np.histogram(values, bins=edges)
    total = int(counts.sum())
    if total == 0:
        return np.zeros(len(counts), dtype=float)
    return counts.astype(float) / total


def _population_stability_index(
    expected: Sequence[float],
    actual: Sequence[float],
    epsilon: float = PSI_EPSILON,
) -> float:
    expected_array = np.asarray(expected, dtype=float)
    actual_array = np.asarray(actual, dtype=float)
    if expected_array.shape != actual_array.shape or expected_array.size == 0:
        raise ValueError("expected and actual distributions must be aligned and non-empty.")
    expected_safe = np.clip(expected_array, epsilon, None)
    actual_safe = np.clip(actual_array, epsilon, None)
    expected_safe = expected_safe / expected_safe.sum()
    actual_safe = actual_safe / actual_safe.sum()
    return float(np.sum((actual_safe - expected_safe) * np.log(actual_safe / expected_safe)))


def build_reference_profile(
    frame: pd.DataFrame,
    *,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> dict[str, Any]:
    """Build a JSON-serializable baseline profile from a reference dataset."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError("Reference data must contain at least one row.")
    columns = list(feature_columns)
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Reference data is missing feature columns: {missing}")

    feature_set = set(columns)
    numeric_list = [column for column in numeric_features if column in feature_set]
    categorical_list = [column for column in categorical_features if column in feature_set]
    unclassified = [
        column for column in columns if column not in set(numeric_list) | set(categorical_list)
    ]
    if unclassified:
        raise ValueError(f"Features must be declared numeric or categorical: {unclassified}")

    features: dict[str, dict[str, Any]] = {}
    for column in numeric_list:
        values = _numeric_values(frame[column])
        if values.size == 0:
            raise ValueError(f"Numeric feature {column!r} has no finite values in reference data.")
        quantile_edges = np.linspace(0.0, 1.0, 11)[1:-1]
        if float(np.ptp(values)) == 0.0:
            center = float(values[0])
            delta = max(abs(center), 1.0) * 1e-6
            interior_edges = [center - delta, center + delta]
        else:
            interior_edges = np.unique(np.quantile(values, quantile_edges)).astype(float).tolist()
            if not interior_edges:
                interior_edges = [float(values[0])]
        proportions = _numeric_bin_proportions(values, interior_edges)
        features[column] = {
            "type": "numeric",
            "count": int(values.size),
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "interior_edges": interior_edges,
            "expected_proportions": proportions.tolist(),
        }
    for column in categorical_list:
        values = _categorical_values(frame[column])
        counts = values.value_counts().sort_index()
        total = int(counts.sum())
        features[column] = {
            "type": "categorical",
            "count": total,
            "categories": {
                str(category): float(count) / total for category, count in counts.items()
            },
        }

    return {
        "schema_version": 1,
        "created_at": _utc_now_iso(),
        "row_count": len(frame),
        "features": features,
    }


def save_reference_profile(profile: Mapping[str, Any], path: str | Path) -> Path:
    """Persist a drift reference profile as formatted JSON."""
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(profile, indent=2, allow_nan=False), encoding="utf-8")
    return destination


def load_reference_profile(path: str | Path) -> dict[str, Any]:
    """Load and validate a saved drift reference profile."""
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Reference profile not found at {source}.")
    try:
        profile = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not parse reference profile at {source}: {exc}") from exc
    if not isinstance(profile, Mapping):
        raise TypeError("Reference profile must be a JSON object.")
    features = profile.get("features")
    if not isinstance(features, Mapping) or not features:
        raise ValueError("Reference profile must contain a non-empty 'features' object.")
    return dict(profile)


def resolve_reference_profile_path(path: str | Path | None = None) -> Path:
    """Resolve ``CHURN_REFERENCE_PROFILE_PATH`` (relative paths use project root)."""
    raw: str | Path
    if path is not None:
        raw = path
    else:
        raw = os.environ.get(REFERENCE_PROFILE_PATH_ENV_VAR, str(DEFAULT_REFERENCE_PROFILE_PATH))
    if not isinstance(raw, (str, Path)):
        raise TypeError("Reference profile path must be a string or pathlib.Path.")
    if not str(raw).strip():
        raise ValueError("CHURN_REFERENCE_PROFILE_PATH must not be empty.")
    resolved = Path(raw).expanduser()
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    return resolved


def resolve_monitoring_window_size(window_size: int | str | None = None) -> int:
    """Resolve a positive integer feature window size for drift checks."""
    raw: int | str = (
        window_size
        if window_size is not None
        else os.environ.get(MONITORING_WINDOW_SIZE_ENV_VAR, str(DEFAULT_MONITORING_WINDOW_SIZE))
    )
    if isinstance(raw, bool):
        raise TypeError("CHURN_MONITORING_WINDOW_SIZE must be a positive integer.")
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("CHURN_MONITORING_WINDOW_SIZE must be a positive integer.") from exc
    if value < 1:
        raise ValueError("CHURN_MONITORING_WINDOW_SIZE must be a positive integer.")
    return value


def _psi_status(psi: float, warning_threshold: float, critical_threshold: float) -> str:
    if psi >= critical_threshold:
        return "critical"
    if psi >= warning_threshold:
        return "warning"
    return "stable"


def compute_data_drift(
    current: pd.DataFrame,
    reference_profile: Mapping[str, Any],
    *,
    warning_threshold: float = DRIFT_WARNING_THRESHOLD,
    critical_threshold: float = DRIFT_CRITICAL_THRESHOLD,
) -> dict[str, Any]:
    """Compare current feature rows against a reference profile using PSI."""
    if not isinstance(current, pd.DataFrame):
        raise TypeError("current must be a pandas DataFrame.")
    if current.empty:
        raise ValueError("Current feature window must contain at least one row.")
    warning = float(warning_threshold)
    critical = float(critical_threshold)
    if not (math.isfinite(warning) and math.isfinite(critical)) or warning < 0:
        raise ValueError("Drift thresholds must be finite and non-negative.")
    if warning >= critical:
        raise ValueError("warning_threshold must be smaller than critical_threshold.")

    feature_profiles = (
        reference_profile.get("features") if isinstance(reference_profile, Mapping) else None
    )
    if not isinstance(feature_profiles, Mapping) or not feature_profiles:
        raise ValueError("Reference profile must contain a non-empty 'features' object.")
    missing = [feature for feature in feature_profiles if feature not in current.columns]
    if missing:
        raise ValueError(f"Current feature window is missing columns: {missing}")

    results: list[dict[str, Any]] = []
    for feature, profile in feature_profiles.items():
        if not isinstance(profile, Mapping):
            raise TypeError(f"Invalid reference profile for feature {feature!r}.")
        feature_type = profile.get("type")
        if feature_type == "numeric":
            values = _numeric_values(current[feature])
            if values.size == 0:
                results.append(
                    {
                        "feature": feature,
                        "type": "numeric",
                        "psi": None,
                        "status": "insufficient_data",
                        "drifted": False,
                        "reference_mean": profile.get("mean"),
                        "current_mean": None,
                    }
                )
                continue
            edges = [float(edge) for edge in profile.get("interior_edges", [])]
            expected = [float(value) for value in profile.get("expected_proportions", [])]
            if len(expected) != len(edges) + 1:
                raise ValueError(f"Invalid numeric bins in reference profile for {feature!r}.")
            actual = _numeric_bin_proportions(values, edges)
            psi = _population_stability_index(expected, actual)
            status = _psi_status(psi, warning, critical)
            results.append(
                {
                    "feature": feature,
                    "type": "numeric",
                    "psi": psi,
                    "status": status,
                    "drifted": status != "stable",
                    "reference_mean": profile.get("mean"),
                    "current_mean": float(np.mean(values)),
                }
            )
        elif feature_type == "categorical":
            reference_categories = profile.get("categories")
            if not isinstance(reference_categories, Mapping) or not reference_categories:
                raise ValueError(f"Invalid categorical profile for feature {feature!r}.")
            values = _categorical_values(current[feature])
            current_counts = values.value_counts()
            categories = sorted(set(reference_categories) | set(current_counts.index))
            expected = [float(reference_categories.get(category, 0.0)) for category in categories]
            total = int(current_counts.sum())
            actual = [
                (float(current_counts.get(category, 0)) / total if total else 0.0)
                for category in categories
            ]
            psi = _population_stability_index(expected, actual)
            status = _psi_status(psi, warning, critical)
            unseen = sorted(set(current_counts.index) - set(reference_categories))
            results.append(
                {
                    "feature": feature,
                    "type": "categorical",
                    "psi": psi,
                    "status": status,
                    "drifted": status != "stable",
                    "unseen_categories": unseen,
                }
            )
        else:
            raise ValueError(f"Unsupported feature type {feature_type!r} for {feature!r}.")

    evaluable = [result for result in results if result["status"] != "insufficient_data"]
    if not evaluable:
        overall = "insufficient_data"
    elif any(result["status"] == "critical" for result in evaluable):
        overall = "critical"
    elif any(result["status"] == "warning" for result in evaluable):
        overall = "warning"
    else:
        overall = "stable"
    psi_values = [result["psi"] for result in evaluable if result["psi"] is not None]
    return {
        "status": overall,
        "drifted": overall in {"warning", "critical"},
        "max_psi": max(psi_values) if psi_values else None,
        "sample_size": len(current),
        "reference_rows": reference_profile.get("row_count"),
        "warning_threshold": warning,
        "critical_threshold": critical,
        "features": results,
        "evaluated_at": _utc_now_iso(),
    }


def _to_bool_series(series: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    converted: list[bool] = []
    for value in series.tolist():
        if isinstance(value, (bool, np.bool_)) or (
            isinstance(value, (int, np.integer)) and value in (0, 1)
        ):
            converted.append(bool(value))
        else:
            raise ValueError(f"{name} must contain boolean values.")
    return pd.Series(converted, index=series.index, name=series.name, dtype=bool)


def summarize_model_performance(outcomes: pd.DataFrame) -> dict[str, Any]:
    """Compute production performance metrics from labeled prediction outcomes."""
    if not isinstance(outcomes, pd.DataFrame):
        raise TypeError("outcomes must be a pandas DataFrame.")
    required = {"actual_churn", "predicted_churn", "predicted_probability"}
    if outcomes.empty:
        return {
            "status": "insufficient_data",
            "labeled_count": 0,
            "actual_positive_rate": None,
            "predicted_positive_rate": None,
            "mean_predicted_probability": None,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "roc_auc": None,
            "average_precision": None,
            "brier_score": None,
            "observed_at_min": None,
            "observed_at_max": None,
            "calculated_at": _utc_now_iso(),
        }
    missing = sorted(required - set(outcomes.columns))
    if missing:
        raise ValueError(f"Outcomes are missing required columns: {missing}")

    actual = _to_bool_series(outcomes["actual_churn"], "actual_churn")
    predicted = _to_bool_series(outcomes["predicted_churn"], "predicted_churn")
    probabilities = pd.to_numeric(outcomes["predicted_probability"], errors="coerce")
    if probabilities.isna().any() or not probabilities.between(0.0, 1.0).all():
        raise ValueError("predicted_probability must contain finite values between 0 and 1.")

    y_true = actual.to_numpy(dtype=int)
    y_pred = predicted.to_numpy(dtype=int)
    y_score = probabilities.to_numpy(dtype=float)
    both_classes = len(set(y_true.tolist())) == 2
    roc_auc = float(roc_auc_score(y_true, y_score)) if both_classes else None
    average_precision = float(average_precision_score(y_true, y_score)) if both_classes else None

    observed_min: str | None = None
    observed_max: str | None = None
    if "observed_at" in outcomes.columns:
        observed = pd.to_datetime(outcomes["observed_at"], utc=True, errors="coerce").dropna()
        if not observed.empty:
            observed_min = observed.min().isoformat().replace("+00:00", "Z")
            observed_max = observed.max().isoformat().replace("+00:00", "Z")

    return {
        "status": "ok",
        "labeled_count": len(outcomes),
        "actual_positive_rate": float(actual.mean()),
        "predicted_positive_rate": float(predicted.mean()),
        "mean_predicted_probability": float(probabilities.mean()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "brier_score": float(np.mean((y_score - y_true) ** 2)),
        "observed_at_min": observed_min,
        "observed_at_max": observed_max,
        "calculated_at": _utc_now_iso(),
    }


def _feature_records(customers: pd.DataFrame) -> list[dict[str, Any]]:
    columns = [column for column in FEATURE_COLUMNS if column in customers.columns]
    if not columns or customers.empty:
        return []
    selected = customers.loc[:, columns]
    try:
        records = json.loads(selected.to_json(orient="records"))
    except (TypeError, ValueError):
        return []
    return [record for record in records if isinstance(record, dict)]


def _render_gauge_family(name: str, help_text: str, samples: Sequence[tuple[Labels, float]]) -> str:
    if not samples:
        return ""
    lines = [f"# HELP {name} {help_text}", f"# TYPE {name} gauge"]
    for labels, value in samples:
        if not math.isfinite(float(value)):
            continue
        lines.append(f"{name}{_format_labels(labels)} {_format_number(float(value))}")
    return "\n".join(lines)


class MonitoringService:
    """Stateful monitoring facade used by the FastAPI application."""

    def __init__(
        self,
        *,
        store: PredictionStore | None = None,
        reference_profile: Mapping[str, Any] | None = None,
        reference_profile_path: str | Path | None = None,
        warning_threshold: float = DRIFT_WARNING_THRESHOLD,
        critical_threshold: float = DRIFT_CRITICAL_THRESHOLD,
        window_size: int | str | None = None,
    ) -> None:
        self.registry = MetricsRegistry()
        self._store = store
        self._lock = threading.Lock()
        warning = float(warning_threshold)
        critical = float(critical_threshold)
        if (
            not (math.isfinite(warning) and math.isfinite(critical))
            or warning < 0
            or warning >= critical
        ):
            raise ValueError(
                "Drift thresholds must be finite, with warning non-negative and below critical."
            )
        self._warning_threshold = warning
        self._critical_threshold = critical
        try:
            self._window_size = resolve_monitoring_window_size(window_size)
        except ValueError as exc:
            logger.warning(
                "Invalid CHURN_MONITORING_WINDOW_SIZE; using %s: %s",
                DEFAULT_MONITORING_WINDOW_SIZE,
                exc,
            )
            self._window_size = DEFAULT_MONITORING_WINDOW_SIZE
        self._window: deque[dict[str, Any]] = deque(maxlen=self._window_size)
        self._reference_profile: dict[str, Any] | None = None
        self._reference_profile_path: Path | None = None
        self._reference_error: str | None = None

        if reference_profile is not None:
            if not isinstance(reference_profile, Mapping) or not reference_profile.get("features"):
                self._reference_error = (
                    "Reference profile must contain a non-empty features object."
                )
            else:
                self._reference_profile = dict(reference_profile)
        else:
            try:
                path = resolve_reference_profile_path(reference_profile_path)
                self._reference_profile_path = path
                if path.is_file():
                    self._reference_profile = load_reference_profile(path)
                    log_event(
                        logger,
                        logging.INFO,
                        "reference_profile_loaded",
                        "Loaded data drift reference profile.",
                        path=str(path),
                        reference_rows=self._reference_profile.get("row_count"),
                        feature_count=len(self._reference_profile.get("features", {})),
                    )
                else:
                    self._reference_error = f"Reference profile not found at {path}."
            except (OSError, TypeError, ValueError) as exc:
                self._reference_error = str(exc)
                logger.warning("Could not load data drift reference profile: %s", exc)

    @property
    def window_size(self) -> int:
        return self._window_size

    @property
    def store(self) -> PredictionStore | None:
        with self._lock:
            return self._store

    def attach_store(self, store: PredictionStore | None) -> None:
        with self._lock:
            self._store = store

    def record_prediction(
        self,
        *,
        endpoint: str,
        mode: str,
        row_count: int,
        latency_seconds: float,
        customers: pd.DataFrame | None = None,
    ) -> None:
        labels = {"endpoint": endpoint, "mode": mode}
        self.registry.increment("churn_prediction_requests_total", labels)
        self.registry.increment("churn_prediction_rows_total", labels, amount=float(row_count))
        self.registry.observe("churn_prediction_latency_seconds", latency_seconds, labels)
        if customers is not None:
            records = _feature_records(customers)
            if records:
                with self._lock:
                    self._window.extend(records)

    def record_error(self, *, endpoint: str, error_type: str) -> None:
        self.registry.increment(
            "churn_prediction_errors_total",
            {"endpoint": endpoint, "error_type": error_type},
        )

    def record_outcomes(self, count: int) -> None:
        if count > 0:
            self.registry.increment("churn_prediction_outcomes_total", amount=float(count))

    def record_http_request(
        self,
        *,
        method: str,
        path: str,
        status: int,
        duration_seconds: float,
    ) -> None:
        labels = {"method": method.upper(), "path": path, "status": str(status)}
        self.registry.increment("churn_http_requests_total", labels)
        self.registry.observe("churn_http_request_duration_seconds", duration_seconds, labels)

    def _recent_features(self) -> pd.DataFrame:
        with self._lock:
            records = list(self._window)
        if records:
            frame = pd.DataFrame(records)
            return frame.reindex(columns=list(FEATURE_COLUMNS))
        store = self.store
        if store is None:
            return pd.DataFrame(columns=list(FEATURE_COLUMNS))
        try:
            frame = store.load_recent_features(limit=self._window_size)
        except PredictionStoreError as exc:
            logger.warning("Could not load recent features for drift monitoring: %s", exc)
            return pd.DataFrame(columns=list(FEATURE_COLUMNS))
        if not isinstance(frame, pd.DataFrame):
            return pd.DataFrame(columns=list(FEATURE_COLUMNS))
        return frame.reindex(columns=list(FEATURE_COLUMNS))

    @staticmethod
    def _drift_unavailable(status: str, reason: str, **extra: Any) -> dict[str, Any]:
        return {
            "status": status,
            "drifted": False,
            "max_psi": None,
            "sample_size": 0,
            "reference_rows": None,
            "reason": reason,
            "features": [],
            "evaluated_at": _utc_now_iso(),
            **extra,
        }

    def drift_snapshot(self) -> dict[str, Any]:
        if self._reference_profile is None:
            return self._drift_unavailable(
                "unavailable",
                self._reference_error or "Reference profile is not configured.",
                reference_profile_path=(
                    str(self._reference_profile_path)
                    if self._reference_profile_path is not None
                    else None
                ),
            )
        current = self._recent_features()
        if current.empty:
            return self._drift_unavailable(
                "insufficient_data",
                "No recent feature observations are available for drift evaluation.",
                reference_rows=self._reference_profile.get("row_count"),
            )
        try:
            return compute_data_drift(
                current,
                self._reference_profile,
                warning_threshold=self._warning_threshold,
                critical_threshold=self._critical_threshold,
            )
        except (TypeError, ValueError) as exc:
            logger.warning("Data drift evaluation failed: %s", exc)
            return self._drift_unavailable("unavailable", str(exc))
        except Exception as exc:  # pragma: no cover - defensive for malformed profiles
            logger.exception("Unexpected data drift monitoring error.")
            return self._drift_unavailable("unavailable", str(exc))

    def performance_snapshot(self) -> dict[str, Any]:
        store = self.store
        if store is None:
            return {
                "status": "unavailable",
                "labeled_count": 0,
                "reason": "Prediction store is unavailable.",
                "calculated_at": _utc_now_iso(),
            }
        try:
            outcomes = store.load_outcomes()
            summary = summarize_model_performance(outcomes)
        except (PredictionStoreError, TypeError, ValueError) as exc:
            logger.warning("Could not compute model performance: %s", exc)
            return {
                "status": "unavailable",
                "labeled_count": 0,
                "reason": str(exc),
                "calculated_at": _utc_now_iso(),
            }
        if summary["status"] == "insufficient_data":
            summary["reason"] = "No outcome labels have been recorded yet."
        return summary

    def _traffic_summary(self) -> dict[str, Any]:
        request_samples = self.registry.counter_series("churn_prediction_requests_total")
        row_samples = self.registry.counter_series("churn_prediction_rows_total")
        row_index = {
            (labels.get("endpoint"), labels.get("mode")): value for labels, value in row_samples
        }
        by_endpoint = [
            {
                "endpoint": labels.get("endpoint"),
                "mode": labels.get("mode"),
                "requests": value,
                "rows": row_index.get((labels.get("endpoint"), labels.get("mode")), 0.0),
            }
            for labels, value in request_samples
        ]
        return {
            "prediction_requests": sum(value for _, value in request_samples),
            "scored_rows": sum(value for _, value in row_samples),
            "outcomes_recorded": self.registry.counter_value("churn_prediction_outcomes_total"),
            "by_endpoint_mode": by_endpoint,
        }

    def _error_summary(self) -> dict[str, Any]:
        samples = self.registry.counter_series("churn_prediction_errors_total")
        by_type: dict[str, float] = {}
        by_endpoint: dict[str, float] = {}
        for labels, value in samples:
            error_type = labels.get("error_type", "unknown")
            endpoint = labels.get("endpoint", "unknown")
            by_type[error_type] = by_type.get(error_type, 0.0) + value
            by_endpoint[endpoint] = by_endpoint.get(endpoint, 0.0) + value
        return {
            "total": sum(value for _, value in samples),
            "by_type": dict(sorted(by_type.items())),
            "by_endpoint": dict(sorted(by_endpoint.items())),
        }

    def _latency_summary(self) -> dict[str, Any]:
        overall = self.registry.histogram_summary("churn_prediction_latency_seconds")
        series = self.registry.histogram_series("churn_prediction_latency_seconds")
        return {
            **overall,
            "by_endpoint_mode": [{"labels": labels, **summary} for labels, summary in series],
        }

    def _http_summary(self) -> dict[str, Any]:
        samples = self.registry.counter_series("churn_http_requests_total")
        status_counts: dict[str, float] = {}
        for labels, value in samples:
            status = labels.get("status", "unknown")
            status_counts[status] = status_counts.get(status, 0.0) + value
        return {
            "requests_total": sum(value for _, value in samples),
            "by_status": dict(sorted(status_counts.items())),
            "latency": self.registry.histogram_summary("churn_http_request_duration_seconds"),
        }

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable monitoring snapshot."""
        return {
            "generated_at": _utc_now_iso(),
            "traffic": self._traffic_summary(),
            "latency": self._latency_summary(),
            "errors": self._error_summary(),
            "http": self._http_summary(),
            "data_drift": self.drift_snapshot(),
            "model_performance": self.performance_snapshot(),
        }

    def render_prometheus(self) -> str:
        """Render dependency metrics, drift gauges, and performance gauges."""
        sections = [self.registry.render_prometheus().rstrip("\n")]

        drift = self.drift_snapshot()
        if drift["status"] in {"stable", "warning", "critical"}:
            gauges: list[tuple[Labels, float]] = [
                ({}, float(drift["max_psi"] or 0.0)),
                ({}, 1.0 if drift["drifted"] else 0.0),
                ({}, float(drift["sample_size"])),
            ]
            feature_samples = [
                ({"feature": feature["feature"]}, float(feature["psi"]))
                for feature in drift.get("features", [])
                if feature.get("psi") is not None
            ]
            sections.append(
                _render_gauge_family(
                    "churn_prediction_data_drift_max_psi",
                    "Maximum PSI across monitored features in the recent window.",
                    [(labels, value) for labels, value in gauges[:1]],
                )
            )
            sections.append(
                _render_gauge_family(
                    "churn_prediction_data_drift_detected",
                    "1 when any monitored feature exceeds the drift warning threshold.",
                    gauges[1:2],
                )
            )
            sections.append(
                _render_gauge_family(
                    "churn_prediction_data_drift_samples",
                    "Number of recent feature rows evaluated for drift.",
                    gauges[2:3],
                )
            )
            sections.append(
                _render_gauge_family(
                    "churn_prediction_data_drift_psi",
                    "Population Stability Index per feature in the recent window.",
                    feature_samples,
                )
            )

        performance = self.performance_snapshot()
        if performance.get("status") == "ok":
            metric_names = (
                "roc_auc",
                "average_precision",
                "precision",
                "recall",
                "f1",
                "accuracy",
                "brier_score",
                "actual_positive_rate",
                "predicted_positive_rate",
            )
            performance_samples = [
                ({"metric": metric}, float(performance[metric]))
                for metric in metric_names
                if performance.get(metric) is not None
            ]
            sections.append(
                _render_gauge_family(
                    "churn_prediction_model_performance",
                    "Production model performance metrics from recorded outcomes.",
                    performance_samples,
                )
            )
            sections.append(
                _render_gauge_family(
                    "churn_prediction_model_labeled_samples",
                    "Number of labeled prediction outcomes used for performance metrics.",
                    [({}, float(performance["labeled_count"]))],
                )
            )
        return "\n".join(section for section in sections if section) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for building drift reference profiles."""
    parser = argparse.ArgumentParser(
        prog="python -m churn_prediction.monitoring",
        description="Production monitoring utilities for the churn prediction service.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser(
        "build-reference",
        help="Build a JSON drift reference profile from a feature CSV.",
    )
    build_parser.add_argument("--input", required=True, help="CSV containing customer features.")
    build_parser.add_argument(
        "--output",
        default=str(DEFAULT_REFERENCE_PROFILE_PATH),
        help="Destination JSON profile path (default: monitoring/reference_profile.json).",
    )
    args = parser.parse_args(argv)

    if args.command == "build-reference":
        source = Path(args.input).expanduser()
        if not source.is_file():
            parser.error(f"input CSV not found: {source}")
        frame = pd.read_csv(source)
        profile = build_reference_profile(frame)
        destination = save_reference_profile(profile, args.output)
        print(
            json.dumps(
                {
                    "output": str(destination),
                    "rows": profile["row_count"],
                    "features": len(profile["features"]),
                }
            )
        )
        return 0
    parser.error("Unknown command.")
    return 2


if __name__ == "__main__":  # pragma: no cover - exercised via CLI tests
    raise SystemExit(main())
