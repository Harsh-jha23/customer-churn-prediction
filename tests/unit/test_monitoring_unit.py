"""Fast unit tests for monitoring metrics, drift detection, and performance summaries."""

from __future__ import annotations

import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from churn_prediction.config import (
    DEFAULT_MONITORING_WINDOW_SIZE,
    DEFAULT_REFERENCE_PROFILE_PATH,
    PROJECT_ROOT,
)
from churn_prediction.features import FEATURE_COLUMNS
from churn_prediction.monitoring import (
    LATENCY_BUCKETS,
    METRIC_DEFINITIONS,
    MetricsRegistry,
    MonitoringService,
    build_reference_profile,
    compute_data_drift,
    load_reference_profile,
    main,
    resolve_monitoring_window_size,
    resolve_reference_profile_path,
    save_reference_profile,
    summarize_model_performance,
)
from churn_prediction.storage import PredictionStore, PredictionStoreError
from tests.helpers import make_customer_frame

pytestmark = pytest.mark.unit


# --- Metrics registry -----------------------------------------------------------------


def test_metrics_registry_counts_by_sorted_labels_and_sums_series() -> None:
    registry = MetricsRegistry()

    registry.increment(
        "churn_prediction_errors_total",
        {"endpoint": "/predict", "error_type": "validation_error"},
    )
    registry.increment(
        "churn_prediction_errors_total",
        {"error_type": "validation_error", "endpoint": "/predict"},
        amount=2,
    )
    registry.increment(
        "churn_prediction_errors_total",
        {"endpoint": "/predict/batch", "error_type": "model_unavailable"},
    )

    assert (
        registry.counter_value(
            "churn_prediction_errors_total",
            {"endpoint": "/predict", "error_type": "validation_error"},
        )
        == 3.0
    )
    assert registry.counter_value("missing_metric") == 0.0
    series = registry.counter_series("churn_prediction_errors_total")
    assert series == [
        ({"endpoint": "/predict", "error_type": "validation_error"}, 3.0),
        ({"endpoint": "/predict/batch", "error_type": "model_unavailable"}, 1.0),
    ]


def test_metrics_registry_histogram_buckets_and_summary() -> None:
    registry = MetricsRegistry(latency_buckets=(0.005, 0.01, 0.05, 0.5))
    labels = {"endpoint": "/predict", "mode": "single"}

    for value in (0.003, 0.02, 0.3):
        registry.observe("churn_prediction_latency_seconds", value, labels)

    summary = registry.histogram_summary("churn_prediction_latency_seconds")
    assert summary["count"] == 3
    assert summary["sum"] == pytest.approx(0.323)
    assert summary["average"] == pytest.approx(0.323 / 3)
    assert summary["minimum"] == pytest.approx(0.003)
    assert summary["maximum"] == pytest.approx(0.3)
    assert summary["p50"] == pytest.approx(0.05)
    assert summary["p95"] == pytest.approx(0.5)
    assert summary["p99"] == pytest.approx(0.5)
    assert [bucket["count"] for bucket in summary["buckets"]] == [1, 1, 2, 3, 3]

    series = registry.histogram_series("churn_prediction_latency_seconds")
    assert len(series) == 1
    assert series[0][0] == labels
    assert series[0][1]["count"] == 3


def test_metrics_registry_aggregates_histograms_across_labels() -> None:
    registry = MetricsRegistry(latency_buckets=(0.01, 0.1))
    registry.observe(
        "churn_prediction_latency_seconds",
        0.02,
        {"endpoint": "/predict", "mode": "single"},
    )
    registry.observe(
        "churn_prediction_latency_seconds",
        0.2,
        {"endpoint": "/predict/batch", "mode": "batch"},
    )

    summary = registry.histogram_summary("churn_prediction_latency_seconds")

    assert summary["count"] == 2
    assert summary["sum"] == pytest.approx(0.22)
    assert summary["minimum"] == pytest.approx(0.02)
    assert summary["maximum"] == pytest.approx(0.2)
    assert [bucket["count"] for bucket in summary["buckets"]] == [0, 1, 2]


def test_metrics_registry_empty_histogram_summary_has_null_quantiles() -> None:
    registry = MetricsRegistry()

    summary = registry.histogram_summary("churn_prediction_latency_seconds")

    assert summary["count"] == 0
    assert summary["sum"] == 0.0
    assert summary["average"] is None
    assert summary["minimum"] is None
    assert summary["maximum"] is None
    assert summary["p50"] is None
    assert summary["p95"] is None
    assert summary["p99"] is None
    assert len(summary["buckets"]) == len(LATENCY_BUCKETS) + 1


def test_metrics_registry_renders_prometheus_text_with_escaping() -> None:
    registry = MetricsRegistry(latency_buckets=(0.01, 0.1))
    registry.increment(
        "churn_prediction_errors_total",
        {
            "endpoint": "/predict",
            "error_type": 'bad"label\nwith\\slash',
        },
    )
    registry.observe(
        "churn_prediction_latency_seconds",
        0.02,
        {"endpoint": "/predict", "mode": "single"},
    )
    rendered = registry.render_prometheus()

    assert rendered.endswith("\n")
    for metric_name in METRIC_DEFINITIONS:
        assert f"# HELP {metric_name} " in rendered
        assert f"# TYPE {metric_name} " in rendered
    assert (
        'churn_prediction_errors_total{endpoint="/predict",'
        'error_type="bad\\"label\\nwith\\\\slash"} 1.0' in rendered
    )
    assert (
        'churn_prediction_latency_seconds_bucket{endpoint="/predict",le="0.01",mode="single"} 0'
        in rendered
    )
    assert (
        'churn_prediction_latency_seconds_bucket{endpoint="/predict",le="+Inf",mode="single"} 1'
        in rendered
    )
    assert (
        'churn_prediction_latency_seconds_sum{endpoint="/predict",mode="single"} 0.02' in rendered
    )
    assert 'churn_prediction_latency_seconds_count{endpoint="/predict",mode="single"} 1' in rendered


@pytest.mark.parametrize("buckets", [(), (0.0,), (-0.1,), (math.nan,), (math.inf,)])
def test_metrics_registry_rejects_invalid_latency_buckets(buckets: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="latency_buckets"):
        MetricsRegistry(latency_buckets=buckets)


@pytest.mark.parametrize("amount", [-1.0, math.nan, math.inf])
def test_metrics_registry_rejects_invalid_counter_increments(amount: float) -> None:
    registry = MetricsRegistry()
    with pytest.raises(ValueError, match="Counter increment"):
        registry.increment("churn_prediction_requests_total", amount=amount)


@pytest.mark.parametrize("value", [-0.1, math.nan, math.inf])
def test_metrics_registry_rejects_invalid_histogram_observations(value: float) -> None:
    registry = MetricsRegistry()
    with pytest.raises(ValueError, match="Histogram observations"):
        registry.observe("churn_prediction_latency_seconds", value)


def test_metrics_registry_is_thread_safe() -> None:
    registry = MetricsRegistry()
    barrier = threading.Barrier(8)

    def worker() -> None:
        barrier.wait()
        for _ in range(100):
            registry.increment("churn_prediction_requests_total", {"endpoint": "/predict"})
            registry.observe("churn_prediction_latency_seconds", 0.01, {"endpoint": "/predict"})

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(worker) for _ in range(8)]
        for future in futures:
            future.result()

    assert (
        registry.counter_value("churn_prediction_requests_total", {"endpoint": "/predict"}) == 800.0
    )
    assert registry.histogram_summary("churn_prediction_latency_seconds")["count"] == 800


# --- Drift profiling ------------------------------------------------------------------


def test_build_reference_profile_captures_numeric_and_categorical_baselines(
    reference_profile: dict[str, object],
) -> None:
    features = reference_profile["features"]
    assert reference_profile["schema_version"] == 1
    assert reference_profile["row_count"] == 120
    assert set(features) == set(FEATURE_COLUMNS)

    tenure = features["tenure"]
    assert tenure["type"] == "numeric"
    assert tenure["count"] == 120
    assert tenure["mean"] == pytest.approx(65.5)
    assert sum(tenure["expected_proportions"]) == pytest.approx(1.0)
    assert len(tenure["expected_proportions"]) == len(tenure["interior_edges"]) + 1

    contract = features["Contract"]
    assert contract["type"] == "categorical"
    assert contract["count"] == 120
    assert contract["categories"] == {
        "Month-to-month": pytest.approx(1 / 3),
        "One year": pytest.approx(1 / 3),
        "Two year": pytest.approx(1 / 3),
    }


def test_build_reference_profile_handles_constant_numeric_feature() -> None:
    frame = make_customer_frame(n_rows=30)
    frame["tenure"] = 7

    profile = build_reference_profile(frame)
    tenure = profile["features"]["tenure"]

    assert len(tenure["interior_edges"]) == 2
    assert tenure["expected_proportions"] == [0.0, 1.0, 0.0]
    current = frame.copy()
    assert compute_data_drift(current, profile)["status"] == "stable"
    shifted = frame.copy()
    shifted["tenure"] = 100
    drifted = compute_data_drift(shifted, profile)
    assert drifted["status"] == "critical"
    assert drifted["drifted"] is True


def test_build_reference_profile_validates_inputs() -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        build_reference_profile([{"tenure": 1}])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one row"):
        build_reference_profile(pd.DataFrame())
    missing = make_customer_frame(n_rows=5).drop(columns=["Contract"])
    with pytest.raises(ValueError, match="missing feature columns"):
        build_reference_profile(missing)
    unclassified = make_customer_frame(n_rows=5)
    unclassified["mystery"] = 1
    with pytest.raises(ValueError, match="declared numeric or categorical"):
        build_reference_profile(
            unclassified,
            feature_columns=[*FEATURE_COLUMNS, "mystery"],
            numeric_features=[*FEATURE_COLUMNS[:3]],
            categorical_features=[*FEATURE_COLUMNS[3:]],
        )
    bad_numeric = make_customer_frame(n_rows=5)
    bad_numeric["tenure"] = np.nan
    with pytest.raises(ValueError, match="no finite values"):
        build_reference_profile(bad_numeric)


def test_save_and_load_reference_profile_round_trip(
    reference_profile: dict[str, object], tmp_path: Path
) -> None:
    destination = save_reference_profile(reference_profile, tmp_path / "nested" / "profile.json")

    assert destination.is_file()
    saved = json.loads(destination.read_text(encoding="utf-8"))
    loaded = load_reference_profile(destination)

    assert loaded == saved
    assert loaded["features"] == reference_profile["features"]


def test_load_reference_profile_rejects_invalid_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        load_reference_profile(tmp_path / "missing.json")

    malformed = tmp_path / "malformed.json"
    malformed.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not parse"):
        load_reference_profile(malformed)

    list_payload = tmp_path / "list.json"
    list_payload.write_text("[]", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        load_reference_profile(list_payload)

    empty_features = tmp_path / "empty.json"
    empty_features.write_text('{"features": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty 'features'"):
        load_reference_profile(empty_features)


def test_compute_data_drift_stable_for_identical_distribution(
    reference_profile: dict[str, object],
) -> None:
    current = make_customer_frame(n_rows=120)

    drift = compute_data_drift(current, reference_profile)

    assert drift["status"] == "stable"
    assert drift["drifted"] is False
    assert drift["max_psi"] == pytest.approx(0.0, abs=1e-12)
    assert drift["sample_size"] == 120
    assert drift["reference_rows"] == 120
    assert len(drift["features"]) == len(FEATURE_COLUMNS)
    assert all(feature["status"] == "stable" for feature in drift["features"])


def test_compute_data_drift_detects_shifted_numeric_and_categorical_inputs(
    reference_profile: dict[str, object],
) -> None:
    current = make_customer_frame(n_rows=60)
    current["tenure"] = current["tenure"] * 10
    current["MonthlyCharges"] = current["MonthlyCharges"] + 500
    current["TotalCharges"] = current["TotalCharges"] + 100_000
    current["Contract"] = "Lifetime"

    drift = compute_data_drift(current, reference_profile)

    assert drift["status"] == "critical"
    assert drift["drifted"] is True
    assert drift["max_psi"] is not None and drift["max_psi"] >= 0.25
    by_feature = {feature["feature"]: feature for feature in drift["features"]}
    assert by_feature["tenure"]["status"] == "critical"
    assert by_feature["tenure"]["current_mean"] == pytest.approx(355.0)
    assert by_feature["Contract"]["status"] == "critical"
    assert by_feature["Contract"]["unseen_categories"] == ["Lifetime"]


def test_compute_data_drift_warning_threshold_boundary(
    reference_profile: dict[str, object],
) -> None:
    current = make_customer_frame(n_rows=120)
    current["Contract"] = [
        "Month-to-month" if index % 5 else "One year" for index in range(len(current))
    ]

    drift = compute_data_drift(
        current,
        reference_profile,
        warning_threshold=0.01,
        critical_threshold=10.0,
    )

    assert drift["status"] == "warning"
    assert drift["drifted"] is True


def test_compute_data_drift_handles_insufficient_numeric_values(
    reference_profile: dict[str, object],
) -> None:
    current = make_customer_frame(n_rows=120)
    current["tenure"] = np.nan

    drift = compute_data_drift(current, reference_profile)

    by_feature = {feature["feature"]: feature for feature in drift["features"]}
    assert by_feature["tenure"]["status"] == "insufficient_data"
    assert by_feature["tenure"]["psi"] is None
    assert by_feature["tenure"]["drifted"] is False
    assert by_feature["tenure"]["current_mean"] is None
    assert drift["status"] == "stable"


def test_compute_data_drift_reports_insufficient_data_when_nothing_is_evaluable() -> None:
    frame = make_customer_frame(n_rows=10)
    profile = build_reference_profile(frame)
    profile["features"] = {"tenure": profile["features"]["tenure"]}
    current = frame[["tenure"]].copy()
    current["tenure"] = np.nan

    drift = compute_data_drift(current, profile)

    assert drift["status"] == "insufficient_data"
    assert drift["drifted"] is False
    assert drift["max_psi"] is None


@pytest.mark.parametrize(
    ("current", "profile_patch", "error", "match"),
    [
        ([], None, TypeError, "DataFrame"),
        (pd.DataFrame(), None, ValueError, "at least one row"),
        (
            make_customer_frame(n_rows=2).drop(columns=["tenure"]),
            None,
            ValueError,
            "missing columns",
        ),
        (
            make_customer_frame(n_rows=2),
            {"__replace__": {}},
            ValueError,
            "non-empty 'features'",
        ),
        (
            make_customer_frame(n_rows=2),
            {"features": {"tenure": "invalid"}},
            TypeError,
            "Invalid reference profile",
        ),
        (
            make_customer_frame(n_rows=2),
            {"features": {"tenure": {"type": "unknown"}}},
            ValueError,
            "Unsupported feature type",
        ),
        (
            make_customer_frame(n_rows=2),
            {"features": {"Contract": {"type": "categorical", "categories": {}}}},
            ValueError,
            "Invalid categorical profile",
        ),
        (
            make_customer_frame(n_rows=2),
            {
                "features": {
                    "tenure": {
                        "type": "numeric",
                        "interior_edges": [],
                        "expected_proportions": [0.5, 0.5],
                    }
                }
            },
            ValueError,
            "Invalid numeric bins",
        ),
    ],
)
def test_compute_data_drift_validates_inputs(
    current: object,
    profile_patch: dict[str, object] | None,
    error: type[Exception],
    match: str,
    reference_profile: dict[str, object],
) -> None:
    profile = dict(reference_profile)
    if profile_patch is not None:
        if "__replace__" in profile_patch:
            profile = dict(profile_patch["__replace__"])  # type: ignore[arg-type]
        else:
            profile.update(profile_patch)
    with pytest.raises(error, match=match):
        compute_data_drift(current, profile)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("warning", "critical", "error", "match"),
    [
        (-0.1, 0.25, ValueError, "finite and non-negative"),
        (0.25, 0.1, ValueError, "smaller than critical"),
        (math.nan, 0.25, ValueError, "finite and non-negative"),
    ],
)
def test_compute_data_drift_validates_thresholds(
    warning: float,
    critical: float,
    error: type[Exception],
    match: str,
    reference_profile: dict[str, object],
) -> None:
    current = make_customer_frame(n_rows=5)
    with pytest.raises(error, match=match):
        compute_data_drift(
            current,
            reference_profile,
            warning_threshold=warning,
            critical_threshold=critical,
        )


def test_reference_profile_path_and_window_resolution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert resolve_reference_profile_path() == DEFAULT_REFERENCE_PROFILE_PATH
    assert resolve_reference_profile_path(tmp_path / "custom.json") == tmp_path / "custom.json"

    monkeypatch.setenv("CHURN_REFERENCE_PROFILE_PATH", "monitoring/custom.json")
    assert resolve_reference_profile_path() == PROJECT_ROOT / "monitoring" / "custom.json"

    absolute = tmp_path / "absolute.json"
    assert resolve_reference_profile_path(absolute) == absolute
    monkeypatch.setenv("CHURN_REFERENCE_PROFILE_PATH", "   ")
    with pytest.raises(ValueError, match="CHURN_REFERENCE_PROFILE_PATH"):
        resolve_reference_profile_path()
    with pytest.raises(TypeError, match="string or pathlib.Path"):
        resolve_reference_profile_path(123)  # type: ignore[arg-type]

    assert resolve_monitoring_window_size(25) == 25
    assert resolve_monitoring_window_size("12") == 12
    monkeypatch.setenv("CHURN_MONITORING_WINDOW_SIZE", "42")
    assert resolve_monitoring_window_size() == 42
    with pytest.raises(TypeError, match="positive integer"):
        resolve_monitoring_window_size(True)
    for invalid in (0, -1, "0", "abc", ""):
        with pytest.raises(ValueError, match="positive integer"):
            resolve_monitoring_window_size(invalid)


def test_reference_profile_build_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "customers.csv"
    output = tmp_path / "profile.json"
    make_customer_frame(n_rows=25).to_csv(source, index=False)

    exit_code = main(["build-reference", "--input", str(source), "--output", str(output)])

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"output": str(output), "rows": 25, "features": len(FEATURE_COLUMNS)}
    loaded = load_reference_profile(output)
    assert loaded["row_count"] == 25

    with pytest.raises(SystemExit) as exc_info:
        main(["build-reference", "--input", str(tmp_path / "missing.csv")])
    assert exc_info.value.code == 2


# --- Model performance ----------------------------------------------------------------


def test_summarize_model_performance_computes_binary_and_probability_metrics() -> None:
    outcomes = pd.DataFrame(
        {
            "actual_churn": [True, True, False, False],
            "predicted_churn": [True, False, True, False],
            "predicted_probability": [0.9, 0.4, 0.6, 0.1],
            "observed_at": [
                "2026-01-03T03:04:05Z",
                "2026-01-02T03:04:05Z",
                "2026-01-04T03:04:05Z",
                "2026-01-01T03:04:05Z",
            ],
        }
    )

    summary = summarize_model_performance(outcomes)

    assert summary["status"] == "ok"
    assert summary["labeled_count"] == 4
    assert summary["accuracy"] == pytest.approx(0.5)
    assert summary["precision"] == pytest.approx(0.5)
    assert summary["recall"] == pytest.approx(0.5)
    assert summary["f1"] == pytest.approx(0.5)
    assert summary["roc_auc"] == pytest.approx(0.75)
    assert summary["average_precision"] == pytest.approx(0.8333333333)
    assert summary["brier_score"] == pytest.approx((0.01 + 0.36 + 0.36 + 0.01) / 4)
    assert summary["actual_positive_rate"] == pytest.approx(0.5)
    assert summary["predicted_positive_rate"] == pytest.approx(0.5)
    assert summary["mean_predicted_probability"] == pytest.approx(0.5)
    assert summary["observed_at_min"] == "2026-01-01T03:04:05Z"
    assert summary["observed_at_max"] == "2026-01-04T03:04:05Z"
    assert summary["calculated_at"].endswith("Z")


def test_summarize_model_performance_empty_outcomes() -> None:
    summary = summarize_model_performance(pd.DataFrame())

    assert summary["status"] == "insufficient_data"
    assert summary["labeled_count"] == 0
    assert summary["precision"] is None
    assert summary["roc_auc"] is None
    assert summary["observed_at_min"] is None


def test_summarize_model_performance_single_class_omits_ranking_metrics() -> None:
    outcomes = pd.DataFrame(
        {
            "actual_churn": [False, False],
            "predicted_churn": [False, True],
            "predicted_probability": [0.2, 0.7],
        }
    )

    summary = summarize_model_performance(outcomes)

    assert summary["status"] == "ok"
    assert summary["roc_auc"] is None
    assert summary["average_precision"] is None
    assert summary["accuracy"] == pytest.approx(0.5)
    assert summary["precision"] == 0.0
    assert summary["recall"] == 0.0
    assert summary["f1"] == 0.0


@pytest.mark.parametrize(
    ("outcomes", "error", "match"),
    [
        ([], TypeError, "DataFrame"),
        (
            pd.DataFrame({"actual_churn": [True], "predicted_probability": [0.5]}),
            ValueError,
            "missing required columns",
        ),
        (
            pd.DataFrame(
                {
                    "actual_churn": ["yes"],
                    "predicted_churn": [True],
                    "predicted_probability": [0.5],
                }
            ),
            ValueError,
            "actual_churn must contain boolean",
        ),
        (
            pd.DataFrame(
                {
                    "actual_churn": [True],
                    "predicted_churn": ["yes"],
                    "predicted_probability": [0.5],
                }
            ),
            ValueError,
            "predicted_churn must contain boolean",
        ),
        (
            pd.DataFrame(
                {
                    "actual_churn": [True],
                    "predicted_churn": [True],
                    "predicted_probability": [1.2],
                }
            ),
            ValueError,
            "between 0 and 1",
        ),
    ],
)
def test_summarize_model_performance_validates_inputs(
    outcomes: object, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        summarize_model_performance(outcomes)  # type: ignore[arg-type]


@pytest.mark.parametrize("invalid_flag", [2, -1, 1.0, "1"])
def test_summarize_model_performance_rejects_non_boolean_integers(invalid_flag: object) -> None:
    outcomes = pd.DataFrame(
        {
            "actual_churn": [invalid_flag],
            "predicted_churn": [True],
            "predicted_probability": [0.5],
        }
    )

    with pytest.raises(ValueError, match="actual_churn must contain boolean"):
        summarize_model_performance(outcomes)


@pytest.mark.parametrize(
    ("warning", "critical"),
    [
        (math.nan, 0.25),
        (0.1, math.inf),
        (-0.1, 0.25),
        (0.25, 0.25),
        (0.5, 0.25),
    ],
)
def test_monitoring_service_rejects_invalid_thresholds(warning: float, critical: float) -> None:
    with pytest.raises(ValueError, match="Drift thresholds"):
        MonitoringService(warning_threshold=warning, critical_threshold=critical)


# --- Monitoring service ---------------------------------------------------------------


def test_monitoring_service_reports_traffic_latency_errors_http_drift_and_performance(
    sqlite_store: PredictionStore,
) -> None:
    customers = make_customer_frame(n_rows=3)
    service = MonitoringService(
        store=sqlite_store,
        reference_profile=build_reference_profile(customers),
    )
    predictions = pd.DataFrame(
        {
            "customerID": customers["customerID"],
            "churn_probability": [0.1, 0.6, 0.9],
            "churn_label": ["No", "Yes", "Yes"],
        }
    )
    saved = sqlite_store.save_predictions(
        predictions,
        source="pytest",
        customer_details=customers,
        mode="batch",
        endpoint="/predict/batch",
        model_name="test-model",
    )

    service.record_prediction(
        endpoint="/predict/batch",
        mode="batch",
        row_count=3,
        latency_seconds=0.15,
        customers=customers,
    )
    service.record_error(endpoint="/predict", error_type="validation_error")
    service.record_http_request(
        method="get",
        path="/health",
        status=200,
        duration_seconds=0.005,
    )
    recorded = sqlite_store.record_outcomes(
        [
            {
                "customerID": customers["customerID"].iloc[0],
                "actual_churn": False,
                "request_id": saved.request_id,
            },
            {
                "customerID": customers["customerID"].iloc[1],
                "actual_churn": True,
                "request_id": saved.request_id,
            },
            {
                "customerID": customers["customerID"].iloc[2],
                "actual_churn": True,
                "request_id": saved.request_id,
            },
        ]
    )
    service.record_outcomes(len(recorded))

    summary = service.summary()

    assert summary["traffic"]["prediction_requests"] == 1
    assert summary["traffic"]["scored_rows"] == 3
    assert summary["traffic"]["outcomes_recorded"] == 3
    assert summary["traffic"]["by_endpoint_mode"] == [
        {"endpoint": "/predict/batch", "mode": "batch", "requests": 1.0, "rows": 3.0}
    ]
    assert summary["latency"]["count"] == 1
    assert summary["latency"]["average"] == pytest.approx(0.15)
    assert summary["latency"]["by_endpoint_mode"][0]["labels"] == {
        "endpoint": "/predict/batch",
        "mode": "batch",
    }
    assert summary["errors"] == {
        "total": 1.0,
        "by_type": {"validation_error": 1.0},
        "by_endpoint": {"/predict": 1.0},
    }
    assert summary["http"]["requests_total"] == 1.0
    assert summary["http"]["by_status"] == {"200": 1.0}
    assert summary["data_drift"]["status"] == "stable"
    assert summary["data_drift"]["sample_size"] == 3
    performance = summary["model_performance"]
    assert performance["status"] == "ok"
    assert performance["labeled_count"] == 3
    assert performance["accuracy"] == pytest.approx(1.0)
    assert performance["precision"] == pytest.approx(1.0)
    assert performance["recall"] == pytest.approx(1.0)
    assert performance["roc_auc"] == pytest.approx(1.0)

    prometheus = service.render_prometheus()
    assert 'churn_prediction_requests_total{endpoint="/predict/batch",mode="batch"} 1.0' in (
        prometheus
    )
    assert 'churn_prediction_rows_total{endpoint="/predict/batch",mode="batch"} 3.0' in prometheus
    assert (
        'churn_prediction_errors_total{endpoint="/predict",error_type="validation_error"} 1.0'
        in prometheus
    )
    assert "churn_prediction_outcomes_total 3.0" in prometheus
    assert 'churn_http_requests_total{method="GET",path="/health",status="200"} 1.0' in prometheus
    assert "churn_prediction_data_drift_max_psi 0.0" in prometheus
    assert "churn_prediction_data_drift_detected 0.0" in prometheus
    assert "churn_prediction_data_drift_samples 3.0" in prometheus
    assert 'churn_prediction_data_drift_psi{feature="tenure"}' in prometheus
    assert 'churn_prediction_model_performance{metric="accuracy"} 1.0' in prometheus
    assert 'churn_prediction_model_performance{metric="roc_auc"} 1.0' in prometheus
    assert "churn_prediction_model_labeled_samples 3.0" in prometheus


def test_monitoring_service_detects_drift_and_bounds_window() -> None:
    baseline = make_customer_frame(n_rows=3)
    service = MonitoringService(
        reference_profile=build_reference_profile(baseline),
        window_size=3,
    )
    service.record_prediction(
        endpoint="/predict/batch",
        mode="batch",
        row_count=3,
        latency_seconds=0.1,
        customers=baseline,
    )
    assert service.drift_snapshot()["status"] == "stable"

    shifted = make_customer_frame(n_rows=5)
    shifted["tenure"] = 120
    shifted["Contract"] = "Lifetime"
    service.record_prediction(
        endpoint="/predict/batch",
        mode="batch",
        row_count=5,
        latency_seconds=0.2,
        customers=shifted,
    )

    drift = service.drift_snapshot()
    assert drift["status"] == "critical"
    assert drift["sample_size"] == 3
    assert drift["max_psi"] is not None and drift["max_psi"] >= 0.25
    row_samples = service.registry.counter_series("churn_prediction_rows_total")
    assert sum(value for _, value in row_samples) == 8.0


def test_monitoring_service_handles_missing_reference_profile_and_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = MonitoringService(reference_profile_path=tmp_path / "missing.json")

    drift = service.drift_snapshot()
    performance = service.performance_snapshot()

    assert drift["status"] == "unavailable"
    assert drift["drifted"] is False
    assert "not found" in drift["reason"].lower()
    assert drift["reference_profile_path"] == str(tmp_path / "missing.json")
    assert performance["status"] == "unavailable"
    assert performance["labeled_count"] == 0
    assert "Prediction store" in performance["reason"]

    summary = service.summary()
    assert summary["data_drift"]["status"] == "unavailable"
    assert summary["model_performance"]["status"] == "unavailable"
    prometheus = service.render_prometheus()
    assert "churn_prediction_data_drift_max_psi" not in prometheus
    assert "churn_prediction_model_performance" not in prometheus

    monkeypatch.setenv("CHURN_MONITORING_WINDOW_SIZE", "not-a-number")
    fallback = MonitoringService(reference_profile_path=tmp_path / "missing.json")
    assert fallback.window_size == DEFAULT_MONITORING_WINDOW_SIZE

    invalid_reference = MonitoringService(reference_profile={"features": {}})
    assert invalid_reference.drift_snapshot()["status"] == "unavailable"
    assert "non-empty features" in invalid_reference.drift_snapshot()["reason"]


def test_monitoring_service_handles_store_failures_gracefully(
    sqlite_store: PredictionStore,
    reference_profile: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = MonitoringService(store=sqlite_store, reference_profile=reference_profile)

    def fail_load_outcomes():
        raise PredictionStoreError("database down")

    def fail_load_features(limit: int = 500):
        raise PredictionStoreError("database down")

    monkeypatch.setattr(sqlite_store, "load_outcomes", fail_load_outcomes)
    monkeypatch.setattr(sqlite_store, "load_recent_features", fail_load_features)

    performance = service.performance_snapshot()
    drift = service.drift_snapshot()

    assert performance["status"] == "unavailable"
    assert "database down" in performance["reason"]
    assert drift["status"] == "insufficient_data"
    assert drift["reason"] == "No recent feature observations are available for drift evaluation."
    assert service.summary()["model_performance"]["status"] == "unavailable"


def test_monitoring_service_falls_back_to_persisted_recent_features(
    sqlite_store: PredictionStore,
) -> None:
    customers = make_customer_frame(n_rows=4)
    predictions = pd.DataFrame(
        {
            "customerID": customers["customerID"],
            "churn_probability": [0.2, 0.4, 0.6, 0.8],
            "churn_label": ["No", "No", "Yes", "Yes"],
        }
    )
    sqlite_store.save_predictions(
        predictions,
        source="pytest",
        customer_details=customers,
        mode="batch",
        endpoint="/predict/batch",
    )

    service = MonitoringService(
        store=sqlite_store,
        reference_profile=build_reference_profile(customers),
    )
    drift = service.drift_snapshot()

    assert drift["status"] == "stable"
    assert drift["sample_size"] == 4
    assert len(drift["features"]) == len(FEATURE_COLUMNS)

    service.record_prediction(
        endpoint="/predict",
        mode="single",
        row_count=1,
        latency_seconds=0.01,
        customers=customers.iloc[:1],
    )
    assert service.drift_snapshot()["sample_size"] == 1


def test_monitoring_service_attach_store_and_outcome_counter() -> None:
    service = MonitoringService(reference_profile={"features": {"tenure": {"type": "numeric"}}})
    # A malformed minimal profile must not crash summary generation.
    assert service.drift_snapshot()["status"] in {"stable", "unavailable", "insufficient_data"}
    assert service.store is None

    service.record_outcomes(0)
    service.record_outcomes(2)
    assert service.registry.counter_value("churn_prediction_outcomes_total") == 2.0

    engine_store = PredictionStore("sqlite:///:memory:")
    try:
        service.attach_store(engine_store)
        assert service.store is engine_store
        service.attach_store(None)
        assert service.store is None
    finally:
        engine_store.close()
