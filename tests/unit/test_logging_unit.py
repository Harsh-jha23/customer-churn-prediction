"""Unit tests for structured JSON logging configuration and formatting."""

from __future__ import annotations

import io
import json
import logging
import sys

import pytest

from churn_prediction.logging_config import (
    JsonLogFormatter,
    TextLogFormatter,
    configure_logging,
    log_event,
    resolve_log_format,
    resolve_log_level,
)

pytestmark = pytest.mark.unit


def _make_record(
    message: str = "Scored customers.",
    *,
    args: tuple[object, ...] = (),
    level: int = logging.INFO,
    extra: dict[str, object] | None = None,
) -> logging.LogRecord:
    record = logging.LogRecord(
        name="churn_prediction.test",
        level=level,
        pathname=__file__,
        lineno=10,
        msg=message,
        args=args,
        exc_info=None,
    )
    if extra:
        record.__dict__.update(extra)
    return record


def test_json_formatter_emits_standard_fields_and_extras() -> None:
    record = _make_record(
        "Scored %s rows.",
        args=(3,),
        extra={
            "event": "prediction_completed",
            "request_id": "req-123",
            "latency_ms": 12.5,
            "metadata": {"model": "xgb"},
        },
    )

    payload = json.loads(JsonLogFormatter().format(record))

    assert payload["timestamp"].endswith("Z")
    assert payload["level"] == "INFO"
    assert payload["logger"] == "churn_prediction.test"
    assert payload["message"] == "Scored 3 rows."
    assert payload["event"] == "prediction_completed"
    assert payload["request_id"] == "req-123"
    assert payload["latency_ms"] == 12.5
    assert payload["metadata"] == {"model": "xgb"}


def test_json_formatter_includes_exception_details() -> None:
    record = _make_record("Prediction failed.")
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        record.exc_info = sys.exc_info()

    payload = json.loads(JsonLogFormatter().format(record))

    assert payload["exception"]["type"] == "RuntimeError"
    assert payload["exception"]["message"] == "boom"
    assert "Traceback" in payload["exception"]["traceback"]


def test_json_formatter_serializes_non_json_values_as_strings() -> None:
    class Custom:
        def __str__(self) -> str:
            return "custom-value"

    record = _make_record(extra={"payload": Custom(), "items": (1, 2), "flag": True})

    payload = json.loads(JsonLogFormatter().format(record))

    assert payload["payload"] == "custom-value"
    assert payload["items"] == [1, 2]
    assert payload["flag"] is True


def test_text_formatter_renders_event_fields_and_exception() -> None:
    record = _make_record(extra={"event": "prediction_completed", "request_id": "abc"})
    try:
        raise ValueError("bad input")
    except ValueError:
        record.exc_info = sys.exc_info()

    rendered = TextLogFormatter().format(record)

    assert "INFO churn_prediction.test Scored customers." in rendered
    assert "event=prediction_completed" in rendered
    assert "request_id=abc" in rendered
    assert "ValueError: bad input" in rendered


def test_log_event_captures_structured_fields(tmp_path) -> None:
    log_file = tmp_path / "app.log"
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    original_level = root.level
    package_logger = logging.getLogger("churn_prediction")
    original_package_level = package_logger.level
    stream = log_file.open("w", encoding="utf-8")
    try:
        configure_logging(level="INFO", json_format=True, stream=stream)
        logger = logging.getLogger("churn_prediction.unit_test")
        log_event(
            logger,
            logging.INFO,
            "prediction_completed",
            "Scored customer.",
            request_id="req-1",
            row_count=1,
        )
        stream.flush()
        payload = json.loads(log_file.read_text(encoding="utf-8").strip())
    finally:
        root.handlers = original_handlers
        root.setLevel(original_level)
        package_logger.setLevel(original_package_level)
        stream.close()

    assert payload["event"] == "prediction_completed"
    assert payload["request_id"] == "req-1"
    assert payload["row_count"] == 1


def test_configure_logging_replaces_previous_handler() -> None:
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    original_level = root.level
    package_logger = logging.getLogger("churn_prediction")
    original_package_level = package_logger.level
    first = io.StringIO()
    second = io.StringIO()
    try:
        configure_logging(level="INFO", json_format=True, stream=first)
        configure_logging(level="INFO", json_format=True, stream=second)
        marker_handlers = [
            handler
            for handler in root.handlers
            if getattr(handler, "_churn_monitoring_handler", False)
        ]
        logging.getLogger("churn_prediction.unit_test").info("once")
    finally:
        root.handlers = original_handlers
        root.setLevel(original_level)
        package_logger.setLevel(original_package_level)

    assert len(marker_handlers) == 1
    assert first.getvalue() == ""
    assert "once" in second.getvalue()


def test_resolve_log_level_and_format(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_log_level("debug") == logging.DEBUG
    assert resolve_log_level(15) == 15

    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    assert resolve_log_level() == logging.WARNING

    monkeypatch.setenv("LOG_FORMAT", "text")
    assert resolve_log_format() == "text"
    assert resolve_log_format(json_format=True) == "json"
    assert resolve_log_format(json_format=False) == "text"


@pytest.mark.parametrize("level", ["verbose", "", "NOT_A_LEVEL"])
def test_resolve_log_level_rejects_unknown_names(level: str) -> None:
    with pytest.raises(ValueError, match="LOG_LEVEL"):
        resolve_log_level(level)


def test_resolve_log_level_rejects_boolean() -> None:
    with pytest.raises(TypeError, match="LOG_LEVEL"):
        resolve_log_level(True)  # type: ignore[arg-type]


def test_resolve_log_format_rejects_unknown_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_FORMAT", "xml")
    with pytest.raises(ValueError, match="LOG_FORMAT"):
        resolve_log_format()
