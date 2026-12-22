"""Structured application logging with JSON output for production services.

All ``churn_prediction`` modules log through the standard library. Calling
:func:`configure_logging` installs a single UTC-stamped JSON formatter on the
root logger so structured events (prediction latency, request IDs, errors, and
monitoring lifecycle messages) can be shipped to a log aggregator without
custom parsing rules. ``LOG_FORMAT=text`` is available for local development.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, TextIO

from .config import (
    DEFAULT_LOG_FORMAT,
    DEFAULT_LOG_LEVEL,
    LOG_FORMAT_ENV_VAR,
    LOG_LEVEL_ENV_VAR,
)

_HANDLER_MARKER = "_churn_monitoring_handler"
_STANDARD_RECORD_ATTRIBUTES = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "message",
        "module",
        "msecs",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


def _utc_timestamp(created: float) -> str:
    return datetime.fromtimestamp(created, tz=UTC).isoformat().replace("+00:00", "Z")


def _extra_fields(record: logging.LogRecord) -> dict[str, Any]:
    """Return non-standard LogRecord attributes as structured fields."""
    fields: dict[str, Any] = {}
    for key, value in record.__dict__.items():
        if key in _STANDARD_RECORD_ATTRIBUTES or key.startswith("_"):
            continue
        fields[key] = value
    return fields


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


class JsonLogFormatter(logging.Formatter):
    """Format log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": _utc_timestamp(record.created),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(_extra_fields(record))
        if record.exc_info:
            exception = record.exc_info[1]
            payload["exception"] = {
                "type": type(exception).__name__ if exception is not None else "Exception",
                "message": str(exception) if exception is not None else "",
                "traceback": self.formatException(record.exc_info),
            }
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)
        return json.dumps(_json_safe(payload), ensure_ascii=False, separators=(",", ":"))


class TextLogFormatter(logging.Formatter):
    """Human-readable formatter for local development."""

    def format(self, record: logging.LogRecord) -> str:
        base = (
            f"{_utc_timestamp(record.created)} {record.levelname} "
            f"{record.name} {record.getMessage()}"
        )
        extras = _extra_fields(record)
        if extras:
            rendered = " ".join(f"{key}={_json_safe(value)}" for key, value in extras.items())
            base = f"{base} {rendered}"
        if record.exc_info:
            base = f"{base}\n{self.formatException(record.exc_info)}"
        if record.stack_info:
            base = f"{base}\n{self.formatStack(record.stack_info)}"
        return base


def resolve_log_level(level: str | int | None = None) -> int:
    """Resolve a log level from an argument or ``LOG_LEVEL``."""
    raw = level if level is not None else os.environ.get(LOG_LEVEL_ENV_VAR, DEFAULT_LOG_LEVEL)
    if isinstance(raw, bool):
        raise TypeError("LOG_LEVEL must be a standard logging level name or integer.")
    if isinstance(raw, int):
        return raw
    name = str(raw).strip().upper()
    mapping = logging.getLevelNamesMapping()
    if name not in mapping:
        raise ValueError(
            f"Unsupported LOG_LEVEL {raw!r}. Use DEBUG, INFO, WARNING, ERROR, or CRITICAL."
        )
    return int(mapping[name])


def resolve_log_format(json_format: bool | None = None) -> str:
    """Return ``json`` or ``text`` based on arguments and ``LOG_FORMAT``."""
    if json_format is not None:
        return "json" if json_format else "text"
    raw = str(os.environ.get(LOG_FORMAT_ENV_VAR, DEFAULT_LOG_FORMAT)).strip().lower()
    if raw not in {"json", "text"}:
        raise ValueError(f"Unsupported LOG_FORMAT {raw!r}. Use 'json' or 'text'.")
    return raw


def configure_logging(
    level: str | int | None = None,
    *,
    json_format: bool | None = None,
    stream: TextIO | None = None,
) -> None:
    """Configure application logging once with a structured handler.

    Existing third-party or test handlers on the root logger are preserved; any
    previously installed handler from this function is replaced so repeated
    ``create_app()`` calls do not duplicate log lines.
    """
    numeric_level = resolve_log_level(level)
    format_name = resolve_log_format(json_format)
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            root.removeHandler(handler)

    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setLevel(numeric_level)
    handler.setFormatter(JsonLogFormatter() if format_name == "json" else TextLogFormatter())
    setattr(handler, _HANDLER_MARKER, True)
    root.addHandler(handler)
    if root.level == logging.NOTSET or root.level > numeric_level:
        root.setLevel(numeric_level)
    logging.getLogger("churn_prediction").setLevel(numeric_level)


def log_event(
    logger: logging.Logger,
    level: int,
    event: str,
    message: str,
    *,
    exc_info: bool | BaseException | tuple | None = False,
    **fields: Any,
) -> None:
    """Emit a structured log record with a stable ``event`` field."""
    logger.log(level, message, exc_info=exc_info, extra={"event": event, **fields})
