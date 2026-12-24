"""Prediction risk bands, history records, and PostgreSQL persistence.

The module keeps the pure scoring/history helpers separate from the SQLAlchemy
repository so dashboard and API code share one storage contract. PostgreSQL is
the production backend (``postgresql+psycopg://...``); SQLite is accepted for
lightweight tests and local verification of the repository layer.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Integer,
    String,
    Uuid,
    create_engine,
    delete,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from .config import (
    DATABASE_URL_ENV_VAR,
    DEFAULT_DATABASE_URL,
    DEFAULT_DECISION_THRESHOLD,
    ID_COLUMN,
)
from .features import FEATURE_COLUMNS
from .predict import CHURN_LABEL_COLUMN, CHURN_PROBABILITY_COLUMN

logger = logging.getLogger(__name__)

RISK_ORDER = ("Low", "Moderate", "High", "Critical")
HISTORY_COLUMNS = (
    "request_id",
    "timestamp",
    "customerID",
    "source",
    "churn_probability",
    "churn_prediction",
    "risk_category",
    "churn_label",
    "decision_threshold",
    "contract",
    "tenure",
    "monthly_charges",
    "total_charges",
)
REQUEST_COLUMNS = (
    "request_id",
    "timestamp",
    "source",
    "mode",
    "endpoint",
    "model_name",
    "decision_threshold",
    "record_count",
    "request_payload",
)
OUTCOME_COLUMNS = (
    "outcome_id",
    "history_id",
    "request_id",
    "customerID",
    "model_name",
    "predicted_probability",
    "predicted_churn",
    "decision_threshold",
    "actual_churn",
    "predicted_at",
    "observed_at",
)
DETAIL_COLUMNS = {
    "Contract": "contract",
    "tenure": "tenure",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
}
JSON_TYPE = JSON().with_variant(JSONB, "postgresql")
BIGINT_PK = BigInteger().with_variant(Integer, "sqlite")


class PredictionStoreError(RuntimeError):
    """Raised when prediction requests or history cannot be stored or loaded."""


class OutcomeLookupError(PredictionStoreError):
    """Raised when an outcome label cannot be matched to a stored prediction."""


class Base(DeclarativeBase):
    """Declarative base for prediction storage tables."""


class PredictionRequest(Base):
    """One API or dashboard scoring request."""

    __tablename__ = "prediction_requests"

    request_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    mode: Mapped[str] = mapped_column(String(16), nullable=False)
    endpoint: Mapped[str | None] = mapped_column(String(128), nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    decision_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    record_count: Mapped[int] = mapped_column(Integer, nullable=False)
    request_payload: Mapped[Any | None] = mapped_column(JSON_TYPE, nullable=True)


class PredictionHistory(Base):
    """One customer prediction stored as part of a scoring request."""

    __tablename__ = "prediction_history"

    id: Mapped[int] = mapped_column(BIGINT_PK, primary_key=True, autoincrement=True)
    request_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("prediction_requests.request_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    customer_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    churn_probability: Mapped[float] = mapped_column(Float, nullable=False)
    churn_prediction: Mapped[bool] = mapped_column(Boolean, nullable=False)
    churn_label: Mapped[str] = mapped_column(String(3), nullable=False)
    risk_category: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    decision_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    contract: Mapped[str | None] = mapped_column(String(64), nullable=True)
    tenure: Mapped[int | None] = mapped_column(Integer, nullable=True)
    monthly_charges: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_charges: Mapped[float | None] = mapped_column(Float, nullable=True)
    customer_features: Mapped[Any] = mapped_column(JSON_TYPE, nullable=False, default=dict)


class PredictionOutcome(Base):
    """Observed actual churn outcome matched to a stored prediction row."""

    __tablename__ = "prediction_outcomes"

    id: Mapped[int] = mapped_column(BIGINT_PK, primary_key=True, autoincrement=True)
    history_id: Mapped[int] = mapped_column(
        BIGINT_PK,
        ForeignKey("prediction_history.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    request_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("prediction_requests.request_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    customer_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    model_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    predicted_probability: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_churn: Mapped[bool] = mapped_column(Boolean, nullable=False)
    decision_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    actual_churn: Mapped[bool] = mapped_column(Boolean, nullable=False)
    predicted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )


@dataclass(frozen=True)
class SavedPrediction:
    """Identifiers and normalized rows for a persisted prediction request."""

    request_id: str
    timestamp: datetime
    records: pd.DataFrame


def classify_risk(probability: float) -> str:
    """Return the risk band for a churn probability.

    Bands are aligned with the fixed 0.50 decision threshold: probabilities at
    or above 0.50 are flagged as high or critical risk, while values below 0.25
    are considered low risk. The bands are a presentation aid and do not change
    the model's binary prediction.
    """
    if isinstance(probability, bool) or not isinstance(probability, (int, float, np.number)):
        raise TypeError("probability must be a numeric value.")
    value = float(probability)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("probability must be between 0 and 1.")
    if value < 0.25:
        return "Low"
    if value < 0.50:
        return "Moderate"
    if value < 0.75:
        return "High"
    return "Critical"


def add_risk_columns(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return predictions with a ``risk_category`` column."""
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("predictions must be a pandas DataFrame.")
    if CHURN_PROBABILITY_COLUMN not in predictions.columns:
        raise ValueError(f"predictions must include {CHURN_PROBABILITY_COLUMN!r}.")
    result = predictions.copy()
    result[CHURN_PROBABILITY_COLUMN] = pd.to_numeric(
        result[CHURN_PROBABILITY_COLUMN], errors="coerce"
    )
    if result[CHURN_PROBABILITY_COLUMN].isna().any():
        raise ValueError("predictions contain non-numeric churn probabilities.")
    result["risk_category"] = result[CHURN_PROBABILITY_COLUMN].map(classify_risk)
    return result


def _history_details(customer_details: pd.DataFrame | None, row_count: int) -> pd.DataFrame:
    """Map raw customer detail columns to compact history columns."""
    details = pd.DataFrame(index=pd.RangeIndex(row_count))
    for target_column in DETAIL_COLUMNS.values():
        details[target_column] = pd.NA
    if customer_details is None:
        return details
    if not isinstance(customer_details, pd.DataFrame):
        raise TypeError("customer_details must be a pandas DataFrame when provided.")
    if len(customer_details) != row_count:
        raise ValueError("customer_details must have the same number of rows as predictions.")
    for source_column, target_column in DETAIL_COLUMNS.items():
        if source_column in customer_details.columns:
            details[target_column] = customer_details[source_column].to_numpy()
    return details


def _normalize_timestamp(timestamp: datetime | pd.Timestamp | str | None) -> datetime:
    """Normalize a timestamp to a timezone-aware UTC datetime."""
    if timestamp is None:
        return datetime.now(UTC)
    try:
        parsed = pd.Timestamp(timestamp)
    except (TypeError, ValueError) as exc:
        raise ValueError("timestamp must be a valid datetime value.") from exc
    if pd.isna(parsed):
        raise ValueError("timestamp must be a valid datetime value.")
    parsed = parsed.tz_localize("UTC") if parsed.tzinfo is None else parsed.tz_convert("UTC")
    return parsed.to_pydatetime()


def _normalize_uuid(value: str | uuid.UUID | None) -> uuid.UUID:
    if value is None:
        return uuid.uuid4()
    try:
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value).strip())
    except (ValueError, AttributeError) as exc:
        raise ValueError("request_id must be a valid UUID.") from exc


def build_history_records(
    predictions: pd.DataFrame,
    source: str,
    customer_details: pd.DataFrame | None = None,
    decision_threshold: float = DEFAULT_DECISION_THRESHOLD,
    *,
    request_id: str | uuid.UUID | None = None,
    timestamp: datetime | pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Build normalized history rows from prediction results.

    ``predictions`` must contain ``churn_probability`` and ``churn_label``. A
    ``customerID`` column is preserved when present; otherwise stable row-based
    identifiers are generated so every history row remains traceable.
    """
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("predictions must be a pandas DataFrame.")
    if predictions.empty:
        raise ValueError("predictions must contain at least one row.")
    if CHURN_PROBABILITY_COLUMN not in predictions.columns:
        raise ValueError(f"predictions must include {CHURN_PROBABILITY_COLUMN!r}.")
    if CHURN_LABEL_COLUMN not in predictions.columns:
        raise ValueError(f"predictions must include {CHURN_LABEL_COLUMN!r}.")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a non-empty string.")
    if isinstance(decision_threshold, bool) or not isinstance(
        decision_threshold, (int, float, np.number)
    ):
        raise TypeError("decision_threshold must be a numeric value.")
    threshold = float(decision_threshold)
    if not 0.0 < threshold < 1.0:
        raise ValueError("decision_threshold must be strictly between 0 and 1.")

    row_count = len(predictions)
    if ID_COLUMN in predictions.columns:
        identifiers = [
            str(value).strip() if not pd.isna(value) and str(value).strip() else f"row-{index + 1}"
            for index, value in enumerate(predictions[ID_COLUMN].tolist())
        ]
    else:
        identifiers = [f"row-{index + 1}" for index in range(row_count)]

    probabilities = pd.to_numeric(predictions[CHURN_PROBABILITY_COLUMN], errors="coerce")
    if probabilities.isna().any():
        raise ValueError("predictions contain non-numeric churn probabilities.")
    labels = predictions[CHURN_LABEL_COLUMN].astype(str)
    if not labels.isin(["Yes", "No"]).all():
        raise ValueError("churn_label values must be 'Yes' or 'No'.")

    details = _history_details(customer_details, row_count)
    request_uuid = _normalize_uuid(request_id)
    created_at = _normalize_timestamp(timestamp)
    records = pd.DataFrame(
        {
            "request_id": str(request_uuid),
            "timestamp": [created_at] * row_count,
            "customerID": identifiers,
            "source": source.strip(),
            "churn_probability": probabilities.to_numpy(),
            "churn_prediction": labels.eq("Yes").to_numpy(),
            "risk_category": probabilities.map(classify_risk).to_numpy(),
            "churn_label": labels.to_numpy(),
            "decision_threshold": threshold,
        }
    )
    records = pd.concat([records, details], axis=1)
    records["timestamp"] = pd.to_datetime(records["timestamp"], utc=True)
    return records.loc[:, list(HISTORY_COLUMNS)]


def resolve_database_url(database_url: str | None = None) -> str:
    """Resolve and normalize the configured SQLAlchemy database URL.

    Defaults to ``DATABASE_URL`` from the environment, falling back to the local
    PostgreSQL development URL. Bare ``postgres://`` and ``postgresql://`` URLs
    are upgraded to the psycopg 3 driver.
    """
    raw = (
        database_url
        if database_url is not None
        else os.environ.get(DATABASE_URL_ENV_VAR, DEFAULT_DATABASE_URL)
    )
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(
            f"DATABASE_URL must be a non-empty SQLAlchemy connection string ({DATABASE_URL_ENV_VAR})."
        )
    url = raw.strip()
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://") :]
    try:
        parsed = make_url(url)
    except Exception as exc:  # SQLAlchemy raises ArgumentError and others
        raise ValueError("DATABASE_URL is not a valid SQLAlchemy connection URL.") from exc
    backend = parsed.get_backend_name()
    if backend not in {"postgresql", "sqlite"}:
        raise ValueError("DATABASE_URL must target PostgreSQL (SQLite is accepted only for tests).")
    return url


def create_database_engine(database_url: str | None = None, *, echo: bool = False) -> Engine:
    """Create a SQLAlchemy engine for the configured prediction database."""
    url = resolve_database_url(database_url)
    parsed = make_url(url)
    options: dict[str, Any] = {"echo": echo, "pool_pre_ping": True}
    backend = parsed.get_backend_name()
    if backend == "sqlite":
        options["connect_args"] = {"check_same_thread": False}
    elif backend == "postgresql":
        options["connect_args"] = {"connect_timeout": 5}
        options.update({"pool_size": 5, "max_overflow": 10, "pool_recycle": 1800})
    return create_engine(url, **options)


def _safe_json_value(value: Any) -> Any:
    """Convert pandas/numpy values into JSON-serializable Python primitives."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        return numeric if np.isfinite(numeric) else None
    if isinstance(value, (datetime, pd.Timestamp)):
        if pd.isna(value):
            return None
        parsed = pd.Timestamp(value)
        parsed = parsed.tz_localize("UTC") if parsed.tzinfo is None else parsed.tz_convert("UTC")
        return parsed.isoformat()
    if isinstance(value, dict):
        return {str(key): _safe_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json_value(item) for item in value]
    if isinstance(value, pd.DataFrame):
        return _json_safe_records(value)
    return value


def _json_safe_records(
    frame: pd.DataFrame | None,
    columns: Sequence[str] | None = None,
) -> list[dict[str, Any]] | None:
    if frame is None:
        return None
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("customer_details must be a pandas DataFrame when provided.")
    selected = frame
    if columns is not None:
        selected = frame.loc[:, [column for column in columns if column in frame.columns]]
    try:
        return json.loads(selected.to_json(orient="records", date_format="iso"))
    except (TypeError, ValueError) as exc:
        raise ValueError("customer_details could not be serialized to JSON.") from exc


def _optional_str(value: Any) -> str | None:
    if value is None or pd.isna(value) or not str(value).strip():
        return None
    return str(value)


def _optional_int(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(value)


def _optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


class PredictionStore:
    """SQLAlchemy repository for prediction requests and customer history."""

    def __init__(
        self,
        database_url: str | None = None,
        *,
        engine: Engine | None = None,
        create_tables: bool = True,
    ) -> None:
        if engine is not None:
            self.engine = engine
            self.database_url = resolve_database_url(
                database_url
                if database_url is not None
                else engine.url.render_as_string(hide_password=False)
            )
        else:
            self.database_url = resolve_database_url(database_url)
            self.engine = create_database_engine(self.database_url)
        if create_tables:
            try:
                Base.metadata.create_all(self.engine)
            except SQLAlchemyError as exc:
                self.engine.dispose()
                logger.error(
                    "Could not initialize prediction database (%s).",
                    exc.__class__.__name__,
                )
                raise PredictionStoreError(
                    "Could not connect to or initialize the prediction database. "
                    "Check DATABASE_URL and that PostgreSQL is running."
                ) from exc

    @property
    def backend(self) -> str:
        """Return the SQLAlchemy backend name, such as ``postgresql`` or ``sqlite``."""
        return make_url(self.database_url).get_backend_name()

    @property
    def display_url(self) -> str:
        """Return a connection string with any password masked."""
        return make_url(self.database_url).render_as_string(hide_password=True)

    def ping(self) -> bool:
        """Return True when the database accepts a simple query."""
        try:
            with self.engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return True
        except SQLAlchemyError:
            return False

    def save_predictions(
        self,
        predictions: pd.DataFrame,
        *,
        source: str,
        customer_details: pd.DataFrame | None = None,
        decision_threshold: float = DEFAULT_DECISION_THRESHOLD,
        mode: str = "single",
        endpoint: str | None = None,
        model_name: str | None = None,
        request_payload: Any | None = None,
        request_id: str | uuid.UUID | None = None,
        timestamp: datetime | pd.Timestamp | str | None = None,
    ) -> SavedPrediction:
        """Persist one prediction request and all of its customer history rows."""
        if not isinstance(mode, str) or not mode.strip():
            raise ValueError("mode must be a non-empty string.")
        request_uuid = _normalize_uuid(request_id)
        created_at = _normalize_timestamp(timestamp)
        records = build_history_records(
            predictions,
            source=source,
            customer_details=customer_details,
            decision_threshold=decision_threshold,
            request_id=request_uuid,
            timestamp=created_at,
        )
        feature_records = _json_safe_records(
            customer_details,
            columns=[ID_COLUMN, *FEATURE_COLUMNS],
        )
        if feature_records is None:
            feature_records = [{} for _ in range(len(records))]
        if len(feature_records) != len(records):
            raise ValueError("customer_details must have the same number of rows as predictions.")
        payload = (
            _safe_json_value(request_payload)
            if request_payload is not None
            else _json_safe_records(customer_details)
        )
        request_row = PredictionRequest(
            request_id=request_uuid,
            created_at=created_at,
            source=source.strip(),
            mode=mode.strip(),
            endpoint=_optional_str(endpoint),
            model_name=_optional_str(model_name),
            decision_threshold=float(decision_threshold),
            record_count=len(records),
            request_payload=payload,
        )
        history_rows = [
            PredictionHistory(
                request_id=request_uuid,
                created_at=created_at,
                customer_id=str(record["customerID"]),
                source=source.strip(),
                churn_probability=float(record["churn_probability"]),
                churn_prediction=bool(record["churn_prediction"]),
                churn_label=str(record["churn_label"]),
                risk_category=str(record["risk_category"]),
                decision_threshold=float(record["decision_threshold"]),
                contract=_optional_str(record["contract"]),
                tenure=_optional_int(record["tenure"]),
                monthly_charges=_optional_float(record["monthly_charges"]),
                total_charges=_optional_float(record["total_charges"]),
                customer_features=feature_records[index] or {},
            )
            for index, (_, record) in enumerate(records.iterrows())
        ]
        try:
            with Session(self.engine) as session:
                session.add(request_row)
                session.add_all(history_rows)
                session.commit()
        except SQLAlchemyError as exc:
            logger.exception("Could not persist prediction request %s.", request_uuid)
            raise PredictionStoreError(
                "Could not save prediction history to the prediction database."
            ) from exc
        return SavedPrediction(
            request_id=str(request_uuid),
            timestamp=created_at,
            records=records,
        )

    def load_history(self) -> pd.DataFrame:
        """Load all stored customer prediction history rows."""
        try:
            with Session(self.engine) as session:
                rows = session.scalars(
                    select(PredictionHistory).order_by(
                        PredictionHistory.created_at.asc(), PredictionHistory.id.asc()
                    )
                ).all()
        except SQLAlchemyError as exc:
            logger.exception("Could not load prediction history.")
            raise PredictionStoreError(
                "Could not load prediction history from the prediction database."
            ) from exc
        if not rows:
            return pd.DataFrame(columns=list(HISTORY_COLUMNS))
        data = [
            {
                "request_id": str(row.request_id),
                "timestamp": row.created_at,
                "customerID": row.customer_id,
                "source": row.source,
                "churn_probability": row.churn_probability,
                "churn_prediction": row.churn_prediction,
                "risk_category": row.risk_category,
                "churn_label": row.churn_label,
                "decision_threshold": row.decision_threshold,
                "contract": row.contract,
                "tenure": row.tenure,
                "monthly_charges": row.monthly_charges,
                "total_charges": row.total_charges,
            }
            for row in rows
        ]
        history = pd.DataFrame(data)
        history = history.loc[:, list(HISTORY_COLUMNS)]
        history["timestamp"] = pd.to_datetime(history["timestamp"], utc=True, errors="coerce")
        history["churn_probability"] = pd.to_numeric(history["churn_probability"], errors="coerce")
        history["decision_threshold"] = pd.to_numeric(
            history["decision_threshold"], errors="coerce"
        )
        history["tenure"] = pd.to_numeric(history["tenure"], errors="coerce")
        history["monthly_charges"] = pd.to_numeric(history["monthly_charges"], errors="coerce")
        history["total_charges"] = pd.to_numeric(history["total_charges"], errors="coerce")
        history["churn_prediction"] = history["churn_prediction"].astype(bool)
        for column in (
            "request_id",
            "customerID",
            "source",
            "risk_category",
            "churn_label",
            "contract",
        ):
            history[column] = history[column].astype("string")
        return history

    def load_requests(self) -> pd.DataFrame:
        """Load stored request metadata, including serialized request payloads."""
        try:
            with Session(self.engine) as session:
                rows = session.scalars(
                    select(PredictionRequest).order_by(
                        PredictionRequest.created_at.asc(), PredictionRequest.request_id.asc()
                    )
                ).all()
        except SQLAlchemyError as exc:
            logger.exception("Could not load prediction requests.")
            raise PredictionStoreError(
                "Could not load prediction requests from the prediction database."
            ) from exc
        if not rows:
            return pd.DataFrame(columns=list(REQUEST_COLUMNS))
        data = [
            {
                "request_id": str(row.request_id),
                "timestamp": row.created_at,
                "source": row.source,
                "mode": row.mode,
                "endpoint": row.endpoint,
                "model_name": row.model_name,
                "decision_threshold": row.decision_threshold,
                "record_count": row.record_count,
                "request_payload": row.request_payload,
            }
            for row in rows
        ]
        requests = pd.DataFrame(data).loc[:, list(REQUEST_COLUMNS)]
        requests["timestamp"] = pd.to_datetime(requests["timestamp"], utc=True, errors="coerce")
        requests["request_id"] = requests["request_id"].astype("string")
        requests["source"] = requests["source"].astype("string")
        requests["mode"] = requests["mode"].astype("string")
        return requests

    def load_recent_features(self, limit: int = 500) -> pd.DataFrame:
        """Load the most recent stored customer feature rows for drift checks."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer.")
        try:
            with Session(self.engine) as session:
                rows = session.scalars(
                    select(PredictionHistory)
                    .order_by(PredictionHistory.created_at.desc(), PredictionHistory.id.desc())
                    .limit(limit)
                ).all()
        except SQLAlchemyError as exc:
            logger.exception("Could not load recent customer features.")
            raise PredictionStoreError(
                "Could not load recent customer features from the prediction database."
            ) from exc
        records = [
            row.customer_features
            for row in reversed(rows)
            if isinstance(row.customer_features, Mapping)
        ]
        if not records:
            return pd.DataFrame(columns=list(FEATURE_COLUMNS))
        return pd.DataFrame(records).reindex(columns=list(FEATURE_COLUMNS))

    def record_outcomes(self, outcomes: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
        """Match observed churn labels to stored predictions and persist them.

        Each outcome must provide ``customerID`` and ``actual_churn`` and may
        provide ``request_id`` to disambiguate a specific scoring request and an
        ``observed_at`` timestamp. Without ``request_id`` the latest stored
        prediction for that ``customerID`` is used. Re-recording an outcome for
        the same prediction row updates its label rather than duplicating it.
        """
        if isinstance(outcomes, (str, bytes)) or not isinstance(outcomes, Sequence):
            raise TypeError("outcomes must be a sequence of mappings.")
        if not outcomes:
            raise ValueError("outcomes must contain at least one item.")
        default_observed_at = datetime.now(UTC)
        normalized: list[dict[str, Any]] = []
        allowed_keys = {"customerID", "actual_churn", "request_id", "observed_at"}
        for index, item in enumerate(outcomes):
            if not isinstance(item, Mapping):
                raise TypeError(f"outcomes[{index}] must be a mapping.")
            unexpected = sorted(set(item) - allowed_keys)
            if unexpected:
                raise ValueError(f"outcomes[{index}] has unexpected fields: {unexpected}.")
            customer_id = item.get("customerID")
            if not isinstance(customer_id, str) or not customer_id.strip():
                raise ValueError(f"outcomes[{index}].customerID must be a non-empty string.")
            actual_churn = item.get("actual_churn")
            if not isinstance(actual_churn, (bool, np.bool_)):
                raise TypeError(f"outcomes[{index}].actual_churn must be a boolean.")
            raw_request_id = item.get("request_id")
            request_uuid = _normalize_uuid(raw_request_id) if raw_request_id is not None else None
            raw_observed_at = item.get("observed_at")
            observed_at = (
                default_observed_at
                if raw_observed_at is None
                else _normalize_timestamp(raw_observed_at)
            )
            normalized.append(
                {
                    "customerID": customer_id.strip(),
                    "actual_churn": bool(actual_churn),
                    "request_id": request_uuid,
                    "observed_at": observed_at,
                }
            )

        seen_keys: set[tuple[str, uuid.UUID | None]] = set()
        for entry in normalized:
            key = (entry["customerID"], entry["request_id"])
            if key in seen_keys:
                raise ValueError(f"Duplicate outcome entries for customer {entry['customerID']!r}.")
            seen_keys.add(key)

        try:
            with Session(self.engine) as session:
                missing: list[str] = []
                matched: dict[int, tuple[dict[str, Any], PredictionHistory]] = {}
                customer_ids = sorted({entry["customerID"] for entry in normalized})
                history_rows = session.scalars(
                    select(PredictionHistory)
                    .where(PredictionHistory.customer_id.in_(customer_ids))
                    .order_by(PredictionHistory.created_at.desc(), PredictionHistory.id.desc())
                ).all()
                histories_by_customer: dict[str, list[PredictionHistory]] = {}
                for row in history_rows:
                    histories_by_customer.setdefault(row.customer_id, []).append(row)
                for entry in normalized:
                    candidates = [
                        candidate
                        for candidate in histories_by_customer.get(entry["customerID"], [])
                        if entry["request_id"] is None
                        or candidate.request_id == entry["request_id"]
                    ]
                    history = candidates[0] if candidates else None
                    if history is None:
                        reference = (
                            f" request {entry['request_id']}"
                            if entry["request_id"] is not None
                            else " (latest prediction)"
                        )
                        missing.append(f"{entry['customerID']}{reference}")
                    elif history.id in matched:
                        raise ValueError(
                            f"Duplicate outcome entries match the same prediction for "
                            f"customer {entry['customerID']!r}."
                        )
                    else:
                        matched[history.id] = (entry, history)
                if missing:
                    preview = ", ".join(missing[:5])
                    suffix = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
                    raise OutcomeLookupError(f"No stored prediction found for: {preview}{suffix}.")

                request_ids = {history.request_id for _, history in matched.values()}
                request_rows = (
                    session.scalars(
                        select(PredictionRequest).where(
                            PredictionRequest.request_id.in_(list(request_ids))
                        )
                    ).all()
                    if request_ids
                    else []
                )
                model_names = {row.request_id: row.model_name for row in request_rows}
                existing_rows = session.scalars(
                    select(PredictionOutcome).where(
                        PredictionOutcome.history_id.in_(list(matched.keys()))
                    )
                ).all()
                existing_by_history = {row.history_id: row for row in existing_rows}
                outcome_rows: dict[int, PredictionOutcome] = {}
                for history_id, (entry, history) in matched.items():
                    outcome = existing_by_history.get(history_id)
                    if outcome is None:
                        outcome = PredictionOutcome(
                            history_id=history.id,
                            request_id=history.request_id,
                            customer_id=history.customer_id,
                            model_name=model_names.get(history.request_id),
                            predicted_probability=float(history.churn_probability),
                            predicted_churn=bool(history.churn_prediction),
                            decision_threshold=float(history.decision_threshold),
                            actual_churn=bool(entry["actual_churn"]),
                            predicted_at=history.created_at,
                            observed_at=entry["observed_at"],
                        )
                        session.add(outcome)
                    else:
                        outcome.actual_churn = bool(entry["actual_churn"])
                        outcome.observed_at = entry["observed_at"]
                    outcome_rows[history_id] = outcome
                session.commit()

                data = []
                for history_id, (entry, history) in matched.items():
                    outcome = outcome_rows[history_id]
                    data.append(
                        {
                            "outcome_id": outcome.id,
                            "history_id": history_id,
                            "request_id": str(history.request_id),
                            "customerID": history.customer_id,
                            "model_name": model_names.get(history.request_id),
                            "predicted_probability": float(history.churn_probability),
                            "predicted_churn": bool(history.churn_prediction),
                            "decision_threshold": float(history.decision_threshold),
                            "actual_churn": bool(entry["actual_churn"]),
                            "predicted_at": history.created_at,
                            "observed_at": entry["observed_at"],
                        }
                    )
        except OutcomeLookupError:
            raise
        except SQLAlchemyError as exc:
            logger.exception("Could not record prediction outcomes.")
            raise PredictionStoreError(
                "Could not record prediction outcomes in the prediction database."
            ) from exc
        saved = pd.DataFrame(data, columns=list(OUTCOME_COLUMNS))
        for column in ("predicted_at", "observed_at"):
            saved[column] = pd.to_datetime(saved[column], utc=True, errors="coerce")
        return saved

    def load_outcomes(self) -> pd.DataFrame:
        """Load persisted prediction outcomes for model performance monitoring."""
        try:
            with Session(self.engine) as session:
                rows = session.scalars(
                    select(PredictionOutcome).order_by(
                        PredictionOutcome.observed_at.asc(), PredictionOutcome.id.asc()
                    )
                ).all()
        except SQLAlchemyError as exc:
            logger.exception("Could not load prediction outcomes.")
            raise PredictionStoreError(
                "Could not load prediction outcomes from the prediction database."
            ) from exc
        if not rows:
            return pd.DataFrame(columns=list(OUTCOME_COLUMNS))
        data = [
            {
                "outcome_id": row.id,
                "history_id": row.history_id,
                "request_id": str(row.request_id),
                "customerID": row.customer_id,
                "model_name": row.model_name,
                "predicted_probability": row.predicted_probability,
                "predicted_churn": row.predicted_churn,
                "decision_threshold": row.decision_threshold,
                "actual_churn": row.actual_churn,
                "predicted_at": row.predicted_at,
                "observed_at": row.observed_at,
            }
            for row in rows
        ]
        outcomes = pd.DataFrame(data).loc[:, list(OUTCOME_COLUMNS)]
        for column in ("predicted_at", "observed_at"):
            outcomes[column] = pd.to_datetime(outcomes[column], utc=True, errors="coerce")
        outcomes["predicted_probability"] = pd.to_numeric(
            outcomes["predicted_probability"], errors="coerce"
        )
        outcomes["decision_threshold"] = pd.to_numeric(
            outcomes["decision_threshold"], errors="coerce"
        )
        outcomes["predicted_churn"] = outcomes["predicted_churn"].astype(bool)
        outcomes["actual_churn"] = outcomes["actual_churn"].astype(bool)
        for column in ("request_id", "customerID", "model_name"):
            outcomes[column] = outcomes[column].astype("string")
        return outcomes

    def clear_history(self) -> int:
        """Delete all outcomes, history rows, and parent request records."""
        try:
            with Session(self.engine) as session:
                session.execute(delete(PredictionOutcome))
                deleted = session.execute(delete(PredictionHistory)).rowcount or 0
                session.execute(delete(PredictionRequest))
                session.commit()
        except SQLAlchemyError as exc:
            logger.exception("Could not clear prediction history.")
            raise PredictionStoreError(
                "Could not clear prediction history from the prediction database."
            ) from exc
        return int(deleted)

    def close(self) -> None:
        """Dispose the underlying engine connection pool."""
        self.engine.dispose()
