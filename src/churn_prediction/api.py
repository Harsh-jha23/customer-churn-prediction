"""FastAPI backend for churn prediction, batch scoring, and health checks."""

from __future__ import annotations

import logging
import os
import secrets
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

import pandas as pd
from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.pipeline import Pipeline
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import (
    API_KEY_ENV_VAR,
    DEFAULT_DECISION_THRESHOLD,
    DEFAULT_MODEL_PATH,
    ID_COLUMN,
    MODEL_PATH_ENV_VAR,
)
from .logging_config import configure_logging, log_event
from .monitoring import MonitoringService
from .predict import (
    CHURN_LABEL_COLUMN,
    CHURN_PREDICTION_COLUMN,
    CHURN_PROBABILITY_COLUMN,
    PredictionError,
    load_model,
    predict_churn,
)
from .storage import OutcomeLookupError, PredictionStore, PredictionStoreError

logger = logging.getLogger(__name__)

MAX_BATCH_SIZE = 1000
PREDICTION_ENDPOINTS = frozenset({"/predict", "/predict/batch"})
PROTECTED_PATH_PREFIXES = ("/predict/", "/monitoring/")
PROTECTED_PATHS = frozenset({"/predict", "/metrics", "/monitoring"})

GenderValue = Literal["Female", "Male"]
YesNoValue = Literal["Yes", "No"]
MultipleLinesValue = Literal["No", "Yes", "No phone service"]
InternetServiceValue = Literal["DSL", "Fiber optic", "No"]
InternetAddOnValue = Literal["No", "Yes", "No internet service"]
ContractValue = Literal["Month-to-month", "One year", "Two year"]
PaymentMethodValue = Literal[
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]


class CustomerFeatures(BaseModel):
    """Validated raw customer features accepted by the prediction endpoints."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )

    customerID: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Optional customer identifier preserved in the response.",
    )
    gender: GenderValue = Field(description="Customer gender.")
    SeniorCitizen: Annotated[int, Field(ge=0, le=1, description="1 if senior, else 0.")]
    Partner: YesNoValue = Field(description="Whether the customer has a partner.")
    Dependents: YesNoValue = Field(description="Whether the customer has dependents.")
    tenure: Annotated[int, Field(ge=0, le=120, description="Months with the company.")]
    PhoneService: YesNoValue = Field(description="Whether the customer has phone service.")
    MultipleLines: MultipleLinesValue = Field(description="Multiple phone lines status.")
    InternetService: InternetServiceValue = Field(description="Internet service type.")
    OnlineSecurity: InternetAddOnValue = Field(description="Online security add-on status.")
    OnlineBackup: InternetAddOnValue = Field(description="Online backup add-on status.")
    DeviceProtection: InternetAddOnValue = Field(description="Device protection add-on status.")
    TechSupport: InternetAddOnValue = Field(description="Tech support add-on status.")
    StreamingTV: InternetAddOnValue = Field(description="Streaming TV add-on status.")
    StreamingMovies: InternetAddOnValue = Field(description="Streaming movies add-on status.")
    Contract: ContractValue = Field(description="Contract term.")
    PaperlessBilling: YesNoValue = Field(description="Whether billing is paperless.")
    PaymentMethod: PaymentMethodValue = Field(description="Payment method.")
    MonthlyCharges: Annotated[float, Field(ge=0, le=1000)] = Field(
        description="Current monthly charges."
    )
    TotalCharges: Annotated[float, Field(ge=0, le=1_000_000)] = Field(
        description="Total charges billed to the customer."
    )


class BatchPredictionRequest(BaseModel):
    """Request body for scoring a batch of customers."""

    model_config = ConfigDict(extra="forbid")

    customers: list[CustomerFeatures] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        description=f"One to {MAX_BATCH_SIZE} customer records.",
    )


class PredictionResponse(BaseModel):
    """Churn prediction for a single customer."""

    customerID: str | None = None
    churn_probability: float = Field(ge=0, le=1)
    churn_prediction: bool
    churn_label: Literal["Yes", "No"]
    decision_threshold: float


class BatchPredictionResponse(BaseModel):
    """Churn predictions for a batch of customers, in request order."""

    count: int
    predictions: list[PredictionResponse]
    decision_threshold: float


class HealthResponse(BaseModel):
    """Liveness information for the service and loaded model."""

    status: Literal["healthy", "unhealthy"]
    model_loaded: bool
    model_type: str | None
    model_error: str | None
    prediction_store_available: bool
    decision_threshold: float


class ReadinessResponse(BaseModel):
    """Readiness information for serving predictions with persistence."""

    status: Literal["ready", "not_ready"]
    model_loaded: bool
    prediction_store_available: bool
    decision_threshold: float


class ValidationIssue(BaseModel):
    """A single request validation issue."""

    field: str
    message: str
    type: str


class ErrorResponse(BaseModel):
    """Structured error payload returned by all API error handlers."""

    error: str
    detail: str
    errors: list[ValidationIssue] | None = None


class OutcomeInput(BaseModel):
    """Observed churn outcome matched to a stored prediction."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    customerID: str = Field(
        min_length=1,
        max_length=128,
        description="Customer identifier from the original scoring request.",
    )
    actual_churn: bool = Field(strict=True, description="Observed churn label: true for churned.")
    request_id: UUID | None = Field(
        default=None,
        description="Optional X-Request-ID/request UUID to disambiguate the prediction.",
    )
    observed_at: datetime | None = Field(
        default=None,
        description="Optional ISO-8601 time the outcome was observed (defaults to now UTC).",
    )


class OutcomeRequest(BaseModel):
    """Request body for recording observed churn labels."""

    model_config = ConfigDict(extra="forbid")

    outcomes: list[OutcomeInput] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        description=f"One to {MAX_BATCH_SIZE} observed outcomes.",
    )

    @model_validator(mode="after")
    def reject_duplicate_outcomes(self) -> OutcomeRequest:
        """Reject repeated (customerID, request_id) entries in one batch."""
        seen: set[tuple[str, UUID | None]] = set()
        for outcome in self.outcomes:
            key = (outcome.customerID, outcome.request_id)
            if key in seen:
                raise ValueError(
                    "Duplicate outcomes for the same customer and request_id are not allowed."
                )
            seen.add(key)
        return self


class OutcomeResponse(BaseModel):
    """Confirmation of recorded outcome labels."""

    recorded: int = Field(ge=1)


class APIError(Exception):
    """Application error mapped to a structured JSON response."""

    def __init__(self, status_code: int, error: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.error = error
        self.detail = detail


def _error_payload(
    error: str,
    detail: str,
    errors: list[dict[str, str]] | None = None,
) -> dict[str, object]:
    payload = ErrorResponse(
        error=error,
        detail=detail,
        errors=[ValidationIssue(**issue) for issue in errors] if errors else None,
    )
    return payload.model_dump(exclude_none=True)


def _describe_model(model: object) -> str:
    """Return a readable model type such as ``Pipeline(XGBClassifier)``."""
    if isinstance(model, Pipeline):
        estimator = model.named_steps.get("model")
        if estimator is not None:
            return f"Pipeline({type(estimator).__name__})"
    return type(model).__name__


def _resolve_api_key(api_key: str | None = None) -> str | None:
    """Resolve an optional API key from an argument or ``CHURN_API_KEY``."""
    raw = api_key if api_key is not None else os.environ.get(API_KEY_ENV_VAR)
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise TypeError("CHURN_API_KEY must be a string.")
    stripped = raw.strip()
    return stripped or None


def _path_requires_api_key(path: str) -> bool:
    """Return True for scoring, monitoring, and metrics endpoints."""
    normalized = "/" + path.strip("/")
    return normalized in PROTECTED_PATHS or normalized.startswith(PROTECTED_PATH_PREFIXES)


def _provided_api_key(request: Request) -> str | None:
    """Extract an API key from ``X-API-Key`` or ``Authorization: Bearer``."""
    header_key = request.headers.get("X-API-Key")
    if header_key is not None and header_key.strip():
        return header_key.strip()
    authorization = request.headers.get("Authorization", "")
    scheme, _, credentials = authorization.partition(" ")
    if scheme.lower() == "bearer" and credentials.strip():
        return credentials.strip()
    return None


def _api_key_matches(provided: str | None, expected: str) -> bool:
    if not provided:
        return False
    return secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _safe_model_error(exc: Exception) -> str:
    """Return a non-sensitive client-facing model loading error."""
    if isinstance(exc, FileNotFoundError):
        return "Model artifact not found."
    if isinstance(exc, TypeError):
        return "Model artifact is invalid or does not implement predict_proba()."
    if isinstance(exc, ValueError):
        return "Model artifact has invalid classes; expected [0, 1]."
    return "Model artifact could not be loaded."


def _response_headers(request: Request, headers: Mapping[str, str] | None = None) -> dict[str, str]:
    """Attach the resolved request ID to an error response."""
    merged = dict(headers or {})
    request_id = getattr(request.state, "request_id", None)
    if request_id:
        merged["X-Request-ID"] = str(request_id)
    return merged


def _get_loaded_model(request: Request) -> object:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise APIError(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "model_unavailable",
            "Prediction model is not loaded. Train the model or configure CHURN_MODEL_PATH.",
        )
    return model


def _run_prediction(model: object, customers: pd.DataFrame) -> pd.DataFrame:
    try:
        return predict_churn(model, customers, threshold=DEFAULT_DECISION_THRESHOLD)
    except (PredictionError, TypeError, ValueError) as exc:
        log_event(
            logger,
            logging.ERROR,
            "prediction_inference_error",
            "Churn prediction failed.",
            error_type=type(exc).__name__,
            exc_info=True,
        )
        raise APIError(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "prediction_failed",
            "The model could not generate valid predictions for this request.",
        ) from exc


def _get_prediction_store(request: Request) -> PredictionStore | None:
    return getattr(request.app.state, "prediction_store", None)


def _get_monitoring(request: Request) -> MonitoringService:
    monitoring = getattr(request.app.state, "monitoring", None)
    if monitoring is None:
        monitoring = MonitoringService()
        request.app.state.monitoring = monitoring
    return monitoring


def _resolve_request_id(header_value: str | None) -> str:
    """Accept a valid client-supplied UUID or generate a new request ID."""
    if isinstance(header_value, str) and header_value.strip():
        try:
            return str(UUID(header_value.strip()))
        except ValueError:
            pass
    return str(uuid.uuid4())


def _score_with_monitoring(
    request: Request,
    *,
    frame: pd.DataFrame,
    endpoint: str,
    mode: str,
) -> pd.DataFrame:
    monitoring = _get_monitoring(request)
    request_id = getattr(request.state, "request_id", None)
    started = time.perf_counter()
    try:
        model = _get_loaded_model(request)
        predictions = _run_prediction(model, frame)
    except APIError as exc:
        monitoring.record_error(endpoint=endpoint, error_type=exc.error)
        log_event(
            logger,
            logging.WARNING,
            "prediction_failed",
            "Prediction request failed.",
            request_id=request_id,
            endpoint=endpoint,
            mode=mode,
            row_count=len(frame),
            error_type=exc.error,
        )
        raise
    latency_seconds = time.perf_counter() - started
    monitoring.record_prediction(
        endpoint=endpoint,
        mode=mode,
        row_count=len(frame),
        latency_seconds=latency_seconds,
        customers=frame,
    )
    log_event(
        logger,
        logging.INFO,
        "prediction_completed",
        "Scored customer records.",
        request_id=request_id,
        endpoint=endpoint,
        mode=mode,
        row_count=len(frame),
        latency_ms=round(latency_seconds * 1000, 3),
        status="ok",
    )
    return predictions


def _persist_predictions(
    request: Request,
    predictions: pd.DataFrame,
    customer_details: pd.DataFrame,
    *,
    source: str,
    mode: str,
    endpoint: str,
) -> None:
    """Best-effort persistence; scoring stays available if the database is down."""
    store = _get_prediction_store(request)
    monitoring = _get_monitoring(request)
    request_id = getattr(request.state, "request_id", None)
    if store is None:
        log_event(
            logger,
            logging.WARNING,
            "prediction_persistence_skipped",
            "Prediction store unavailable; skipping persistence.",
            request_id=request_id,
            endpoint=endpoint,
            reason="store_unavailable",
        )
        return
    model = getattr(request.app.state, "model", None)
    model_name = _describe_model(model) if model is not None else None
    try:
        store.save_predictions(
            predictions,
            source=source,
            customer_details=customer_details,
            decision_threshold=DEFAULT_DECISION_THRESHOLD,
            mode=mode,
            endpoint=endpoint,
            model_name=model_name,
            request_id=request_id,
        )
    except (PredictionStoreError, TypeError, ValueError) as exc:
        monitoring.record_error(endpoint=endpoint, error_type="persistence_error")
        log_event(
            logger,
            logging.ERROR,
            "prediction_persistence_failed",
            "Could not persist predictions.",
            request_id=request_id,
            endpoint=endpoint,
            error_type=type(exc).__name__,
            exc_info=True,
        )


def _to_prediction_response(row: pd.Series) -> PredictionResponse:
    customer_id = row.get(ID_COLUMN)
    if customer_id is not None and pd.isna(customer_id):
        customer_id = None
    return PredictionResponse(
        customerID=None if customer_id is None else str(customer_id),
        churn_probability=float(row[CHURN_PROBABILITY_COLUMN]),
        churn_prediction=bool(row[CHURN_PREDICTION_COLUMN]),
        churn_label=str(row[CHURN_LABEL_COLUMN]),
        decision_threshold=DEFAULT_DECISION_THRESHOLD,
    )


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(APIError)
    async def handle_api_error(request: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(exc.error, exc.detail),
            headers=_response_headers(request),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        issues = [
            {
                "field": ".".join(str(part) for part in error.get("loc", ())),
                "message": str(error.get("msg", "Invalid value.")),
                "type": str(error.get("type", "value_error")),
            }
            for error in exc.errors()
        ]
        endpoint = request.url.path
        if endpoint in PREDICTION_ENDPOINTS:
            _get_monitoring(request).record_error(endpoint=endpoint, error_type="validation_error")
        log_event(
            logger,
            logging.WARNING,
            "request_validation_failed",
            "Request validation failed.",
            request_id=getattr(request.state, "request_id", None),
            endpoint=endpoint,
            issue_count=len(issues),
            error_type="validation_error",
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=_error_payload(
                "validation_error",
                "Request validation failed.",
                errors=issues,
            ),
            headers=_response_headers(request),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "HTTP error."
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload("http_error", detail),
            headers=_response_headers(request, exc.headers),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        endpoint = request.url.path
        if endpoint in PREDICTION_ENDPOINTS:
            _get_monitoring(request).record_error(endpoint=endpoint, error_type="unhandled_error")
        log_event(
            logger,
            logging.ERROR,
            "unhandled_api_error",
            "Unhandled API error.",
            request_id=getattr(request.state, "request_id", None),
            endpoint=endpoint,
            error_type=type(exc).__name__,
            exc_info=True,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload(
                "internal_server_error",
                "An unexpected error occurred.",
            ),
            headers=_response_headers(request),
        )


def create_app(
    model_path: str | Path | None = None,
    prediction_store: PredictionStore | None = None,
    monitoring: MonitoringService | None = None,
    api_key: str | None = None,
) -> FastAPI:
    """Create the FastAPI application and configure model loading.

    The model is loaded during the FastAPI lifespan startup. If loading fails,
    the app still starts in an unhealthy state: ``GET /health`` returns 503 and
    prediction endpoints return a structured 503 error until a valid model is
    supplied and the app is restarted (or ``app.state.model`` is set).

    A PostgreSQL-backed ``PredictionStore`` is initialized at startup unless one
    is injected. If the database is unavailable, the API stays healthy and serves
    predictions without persisting history; persistence failures are logged and
    never discard a successful prediction response.

    Prediction latency, error counters, structured logs, drift snapshots, and
    outcome-based model performance are exposed through ``GET /metrics`` and
    ``GET /monitoring/summary``. Outcome labels are accepted by
    ``POST /monitoring/outcomes`` and persisted in the prediction database.
    """
    configure_logging()
    configured_path = Path(
        model_path
        if model_path is not None
        else os.environ.get(MODEL_PATH_ENV_VAR, str(DEFAULT_MODEL_PATH))
    ).expanduser()
    configured_api_key = _resolve_api_key(api_key)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.model_path = configured_path
        app.state.model = None
        app.state.model_error = None
        app.state.prediction_store = prediction_store
        app.state.prediction_store_error = None
        monitoring_service = monitoring if monitoring is not None else MonitoringService()
        app.state.monitoring = monitoring_service
        owns_store = False
        try:
            app.state.model = load_model(configured_path)
            log_event(
                logger,
                logging.INFO,
                "model_loaded",
                "Loaded churn prediction model.",
                model_path=str(configured_path),
                model_type=_describe_model(app.state.model),
            )
        except Exception as exc:  # noqa: BLE001 - keep health/readiness up on any load error
            app.state.model_error = _safe_model_error(exc)
            log_event(
                logger,
                logging.WARNING,
                "model_load_failed",
                "Could not load churn model.",
                model_path=str(configured_path),
                error_type=type(exc).__name__,
                error=str(exc),
            )
        if prediction_store is None:
            try:
                app.state.prediction_store = PredictionStore()
                owns_store = True
                log_event(
                    logger,
                    logging.INFO,
                    "prediction_store_ready",
                    "Prediction history database initialized.",
                    backend=app.state.prediction_store.backend,
                    database_url=app.state.prediction_store.display_url,
                )
            except (PredictionStoreError, ValueError) as exc:
                app.state.prediction_store_error = str(exc)
                log_event(
                    logger,
                    logging.WARNING,
                    "prediction_store_unavailable",
                    "Prediction history database unavailable.",
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
        if monitoring_service.store is None:
            monitoring_service.attach_store(app.state.prediction_store)
        if configured_api_key is None:
            log_event(
                logger,
                logging.WARNING,
                "api_authentication_disabled",
                "CHURN_API_KEY is not set; scoring and monitoring endpoints are unauthenticated.",
            )
        log_event(
            logger,
            logging.INFO,
            "api_started",
            "Churn prediction API started.",
            model_loaded=app.state.model is not None,
            prediction_store_available=app.state.prediction_store is not None,
            api_authentication_enabled=configured_api_key is not None,
        )
        try:
            yield
        finally:
            log_event(logger, logging.INFO, "api_stopped", "Churn prediction API stopped.")
            app.state.model = None
            if owns_store and app.state.prediction_store is not None:
                app.state.prediction_store.close()
            app.state.prediction_store = None

    app = FastAPI(
        title="Customer Churn Prediction API",
        version="1.0.0",
        description=(
            "Score individual customers or batches with the selected Telco churn "
            "pipeline. Probabilities are uncalibrated and use a fixed 0.5 decision "
            "threshold until calibration and threshold selection are completed."
        ),
        lifespan=lifespan,
    )
    _register_exception_handlers(app)

    @app.middleware("http")
    async def observability_middleware(request: Request, call_next):
        request_id = _resolve_request_id(request.headers.get("X-Request-ID"))
        request.state.request_id = request_id
        started = time.perf_counter()
        status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
        try:
            if (
                configured_api_key is not None
                and _path_requires_api_key(request.url.path)
                and not _api_key_matches(_provided_api_key(request), configured_api_key)
            ):
                status_code = status.HTTP_401_UNAUTHORIZED
                log_event(
                    logger,
                    logging.WARNING,
                    "authentication_failed",
                    "API request rejected due to missing or invalid API key.",
                    request_id=request_id,
                    endpoint=request.url.path,
                    status=status_code,
                )
                return JSONResponse(
                    status_code=status_code,
                    content=_error_payload("unauthorized", "Missing or invalid API key."),
                    headers={
                        "X-Request-ID": request_id,
                        "WWW-Authenticate": "ApiKey",
                    },
                )
            try:
                response = await call_next(request)
            except Exception:
                status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
                raise
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            duration_seconds = time.perf_counter() - started
            route = request.scope.get("route")
            route_path = getattr(route, "path", None) or "unmatched"
            monitoring_service = getattr(request.app.state, "monitoring", None)
            if monitoring_service is not None:
                monitoring_service.record_http_request(
                    method=request.method,
                    path=route_path,
                    status=status_code,
                    duration_seconds=duration_seconds,
                )
            log_event(
                logger,
                logging.INFO if status_code < 400 else logging.WARNING,
                "http_request",
                "HTTP request completed.",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                route=route_path,
                status=status_code,
                duration_ms=round(duration_seconds * 1000, 3),
            )

    @app.get(
        "/health",
        response_model=HealthResponse,
        summary="Liveness check for the API and loaded model",
        responses={503: {"model": HealthResponse}},
    )
    def health_check(request: Request, response: Response) -> HealthResponse:
        model = getattr(request.app.state, "model", None)
        is_loaded = model is not None
        if not is_loaded:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        store = getattr(request.app.state, "prediction_store", None)
        return HealthResponse(
            status="healthy" if is_loaded else "unhealthy",
            model_loaded=is_loaded,
            model_type=_describe_model(model) if is_loaded else None,
            model_error=getattr(request.app.state, "model_error", None),
            prediction_store_available=store is not None,
            decision_threshold=DEFAULT_DECISION_THRESHOLD,
        )

    @app.get(
        "/ready",
        response_model=ReadinessResponse,
        summary="Readiness check for model and prediction-store availability",
        responses={503: {"model": ReadinessResponse}},
    )
    def readiness_check(request: Request, response: Response) -> ReadinessResponse:
        model = getattr(request.app.state, "model", None)
        is_loaded = model is not None
        store = getattr(request.app.state, "prediction_store", None)
        store_available = store is not None and bool(store.ping())
        is_ready = is_loaded and store_available
        if not is_ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadinessResponse(
            status="ready" if is_ready else "not_ready",
            model_loaded=is_loaded,
            prediction_store_available=store_available,
            decision_threshold=DEFAULT_DECISION_THRESHOLD,
        )

    @app.get(
        "/metrics",
        summary="Prometheus metrics for latency, errors, drift, and performance",
        response_class=Response,
        responses={200: {"content": {"text/plain": {}}}},
    )
    def prometheus_metrics(request: Request) -> Response:
        monitoring_service = _get_monitoring(request)
        return Response(
            content=monitoring_service.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get(
        "/monitoring/summary",
        summary="JSON monitoring snapshot for latency, errors, drift, and performance",
    )
    def monitoring_summary(request: Request) -> dict[str, object]:
        return _get_monitoring(request).summary()

    @app.post(
        "/monitoring/outcomes",
        response_model=OutcomeResponse,
        status_code=status.HTTP_201_CREATED,
        summary="Record observed churn outcomes for model performance monitoring",
        responses={
            404: {"model": ErrorResponse, "description": "Prediction not found."},
            422: {"model": ErrorResponse, "description": "Invalid outcome payload."},
            503: {"model": ErrorResponse, "description": "Prediction store unavailable."},
        },
    )
    def record_outcomes(payload: OutcomeRequest, request: Request) -> OutcomeResponse:
        endpoint = "/monitoring/outcomes"
        store = _get_prediction_store(request)
        monitoring_service = _get_monitoring(request)
        request_id = getattr(request.state, "request_id", None)
        if store is None:
            log_event(
                logger,
                logging.WARNING,
                "outcome_recording_failed",
                "Prediction store unavailable; outcomes were not recorded.",
                request_id=request_id,
                endpoint=endpoint,
                error_type="prediction_store_unavailable",
            )
            raise APIError(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "prediction_store_unavailable",
                "Prediction store is unavailable; outcomes cannot be recorded.",
            )
        try:
            saved = store.record_outcomes([outcome.model_dump() for outcome in payload.outcomes])
        except OutcomeLookupError as exc:
            log_event(
                logger,
                logging.WARNING,
                "outcome_match_failed",
                "Observed outcomes did not match stored predictions.",
                request_id=request_id,
                endpoint=endpoint,
                error_type="prediction_not_found",
                outcome_count=len(payload.outcomes),
            )
            raise APIError(
                status.HTTP_404_NOT_FOUND,
                "prediction_not_found",
                str(exc),
            ) from exc
        except (TypeError, ValueError) as exc:
            log_event(
                logger,
                logging.WARNING,
                "outcome_validation_failed",
                "Observed outcomes failed validation.",
                request_id=request_id,
                endpoint=endpoint,
                error_type="validation_error",
                exc_info=True,
            )
            raise APIError(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "validation_error",
                "Outcome validation failed.",
            ) from exc
        except PredictionStoreError as exc:
            log_event(
                logger,
                logging.ERROR,
                "outcome_recording_failed",
                "Could not record prediction outcomes.",
                request_id=request_id,
                endpoint=endpoint,
                error_type="outcome_recording_failed",
                exc_info=True,
            )
            raise APIError(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "outcome_recording_failed",
                "The prediction database is unavailable; outcomes were not recorded.",
            ) from exc
        monitoring_service.record_outcomes(len(saved))
        log_event(
            logger,
            logging.INFO,
            "outcomes_recorded",
            "Recorded observed churn outcomes.",
            request_id=request_id,
            endpoint=endpoint,
            outcome_count=len(saved),
        )
        return OutcomeResponse(recorded=len(saved))

    prediction_responses = {
        422: {"model": ErrorResponse, "description": "Invalid request payload."},
        500: {"model": ErrorResponse, "description": "Model prediction failed."},
        503: {"model": ErrorResponse, "description": "Model is not loaded."},
    }

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        summary="Predict churn for one customer",
        responses=prediction_responses,
    )
    def predict_single(customer: CustomerFeatures, request: Request) -> PredictionResponse:
        frame = pd.DataFrame([customer.model_dump()])
        predictions = _score_with_monitoring(
            request,
            frame=frame,
            endpoint="/predict",
            mode="single",
        )
        _persist_predictions(
            request,
            predictions,
            frame,
            source="API",
            mode="single",
            endpoint="/predict",
        )
        return _to_prediction_response(predictions.iloc[0])

    @app.post(
        "/predict/batch",
        response_model=BatchPredictionResponse,
        summary="Predict churn for a customer batch",
        responses=prediction_responses,
    )
    def predict_batch(payload: BatchPredictionRequest, request: Request) -> BatchPredictionResponse:
        frame = pd.DataFrame([customer.model_dump() for customer in payload.customers])
        predictions = _score_with_monitoring(
            request,
            frame=frame,
            endpoint="/predict/batch",
            mode="batch",
        )
        _persist_predictions(
            request,
            predictions,
            frame,
            source="API",
            mode="batch",
            endpoint="/predict/batch",
        )
        responses = [_to_prediction_response(row) for _, row in predictions.iterrows()]
        return BatchPredictionResponse(
            count=len(responses),
            predictions=responses,
            decision_threshold=DEFAULT_DECISION_THRESHOLD,
        )

    return app


app = create_app()
