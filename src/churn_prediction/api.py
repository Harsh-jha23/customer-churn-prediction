"""FastAPI backend for churn prediction, batch scoring, and health checks."""

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from sklearn.pipeline import Pipeline
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import (
    DEFAULT_DECISION_THRESHOLD,
    DEFAULT_MODEL_PATH,
    ID_COLUMN,
    MODEL_PATH_ENV_VAR,
)
from .predict import (
    CHURN_LABEL_COLUMN,
    CHURN_PREDICTION_COLUMN,
    CHURN_PROBABILITY_COLUMN,
    PredictionError,
    load_model,
    predict_churn,
)
from .storage import PredictionStore, PredictionStoreError

logger = logging.getLogger(__name__)

MAX_BATCH_SIZE = 1000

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
    """Service and loaded-model health information."""

    status: Literal["healthy", "unhealthy"]
    model_loaded: bool
    model_path: str
    model_type: str | None
    model_error: str | None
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
        logger.exception("Churn prediction failed")
        raise APIError(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "prediction_failed",
            "The model could not generate valid predictions for this request.",
        ) from exc


def _get_prediction_store(request: Request) -> PredictionStore | None:
    return getattr(request.app.state, "prediction_store", None)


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
    if store is None:
        logger.warning("Prediction store unavailable; skipping persistence for %s.", endpoint)
        return
    try:
        store.save_predictions(
            predictions,
            source=source,
            customer_details=customer_details,
            decision_threshold=DEFAULT_DECISION_THRESHOLD,
            mode=mode,
            endpoint=endpoint,
            model_name=str(getattr(request.app.state, "model_path", "")),
        )
    except (PredictionStoreError, TypeError, ValueError):
        logger.exception("Could not persist predictions for %s.", endpoint)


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
    async def handle_api_error(_request: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(exc.error, exc.detail),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        issues = [
            {
                "field": ".".join(str(part) for part in error.get("loc", ())),
                "message": str(error.get("msg", "Invalid value.")),
                "type": str(error.get("type", "value_error")),
            }
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=_error_payload(
                "validation_error",
                "Request validation failed.",
                errors=issues,
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "HTTP error."
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload("http_error", detail),
            headers=exc.headers,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload(
                "internal_server_error",
                "An unexpected error occurred.",
            ),
        )


def create_app(
    model_path: str | Path | None = None,
    prediction_store: PredictionStore | None = None,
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
    """
    configured_path = Path(
        model_path
        if model_path is not None
        else os.environ.get(MODEL_PATH_ENV_VAR, str(DEFAULT_MODEL_PATH))
    ).expanduser()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.model_path = configured_path
        app.state.model = None
        app.state.model_error = None
        app.state.prediction_store = prediction_store
        app.state.prediction_store_error = None
        owns_store = False
        try:
            app.state.model = load_model(configured_path)
        except Exception as exc:  # noqa: BLE001 - keep health endpoint available on any load error
            app.state.model_error = str(exc)
            logger.warning("Could not load churn model from %s: %s", configured_path, exc)
        if prediction_store is None:
            try:
                app.state.prediction_store = PredictionStore()
                owns_store = True
            except (PredictionStoreError, ValueError) as exc:
                app.state.prediction_store_error = str(exc)
                logger.warning("Prediction history database unavailable: %s", exc)
        try:
            yield
        finally:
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

    @app.get(
        "/health",
        response_model=HealthResponse,
        summary="Check API and model health",
        responses={503: {"model": HealthResponse}},
    )
    def health_check(request: Request, response: Response) -> HealthResponse:
        model = getattr(request.app.state, "model", None)
        is_loaded = model is not None
        if not is_loaded:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(
            status="healthy" if is_loaded else "unhealthy",
            model_loaded=is_loaded,
            model_path=str(getattr(request.app.state, "model_path", configured_path)),
            model_type=_describe_model(model) if is_loaded else None,
            model_error=getattr(request.app.state, "model_error", None),
            decision_threshold=DEFAULT_DECISION_THRESHOLD,
        )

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
        model = _get_loaded_model(request)
        frame = pd.DataFrame([customer.model_dump()])
        predictions = _run_prediction(model, frame)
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
        model = _get_loaded_model(request)
        frame = pd.DataFrame([customer.model_dump() for customer in payload.customers])
        predictions = _run_prediction(model, frame)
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
