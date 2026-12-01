from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.inference import InferenceError, InferenceService
from app.models import PredictionHistory
from app.schemas import TransactionInput

router = APIRouter(prefix="/api", tags=["predictions"])
PredictionLabel = Literal["Likely Genuine", "Suspicious Transaction"]
ModelScore = Annotated[float, Field(ge=0, le=1, description="Uncalibrated model score in [0, 1].")]


class ModelStatus(BaseModel):
    available: bool
    model_version: str | None
    algorithm: Literal["XGBoost"] = "XGBoost"
    decision_threshold: float | None
    calibration_status: Literal["uncalibrated"] | None


class PredictionResult(BaseModel):
    prediction_id: int
    predicted_class: Literal[0, 1]
    prediction_label: PredictionLabel
    model_score: ModelScore
    decision_threshold: float
    model_version: str
    created_at: datetime


class PredictionRecord(BaseModel):
    prediction_id: int
    predicted_class: Literal[0, 1] | None
    prediction_label: PredictionLabel | None
    model_score: ModelScore | None
    decision_threshold: float | None
    model_version: str
    created_at: datetime
    status: Literal["pending", "completed", "failed"]
    error_message: str | None


class PredictionPage(BaseModel):
    items: list[PredictionRecord]
    limit: int
    offset: int
    has_more: bool


def label_for(predicted_class: int) -> PredictionLabel:
    return "Suspicious Transaction" if predicted_class == 1 else "Likely Genuine"


def history_record(row: PredictionHistory) -> PredictionRecord:
    return PredictionRecord(
        prediction_id=row.id,
        predicted_class=row.predicted_class,
        prediction_label=label_for(row.predicted_class) if row.predicted_class is not None else None,
        model_score=row.risk_score,
        decision_threshold=row.decision_threshold,
        model_version=row.model_version,
        created_at=row.created_at.replace(tzinfo=UTC),
        status=row.status,
        error_message=row.error_message,
    )


@router.get("/model/status")
def model_status(request: Request) -> ModelStatus:
    service: InferenceService | None = request.app.state.inference
    metadata = service.metadata if service is not None else None
    return ModelStatus(
        available=metadata is not None,
        model_version=metadata.model_version if metadata else None,
        decision_threshold=metadata.threshold if metadata else None,
        calibration_status=metadata.calibration_status if metadata else None,
    )


@router.post("/predict", status_code=201)
def predict(transaction: TransactionInput, request: Request) -> PredictionResult:
    service: InferenceService | None = request.app.state.inference
    if service is None:
        raise HTTPException(503, "Prediction model unavailable.")
    try:
        score, predicted_class = service.predict(transaction)
    except InferenceError:
        raise HTTPException(503, "Prediction model could not score the transaction.") from None
    except ValueError as error:
        raise HTTPException(422, str(error)) from None

    try:
        with Session(request.app.state.engine) as session:
            row = PredictionHistory(
                model_version=service.metadata.model_version,
                risk_score=score,
                predicted_class=predicted_class,
                decision_threshold=service.metadata.threshold,
                status="completed",
            )
            session.add(row)
            session.flush()
            result = PredictionResult(
                prediction_id=row.id,
                predicted_class=predicted_class,
                prediction_label=label_for(predicted_class),
                model_score=score,
                decision_threshold=service.metadata.threshold,
                model_version=service.metadata.model_version,
                created_at=row.created_at.replace(tzinfo=UTC),
            )
            session.commit()
    except SQLAlchemyError:
        raise HTTPException(503, "Prediction history database unavailable.") from None
    return result


@router.get("/predictions")
def predictions(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0,
) -> PredictionPage:
    statement = (
        select(PredictionHistory)
        .order_by(PredictionHistory.created_at.desc(), PredictionHistory.id.desc())
        .offset(offset)
        .limit(limit + 1)
    )
    try:
        with Session(request.app.state.engine) as session:
            rows = session.scalars(statement).all()
            return PredictionPage(
                items=[history_record(row) for row in rows[:limit]],
                limit=limit,
                offset=offset,
                has_more=len(rows) > limit,
            )
    except SQLAlchemyError:
        raise HTTPException(503, "Prediction history database unavailable.") from None


@router.get("/predictions/{prediction_id}")
def prediction(request: Request, prediction_id: int) -> PredictionRecord:
    if not 1 <= prediction_id <= 2**63 - 1:
        raise HTTPException(404, "Prediction not found.")
    try:
        with Session(request.app.state.engine) as session:
            row = session.get(PredictionHistory, prediction_id)
            if row is not None:
                return history_record(row)
    except SQLAlchemyError:
        raise HTTPException(503, "Prediction history database unavailable.") from None
    raise HTTPException(404, "Prediction not found.")
