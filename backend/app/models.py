from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, Text, func, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class PredictionHistory(Base):
    __tablename__ = "prediction_history"
    __table_args__ = (
        CheckConstraint("risk_score BETWEEN 0 AND 1", name="ck_prediction_risk_score"),
        CheckConstraint("predicted_class IN (0, 1)", name="ck_prediction_class"),
        CheckConstraint(
            "status IN ('pending', 'completed', 'failed')",
            name="ck_prediction_status",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    # SQLite CURRENT_TIMESTAMP is UTC and returns no timezone offset.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(), server_default=func.current_timestamp()
    )
    model_version: Mapped[str]
    risk_score: Mapped[float | None]
    decision_threshold: Mapped[float | None] = mapped_column(
        CheckConstraint("decision_threshold BETWEEN 0 AND 1", name="ck_prediction_threshold")
    )
    predicted_class: Mapped[int | None]
    status: Mapped[str] = mapped_column(server_default=text("'pending'"))
    error_message: Mapped[str | None] = mapped_column(Text())
