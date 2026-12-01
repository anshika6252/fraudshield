from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import URL, Engine, create_engine, inspect, insert, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import Settings
from app.database import initialize_database
from app.main import create_app
from app.models import PredictionHistory


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[Engine]:
    database = initialize_database(tmp_path / "history.sqlite3")
    try:
        yield database
    finally:
        database.dispose()


def test_startup_adds_empty_history_to_existing_database(tmp_path: Path) -> None:
    path = tmp_path / "existing.sqlite3"
    existing = create_engine(URL.create("sqlite", database=str(path)))
    try:
        with existing.begin() as connection:
            connection.execute(text("CREATE TABLE legacy (id INTEGER PRIMARY KEY)"))
            connection.execute(text("INSERT INTO legacy VALUES (7)"))
    finally:
        existing.dispose()

    app = create_app(Settings(database_path=path))
    with TestClient(app):
        database = app.state.engine
        assert inspect(database).has_table("prediction_history")
        with database.connect() as connection:
            assert connection.execute(text("SELECT id FROM legacy")).scalar_one() == 7
            assert connection.execute(select(PredictionHistory.id)).first() is None


def test_prediction_history_persists_across_restarts(tmp_path: Path) -> None:
    app = create_app(Settings(database_path=tmp_path / "history.sqlite3"))
    earliest = datetime.now(UTC).replace(microsecond=0)
    with TestClient(app), Session(app.state.engine) as session:
        pending = PredictionHistory(model_version="test-version")
        failed = PredictionHistory(
            model_version="test-version", status="failed", error_message="Test error"
        )
        session.add_all([pending, failed])
        session.flush()
        pending_id, failed_id = pending.id, failed.id
        session.commit()

    with TestClient(app), Session(app.state.engine) as session:
        pending = session.get(PredictionHistory, pending_id)
        failed = session.get(PredictionHistory, failed_id)
        assert pending is not None and failed is not None
        assert pending.model_version == "test-version"
        assert pending.status == "pending"
        assert pending.risk_score is None
        assert pending.predicted_class is None
        assert pending.error_message is None
        assert earliest <= pending.created_at.replace(tzinfo=UTC) < (
            datetime.now(UTC) + timedelta(seconds=1)
        )
        assert failed.status == "failed"
        assert failed.error_message == "Test error"


@pytest.mark.parametrize(
    ("field", "value", "constraint"),
    [
        ("risk_score", -0.01, "ck_prediction_risk_score"),
        ("risk_score", 1.01, "ck_prediction_risk_score"),
        ("predicted_class", -1, "ck_prediction_class"),
        ("predicted_class", 2, "ck_prediction_class"),
        ("predicted_class", 0.5, "ck_prediction_class"),
        ("status", "unknown", "ck_prediction_status"),
    ],
)
def test_sqlite_enforces_constraints(
    engine: Engine, field: str, value: object, constraint: str
) -> None:
    with pytest.raises(IntegrityError, match=constraint):
        with engine.begin() as connection:
            connection.execute(
                insert(PredictionHistory).values(
                    model_version="test-version", **{field: value}
                )
            )


@pytest.mark.parametrize(("risk_score", "predicted_class"), [(0.0, 0), (1.0, 1)])
def test_sqlite_accepts_inclusive_bounds(
    engine: Engine, risk_score: float, predicted_class: int
) -> None:
    with engine.connect() as connection:
        connection.execute(
            insert(PredictionHistory).values(
                model_version="test-version",
                status="completed",
                risk_score=risk_score,
                predicted_class=predicted_class,
            )
        )
        row = connection.execute(
            select(PredictionHistory.risk_score, PredictionHistory.predicted_class)
        ).one()
        assert row == (risk_score, predicted_class)
        connection.rollback()


def test_threshold_migration_preserves_legacy_records(tmp_path: Path) -> None:
    path = tmp_path / "legacy-history.sqlite3"
    legacy = create_engine(URL.create("sqlite", database=str(path)))
    try:
        with legacy.begin() as connection:
            connection.exec_driver_sql("""
                CREATE TABLE prediction_history (
                    id INTEGER PRIMARY KEY, created_at DATETIME NOT NULL,
                    model_version VARCHAR NOT NULL, risk_score FLOAT,
                    predicted_class INTEGER, status VARCHAR NOT NULL, error_message TEXT
                )
            """)
            connection.exec_driver_sql("""
                INSERT INTO prediction_history VALUES
                  (7, '2026-01-01 00:00:00', 'legacy', 0.75, 1, 'completed', NULL)
            """)
    finally:
        legacy.dispose()

    app = create_app(Settings(database_path=path, model_dir=tmp_path / "missing"))
    for _ in range(2):
        with TestClient(app) as client:
            record = client.get("/api/predictions/7").json()
            assert record["model_score"] == 0.75
            assert record["decision_threshold"] is None
            with pytest.raises(IntegrityError, match="ck_prediction_threshold"):
                with app.state.engine.begin() as connection:
                    connection.exec_driver_sql(
                        "UPDATE prediction_history SET decision_threshold = -0.1 WHERE id = 7"
                    )
