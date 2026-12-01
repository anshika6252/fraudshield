from pathlib import Path

from sqlalchemy import URL, Engine, create_engine, inspect
from sqlalchemy.schema import CreateColumn

from app.models import Base, PredictionHistory


def initialize_database(path: Path) -> Engine:
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(URL.create("sqlite", database=str(path)))
    try:
        with engine.begin() as connection:
            # Serialize SQLite schema checks if multiple workers start together.
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            Base.metadata.create_all(connection)
            columns = inspect(connection).get_columns("prediction_history")
            if not any(column["name"] == "decision_threshold" for column in columns):
                threshold = PredictionHistory.__table__.c.decision_threshold
                definition = CreateColumn(threshold).compile(dialect=connection.dialect)
                connection.exec_driver_sql(
                    f"ALTER TABLE prediction_history ADD COLUMN {definition}"
                )
    except Exception:
        engine.dispose()
        raise
    return engine
