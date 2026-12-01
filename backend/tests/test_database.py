from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import text

from app.config import Settings
from app.main import create_app


def test_startup_creates_and_reopens_sqlite_database(tmp_path: Path) -> None:
    database_path = tmp_path / "nested" / "fraudshield.sqlite3"
    application = create_app(Settings(database_path=database_path))

    assert not database_path.exists()
    with TestClient(application):
        assert database_path.is_file()
        with application.state.engine.begin() as connection:
            connection.execute(text("CREATE TABLE startup_probe (value INTEGER)"))
            connection.execute(text("INSERT INTO startup_probe VALUES (42)"))

    with TestClient(application):
        with application.state.engine.connect() as connection:
            result = connection.execute(text("SELECT value FROM startup_probe"))
            assert result.scalar_one() == 42
