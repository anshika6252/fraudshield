from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_health_endpoint_allows_configured_frontend(tmp_path: Path) -> None:
    origin = "http://localhost:5173"
    config = Settings(
        database_path=tmp_path / "health.sqlite3", cors_origins=[origin]
    )
    with TestClient(create_app(config)) as client:
        response = client.get("/api/health", headers={"Origin": origin})
        other_response = client.get(
            "/api/health", headers={"Origin": "http://localhost:5174"}
        )

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["access-control-allow-origin"] == origin
    assert "access-control-allow-origin" not in other_response.headers
