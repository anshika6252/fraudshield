from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_swagger_uses_local_assets_and_preview_prefix(tmp_path: Path) -> None:
    config = Settings(database_path=tmp_path / "test.sqlite3", model_dir=tmp_path / "missing")
    with TestClient(create_app(config), root_path="/preview") as client:
        docs = client.get("/preview/docs")
        assert docs.status_code == 200
        assert "/preview/openapi.json" in docs.text
        assert "cdn.jsdelivr.net" not in docs.text
        for name, content_type in (
            ("swagger-ui-bundle.js", "javascript"),
            ("swagger-ui.css", "text/css"),
            ("favicon-32x32.png", "image/png"),
        ):
            url = f"/preview/swagger-assets/{name}"
            assert url in docs.text
            asset = client.get(url)
            assert asset.status_code == 200
            assert content_type in asset.headers["content-type"]
        assert "/api/predict" in client.get("/preview/openapi.json").json()["paths"]
