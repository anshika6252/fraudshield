import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import xgboost
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app import inference
from app.config import Settings
from app.inference import InferenceService, ModelMetadata
from app.main import create_app
from app.models import PredictionHistory
from app.schemas import TransactionInput

FEATURES = ("Time", "Amount", *(f"V{i}" for i in range(1, 29)))
PAYLOAD = {name: float(index) for index, name in enumerate(FEATURES)}
METADATA = {
    "feature_order": list(FEATURES),
    "threshold": 0.625,
    "model_version": inference.MODEL_VERSION,
    "calibration_status": "uncalibrated",
    "library_versions": {"xgboost": xgboost.__version__},
}


@pytest.fixture
def service() -> InferenceService:
    model = Mock()
    model.predict_proba.return_value = np.array([[0.375, 0.625]])
    return InferenceService(model, ModelMetadata.model_validate(METADATA))


@pytest.fixture
def client(tmp_path, monkeypatch, service):
    loader = Mock(return_value=service)
    monkeypatch.setattr("app.main.load_inference", loader)
    with TestClient(create_app(Settings(database_path=tmp_path / "api.sqlite3"))) as client:
        yield client
    loader.assert_called_once()


def test_prediction_order_boundary_and_persistence(client, service) -> None:
    response = client.post("/api/predict", json=dict(reversed(list(PAYLOAD.items()))))
    assert response.status_code == 201
    result = response.json()
    assert result["prediction_label"] == "Suspicious Transaction"
    assert result["predicted_class"] == 1
    assert result["model_score"] == result["decision_threshold"] == 0.625
    assert result["model_version"] == inference.MODEL_VERSION
    assert result["created_at"].endswith("Z")
    np.testing.assert_array_equal(service.model.predict_proba.call_args.args[0], [list(PAYLOAD.values())])

    with Session(client.app.state.engine) as session:
        record = session.get(PredictionHistory, result["prediction_id"])
        assert record is not None
        assert (record.status, record.risk_score, record.decision_threshold) == ("completed", 0.625, 0.625)

    service.model.predict_proba.return_value = np.array([[0.5, 0.5]])
    second = client.post("/api/predict", json=PAYLOAD).json()
    assert (second["predicted_class"], second["prediction_label"]) == (0, "Likely Genuine")


def test_history_pagination_lookup_and_model_status(client) -> None:
    ids = [client.post("/api/predict", json=PAYLOAD).json()["prediction_id"] for _ in range(3)]
    first = client.get("/api/predictions?limit=2").json()
    assert [item["prediction_id"] for item in first["items"]] == ids[::-1][:2]
    assert first["has_more"]
    last = client.get("/api/predictions?limit=2&offset=2").json()
    assert last["items"][0]["prediction_id"] == ids[0]
    assert not last["has_more"]
    assert client.get("/api/predictions?limit=101").status_code == 422
    assert client.get("/api/predictions?offset=-1").status_code == 422
    assert client.get(f"/api/predictions/{ids[0]}").json() == last["items"][0]
    assert client.get("/api/predictions/999").status_code == 404
    assert client.get("/api/model/status").json() == {
        "available": True, "algorithm": "XGBoost",
        "model_version": inference.MODEL_VERSION,
        "decision_threshold": 0.625, "calibration_status": "uncalibrated",
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"Time": 0},
        {**PAYLOAD, "V1": True},
        {**PAYLOAD, "Amount": "1.5"},
        {**PAYLOAD, "Class": "sensitive-value"},
        {**PAYLOAD, "Time": -1},
        {**PAYLOAD, "V28": 1e100},
    ],
)
def test_invalid_requests_are_rejected_without_echoing_values(client, payload) -> None:
    result = client.post("/api/predict", json=payload)
    assert result.status_code == 422
    assert "sensitive-value" not in result.text
    assert client.get("/api/predictions").json()["items"] == []


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.1])
def test_out_of_range_scores_are_never_persisted(client, service, score) -> None:
    service.model.predict_proba.return_value = np.array([[0, score]])
    assert client.post("/api/predict", json=PAYLOAD).status_code == 503
    assert client.get("/api/predictions").json()["items"] == []


def test_scores_at_zero_and_one(service) -> None:
    transaction = TransactionInput.model_validate(PAYLOAD)
    for score in (0, 1):
        service.model.predict_proba.return_value = np.array([[1 - score, score]])
        assert service.predict(transaction) == (score, score)


def test_commit_failure_returns_503_and_rolls_back(client, monkeypatch) -> None:
    def fail_commit(_session):
        raise OperationalError(None, None, RuntimeError("simulated commit failure"))

    monkeypatch.setattr(Session, "commit", fail_commit)
    response = client.post("/api/predict", json=PAYLOAD)
    assert response.status_code == 503
    assert "simulated" not in response.text
    with Session(client.app.state.engine) as session:
        assert session.scalar(select(func.count()).select_from(PredictionHistory)) == 0


def test_missing_model_keeps_health_and_history_available(tmp_path: Path) -> None:
    settings = Settings(database_path=tmp_path / "health.sqlite3", model_dir=tmp_path / "missing")
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/health").json() == {"status": "ok"}
        assert not client.get("/api/model/status").json()["available"]
        assert client.get("/api/predictions").json()["items"] == []
        assert client.post("/api/predict", json=PAYLOAD).status_code == 503


@pytest.mark.parametrize("metadata", [
    {**METADATA, "feature_order": list(reversed(FEATURES))},
    {**METADATA, "threshold": "0.625"},
    {**METADATA, "threshold": 1.1},
    {**METADATA, "library_versions": {"xgboost": "incompatible"}},
    {**METADATA, "model_version": "wrong"},
])
def test_incompatible_metadata_is_unavailable(tmp_path, monkeypatch, metadata) -> None:
    constructor = Mock()
    monkeypatch.setattr(xgboost, "XGBClassifier", constructor)
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    assert inference.load_inference(tmp_path) is None
    constructor.assert_not_called()


def test_loader_accepts_verified_artifact_and_rejects_corruption(tmp_path, monkeypatch) -> None:
    model_bytes = b"fixture native bytes"
    monkeypatch.setattr(inference, "MODEL_SHA256", sha256(model_bytes).hexdigest())
    constructor = Mock()
    monkeypatch.setattr(xgboost, "XGBClassifier", constructor)
    model = constructor.return_value
    model.n_classes_ = 2
    booster = model.get_booster.return_value
    booster.num_features.return_value = 30
    booster.feature_names = None
    booster.save_config.return_value = '{"learner":{"objective":{"name":"binary:logistic"}}}'
    (tmp_path / "metadata.json").write_text(json.dumps(METADATA), encoding="utf-8")
    artifact = tmp_path / "model.ubj"
    artifact.write_bytes(model_bytes)

    assert inference.load_inference(tmp_path).model is model
    constructor.assert_called_once_with(n_jobs=1, device="cpu")
    model.load_model.assert_called_once_with(bytearray(model_bytes))

    booster.num_features.return_value = 29
    assert inference.load_inference(tmp_path) is None
    constructor.reset_mock()
    artifact.write_bytes(b"corrupted bytes")
    assert inference.load_inference(tmp_path) is None
    constructor.assert_not_called()


def test_local_frontend_can_preflight_prediction(client) -> None:
    origin = "http://localhost:5173"
    response = client.options("/api/predict", headers={
        "Origin": origin,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "Content-Type",
    })
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin
