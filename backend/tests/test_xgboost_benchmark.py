import numpy as np
import pytest
from xgboost import XGBClassifier

from app import xgboost_benchmark as benchmark


def test_cpu_model_uses_training_class_ratio_and_round_trips(tmp_path) -> None:
    features = np.arange(60, dtype=float).reshape(30, 2)
    labels = np.array([0] * 24 + [1] * 6)
    model = benchmark.fit_xgboost(features, labels, {"max_depth": 2, "n_estimators": 3})
    params = model.get_xgb_params()
    assert params["scale_pos_weight"] == 4
    assert (params["tree_method"], params["device"], params["n_jobs"]) == ("hist", "cpu", 1)

    path = tmp_path / "model.ubj"
    model.save_model(path)
    loaded = XGBClassifier(n_jobs=1)
    loaded.load_model(path)
    scores = loaded.predict_proba(features)
    np.testing.assert_allclose(scores, model.predict_proba(features))
    assert np.all((0 <= scores) & (scores <= 1))


def test_search_ranks_by_validation_average_precision(monkeypatch) -> None:
    candidates = [
        {"max_depth": 2, "n_estimators": 3},
        {"max_depth": 3, "n_estimators": 3},
        {"max_depth": 4, "n_estimators": 3},
    ]
    train_x, train_y = np.zeros((6, 2)), np.array([0, 0, 0, 0, 1, 1])
    val_x, val_y = np.zeros((2, 2)), np.array([0, 1])

    class Candidate:
        def __init__(self, depth):
            self.depth = depth

        def predict_proba(self, features):
            assert features is val_x
            scores = np.array([0.9, 0.1] if self.depth == 2 else [0.1, 0.9])
            return np.column_stack((1 - scores, scores))

    def fit(features, labels, candidate):
        assert features is train_x and labels is train_y
        return Candidate(candidate["max_depth"])

    monkeypatch.setattr(benchmark, "CANDIDATES", candidates)
    monkeypatch.setattr(benchmark, "fit_xgboost", fit)
    model, _, trials = benchmark.select_xgboost(train_x, train_y, val_x, val_y)
    assert model.depth == 3
    assert [trial["validation_average_precision"] for trial in trials] == [0.5, 1.0, 1.0]


def test_reliability_preserves_prevalence_and_includes_endpoints() -> None:
    labels = np.array([0, 0, 0, 1])
    scores = np.array([0.0, 0.02, 0.1, 1.0])
    result = benchmark.calibration_metrics(labels, scores)
    assert result["natural_prevalence"] == 0.25
    assert result["brier"] == pytest.approx(0.0026)
    assert [point["count"] for point in result["reliability_bins"]] == [2, 1, 1]
    assert result["reliability_bins"][-1]["observed_fraud_fraction"] == 1
    assert benchmark.operating_point(labels, scores, 1.0)["recall"] == 1.0
