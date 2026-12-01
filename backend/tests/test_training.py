import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from app.training import (
    FEATURE_ORDER,
    load_dataset,
    save_artifacts,
    select_threshold,
    split_indices,
    train_baseline,
)

EXPECTED_FEATURES = ("Time", "Amount", *(f"V{i}" for i in range(1, 29)))


@pytest.fixture
def dataset(tmp_path: Path) -> tuple[Path, np.ndarray, np.ndarray]:
    features = np.arange(120 * 30, dtype=float).reshape(120, 30)
    labels = np.tile([0, 0, 0, 1], 30)
    path = tmp_path / "transactions.csv"
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("Class", *reversed(EXPECTED_FEATURES)))
        writer.writerows((label, *reversed(row)) for label, row in zip(labels, features))
    return path, features, labels


def test_dataset_feature_order_and_checksum(dataset) -> None:
    path, features, labels = dataset
    actual_features, actual_labels, checksum = load_dataset(path)
    assert FEATURE_ORDER == EXPECTED_FEATURES
    np.testing.assert_array_equal(actual_features, features)
    np.testing.assert_array_equal(actual_labels, labels)
    assert checksum == hashlib.sha256(path.read_bytes()).hexdigest()


def test_split_is_reproducible_disjoint_and_stratified(dataset) -> None:
    _, _, labels = dataset
    first, second = split_indices(labels), split_indices(labels)
    for name, indices in first.items():
        np.testing.assert_array_equal(indices, second[name])
        assert (labels[indices] == 1).mean() == 0.25
    np.testing.assert_array_equal(
        np.sort(np.concatenate(list(first.values()))), np.arange(len(labels))
    )


def test_threshold_prefers_higher_score_when_f1_ties() -> None:
    assert select_threshold(
        np.array([1, 0, 0, 1]), np.array([0.9, 0.8, 0.7, 0.6])
    ) == 0.9


def test_training_uses_train_only_and_round_trips_local_artifact(dataset, tmp_path) -> None:
    path, features, labels = dataset
    pipeline, metadata = train_baseline(path)
    splits = split_indices(labels)
    scaler = pipeline.named_steps["scaler"]
    assert scaler.n_samples_seen_ == len(splits["train"])
    np.testing.assert_allclose(scaler.mean_, features[splits["train"]].mean(axis=0))
    assert not np.allclose(scaler.mean_, features.mean(axis=0))
    assert pipeline.named_steps["classifier"].class_weight == "balanced"

    validation = splits["validation"]
    scores = pipeline.predict_proba(features[validation])[:, 1]
    assert metadata["threshold"] == select_threshold(labels[validation], scores)

    output = tmp_path / "bundle"
    save_artifacts(pipeline, metadata, output)
    saved_metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert saved_metadata == metadata
    # This file was created by this test in a private temporary directory.
    loaded = joblib.load(output / "pipeline.joblib")
    probabilities = loaded.predict_proba(features[validation])
    np.testing.assert_allclose(probabilities[:, 1], scores)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert np.all((0.0 <= probabilities) & (probabilities <= 1.0))
