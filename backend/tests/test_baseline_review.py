import numpy as np
import pytest

from app.baseline_review import chronological_splits, error_summary
from app.training import FEATURE_ORDER, fit_and_evaluate


def test_chronological_split_keeps_ties_together_and_fits_train_only() -> None:
    times = np.arange(30, dtype=float)
    times[[17, 23]] = times[[18, 24]]
    order = np.random.default_rng(42).permutation(len(times))
    times = times[order]
    labels = (order % 2).astype(int)
    features = times[:, None]
    splits = chronological_splits(times, labels)

    train, validation, test = splits.values()
    assert [len(train), len(validation), len(test)] == [17, 6, 7]
    assert times[train].max() < times[validation].min()
    assert times[validation].max() < times[test].min()
    np.testing.assert_array_equal(
        np.sort(np.concatenate(list(splits.values()))), np.arange(len(times))
    )

    pipeline, threshold, _ = fit_and_evaluate(features, labels, splits)
    assert pipeline["scaler"].mean_[0] == features[train].mean()
    changed_labels = labels.copy()
    changed_labels[test] = 1 - changed_labels[test]
    _, unchanged_threshold, _ = fit_and_evaluate(features, changed_labels, splits)
    assert unchanged_threshold == threshold


def test_chronological_split_requires_both_classes_per_period() -> None:
    with pytest.raises(ValueError, match="both classes"):
        chronological_splits(np.arange(20), np.r_[np.zeros(19), 1])


def test_error_summary_includes_threshold_ties_and_uses_same_class_references() -> None:
    features = np.repeat([[0], [4], [8], [12]], len(FEATURE_ORDER), axis=1)
    summary = error_summary(
        features,
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.5, 0.1, 0.9]),
        threshold=0.5,
        scales=np.full(len(FEATURE_ORDER), 2),
    )
    assert all(group["count"] == 1 for group in summary["groups"].values())
    assert summary["groups"]["false_positive"]["feature_quartiles"]["Time"] == [4] * 3
    for error, reference, difference in (
        ("false_positive", "true_negative", 2),
        ("false_negative", "true_positive", -2),
    ):
        comparison = summary["comparisons"][error]
        assert comparison["reference"] == reference
        assert comparison["median_difference_in_training_scale_units"]["Time"] == difference
