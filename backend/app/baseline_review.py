"""Reproduce the saved stratified baseline and evaluate a chronological baseline."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from app.training import (
    FEATURE_ORDER,
    MODEL_VERSION,
    SPLIT_SEED,
    THRESHOLD_RULE,
    evaluate,
    fit_and_evaluate,
    library_versions,
    load_dataset,
    save_artifacts,
    split_counts,
    split_indices,
)

CHRONOLOGICAL_VERSION = "logistic-regression-chronological-v1"


def chronological_splits(times: NDArray, labels: NDArray) -> dict[str, NDArray]:
    order = np.argsort(times, kind="stable")
    sorted_times = times[order]
    # Move cutoff positions left so equal timestamps never straddle a boundary.
    cutoffs = sorted_times[[len(order) * 3 // 5, len(order) * 4 // 5]]
    boundaries = np.searchsorted(sorted_times, cutoffs, side="left")
    splits = dict(zip(("train", "validation", "test"), np.split(order, boundaries)))
    if any(np.unique(labels[indices]).size != 2 for indices in splits.values()):
        raise ValueError("Each chronological period must contain both classes.")
    return splits


def error_summary(
    features: NDArray, labels: NDArray, scores: NDArray, threshold: float, scales: NDArray
) -> dict:
    predicted = scores >= threshold
    groups = {
        "false_positive": (labels == 0) & predicted,
        "true_negative": (labels == 0) & ~predicted,
        "false_negative": (labels == 1) & ~predicted,
        "true_positive": (labels == 1) & predicted,
    }
    summary = {}
    for name, mask in groups.items():
        quartiles = np.percentile(features[mask], [25, 50, 75], axis=0) if mask.any() else None
        summary[name] = {
            "count": int(mask.sum()),
            "feature_quartiles": dict(zip(FEATURE_ORDER, quartiles.T.tolist()))
            if quartiles is not None else {},
        }

    comparisons = {}
    for error, reference in (
        ("false_positive", "true_negative"), ("false_negative", "true_positive")
    ):
        error_features = summary[error]["feature_quartiles"]
        reference_features = summary[reference]["feature_quartiles"]
        if not error_features or not reference_features:
            continue
        differences = {
            name: (error_features[name][1] - reference_features[name][1]) / scale
            for name, scale in zip(FEATURE_ORDER, scales)
            if scale > 0
        }
        comparisons[error] = {
            "reference": reference,
            "median_difference_in_training_scale_units": dict(
                sorted(differences.items(), key=lambda item: -abs(item[1]))
            ),
        }
    return {"quartile_order": ["Q1", "median", "Q3"], "groups": summary, "comparisons": comparisons}


def reproduce_stratified(
    baseline_dir: Path, features: NDArray, labels: NDArray, checksum: str
) -> dict:
    metadata = json.loads((baseline_dir / "metadata.json").read_text(encoding="utf-8"))
    expected = {
        "dataset_sha256": checksum,
        "feature_order": list(FEATURE_ORDER),
        "model_version": MODEL_VERSION,
        "split_seed": SPLIT_SEED,
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Saved baseline metadata does not match the dataset and split definition.")
    threshold = metadata["threshold"]
    if not 0 <= threshold <= 1:
        raise ValueError("Saved threshold must be in [0, 1].")

    splits = split_indices(labels)
    counts = split_counts(labels, splits)
    if counts != metadata["split_counts"]:
        raise ValueError("Stratified split counts differ from the saved run.")
    # Only call this with a locally generated, trusted joblib bundle.
    pipeline = joblib.load(baseline_dir / "pipeline.joblib")
    metrics = {}
    scores_by_split = {}
    with threadpool_limits(limits=1):
        for name in ("validation", "test"):
            indices = splits[name]
            scores = pipeline.predict_proba(features[indices])[:, 1]
            measured = evaluate(labels[indices], scores, threshold)
            original = metadata["metrics"][name]
            for key, result in measured.items():
                matches = (
                    result == original[key] if key == "confusion_matrix"
                    else np.isclose(result, original[key], rtol=0, atol=1e-12)
                )
                if not matches:
                    raise ValueError(f"Saved baseline {name} {key} could not be reproduced.")
            metrics[name] = measured
            scores_by_split[name] = scores

    test = splits["test"]
    return {
        "model_version": MODEL_VERSION,
        "split_seed": SPLIT_SEED,
        "split_counts": counts,
        "threshold": threshold,
        "threshold_rule": metadata["threshold_rule"],
        "metrics": metrics,
        "test_error_analysis": error_summary(
            features[test], labels[test], scores_by_split["test"], threshold,
            pipeline.named_steps["scaler"].scale_,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--trusted-baseline-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir already exists. Choose a new directory.")
    started = perf_counter()
    try:
        features, labels, checksum = load_dataset(args.dataset)
        stratified = reproduce_stratified(args.trusted_baseline_dir, features, labels, checksum)
        times = features[:, FEATURE_ORDER.index("Time")]
        splits = chronological_splits(times, labels)
        pipeline, threshold, metrics = fit_and_evaluate(features, labels, splits)
        metadata = {
            "model_version": CHRONOLOGICAL_VERSION,
            "feature_order": list(FEATURE_ORDER),
            "dataset_sha256": checksum,
            "split_method": "Chronological 60/20/20 by Time, with ties moved to the later period",
            "split_counts": split_counts(labels, splits),
            "time_ranges_seconds": {
                name: [float(times[indices[0]]), float(times[indices[-1]])]
                for name, indices in splits.items()
            },
            "threshold": threshold,
            "threshold_rule": THRESHOLD_RULE,
            "confusion_matrix_order": "[[TN, FP], [FN, TP]]",
            "metrics": metrics,
            "library_versions": library_versions(),
            "stratified_reproduction": stratified,
            "runtime_seconds": perf_counter() - started,
        }
        save_artifacts(pipeline, metadata, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")
    print(f"Chronological model and evaluation report saved to {args.output_dir}")


if __name__ == "__main__":
    main()
