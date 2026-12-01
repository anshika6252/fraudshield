"""Train and evaluate the offline FraudShield Logistic Regression baseline."""

import argparse
import csv
import hashlib
import json
import platform
from importlib.metadata import version
from io import TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from app.schemas import TransactionInput

FEATURE_ORDER = tuple(TransactionInput.model_fields)
TARGET = "Class"
SPLIT_SEED = 42
MODEL_VERSION = "logistic-regression-v1"
THRESHOLD_RULE = (
    "Maximize fraud-class F1 on validation scores using score >= threshold. "
    "Choose the highest threshold among ties."
)


def load_dataset(path: Path) -> tuple[NDArray, NDArray, str]:
    """Read the CSV in schema order and checksum the same input file."""
    with path.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        with TextIOWrapper(source, encoding="utf-8-sig", newline="") as csv_file:
            header = next(csv.reader(csv_file, strict=True), [])
            columns = (*FEATURE_ORDER, TARGET)
            if len(header) != len(columns) or set(header) != set(columns):
                raise ValueError("Expected exactly Time, Amount, V1–V28, and Class.")
            values = np.loadtxt(
                csv_file, delimiter=",", quotechar='"', comments=None, ndmin=2,
                dtype=np.float64,
            )

    if not values.size or values.shape[1] != len(columns):
        raise ValueError("Expected transaction rows with all 31 columns.")
    if not np.isfinite(values).all():
        raise ValueError("All values must be finite.")
    features = np.ascontiguousarray(values[:, [header.index(name) for name in FEATURE_ORDER]])
    if (features[:, :2] < 0).any():
        raise ValueError("Time and Amount must be non-negative.")
    labels = values[:, header.index(TARGET)]
    if not np.isin(labels, (0, 1)).all() or np.unique(labels).size != 2:
        raise ValueError("Class must contain both binary labels, 0 and 1.")
    return features, labels.astype(np.int8), checksum


def split_indices(labels: NDArray) -> dict[str, NDArray]:
    """Split into approximately 60% training, 20% validation, and 20% test."""
    development, test = train_test_split(
        np.arange(len(labels)), test_size=0.2, stratify=labels, random_state=SPLIT_SEED
    )
    train, validation = train_test_split(
        development, test_size=0.25, stratify=labels[development], random_state=SPLIT_SEED
    )
    splits = {"train": train, "validation": validation, "test": test}
    if any(np.unique(labels[indices]).size != 2 for indices in splits.values()):
        raise ValueError("Each split needs both genuine and fraud samples.")
    return splits


def fit_model(features: NDArray, labels: NDArray) -> Pipeline:
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced", solver="lbfgs", max_iter=500, random_state=SPLIT_SEED
        )),
    ])
    return pipeline.fit(features, labels)


def select_threshold(labels: NDArray, scores: NDArray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # The final precision/recall pair has no associated threshold.
    precision, recall = precision[:-1], recall[:-1]
    sums = precision + recall
    f1 = np.divide(2 * precision * recall, sums, out=np.zeros_like(sums), where=sums > 0)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def evaluate(labels: NDArray, scores: NDArray, threshold: float) -> dict:
    predicted = scores >= threshold
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }


def fit_and_evaluate(
    features: NDArray, labels: NDArray, splits: dict[str, NDArray]
) -> tuple[Pipeline, float, dict]:
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    with threadpool_limits(limits=1):
        pipeline = fit_model(features[train], labels[train])
        validation_scores = pipeline.predict_proba(features[validation])[:, 1]
        threshold = select_threshold(labels[validation], validation_scores)
        validation_metrics = evaluate(labels[validation], validation_scores, threshold)
        test_scores = pipeline.predict_proba(features[test])[:, 1]
        test_metrics = evaluate(labels[test], test_scores, threshold)
    return pipeline, threshold, {"validation": validation_metrics, "test": test_metrics}


def split_counts(labels: NDArray, splits: dict[str, NDArray]) -> dict:
    return {
        name: {
            "genuine": int(np.count_nonzero(labels[indices] == 0)),
            "fraud": int(np.count_nonzero(labels[indices] == 1)),
        }
        for name, indices in splits.items()
    }


def library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        **{name: version(name) for name in (
            "numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl"
        )},
    }


def train_baseline(dataset: Path) -> tuple[Pipeline, dict]:
    started = perf_counter()
    features, labels, checksum = load_dataset(dataset)
    splits = split_indices(labels)
    pipeline, threshold, metrics = fit_and_evaluate(features, labels, splits)
    return pipeline, {
        "model_version": MODEL_VERSION,
        "feature_order": list(FEATURE_ORDER),
        "target": TARGET,
        "dataset_sha256": checksum,
        "split_seed": SPLIT_SEED,
        "split_counts": split_counts(labels, splits),
        "library_versions": library_versions(),
        "threshold": threshold,
        "threshold_rule": THRESHOLD_RULE,
        "confusion_matrix_order": "[[TN, FP], [FN, TP]]",
        "metrics": metrics,
        "runtime_seconds": perf_counter() - started,
    }


def save_artifacts(pipeline: Pipeline, metadata: dict, output_dir: Path) -> None:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        joblib.dump(pipeline, bundle / "pipeline.joblib")
        (bundle / "metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        bundle.rename(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New artifact directory")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir already exists. Choose a new directory.")
    try:
        pipeline, metadata = train_baseline(args.dataset)
        save_artifacts(pipeline, metadata, args.output_dir)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Training failed: {error}\n")
    print(json.dumps(metadata, indent=2))
    print(f"Artifacts saved to {args.output_dir}")


if __name__ == "__main__":
    main()
