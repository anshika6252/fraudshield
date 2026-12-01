"""Compare CPU XGBoost with the existing Logistic Regression baselines."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier, __version__ as xgboost_version

from app.baseline_review import chronological_splits
from app.training import (
    FEATURE_ORDER, SPLIT_SEED, THRESHOLD_RULE, evaluate, fit_model,
    library_versions, load_dataset, select_threshold, split_counts, split_indices,
)

CANDIDATES = (
    {"max_depth": 3, "n_estimators": 120},
    {"max_depth": 3, "n_estimators": 240},
    {"max_depth": 5, "n_estimators": 120},
    {"max_depth": 5, "n_estimators": 240},
)
SPLIT_DEFINITIONS = {
    "stratified": "60/20/20 via training.split_indices, seed 42",
    "chronological": "60/20/20 via baseline_review.chronological_splits, Time ties stay together",
}
TRADEOFF_THRESHOLDS = (0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999)


def xgboost_parameters(labels: NDArray, candidate: dict) -> dict:
    fraud = int(np.count_nonzero(labels == 1))
    genuine = int(np.count_nonzero(labels == 0))
    if not fraud or not genuine:
        raise ValueError("XGBoost training requires both classes.")
    return {
        "tree_method": "hist", "device": "cpu", "n_jobs": 1, "max_bin": 128,
        "learning_rate": 0.08, "min_child_weight": 5, "reg_lambda": 1.0,
        "subsample": 0.8, "colsample_bytree": 0.8, "random_state": SPLIT_SEED,
        "objective": "binary:logistic", "scale_pos_weight": genuine / fraud,
        **candidate,
    }


def fit_xgboost(features: NDArray, labels: NDArray, candidate: dict) -> XGBClassifier:
    return XGBClassifier(**xgboost_parameters(labels, candidate)).fit(features, labels)


def select_xgboost(train_x: NDArray, train_y: NDArray, val_x: NDArray, val_y: NDArray):
    trials = []
    best_model, best_ap, best_fit_seconds = None, -1.0, 0.0
    for candidate in CANDIDATES:
        start = perf_counter()
        model = fit_xgboost(train_x, train_y, candidate)
        seconds = perf_counter() - start
        ap = float(average_precision_score(val_y, model.predict_proba(val_x)[:, 1]))
        trials.append({**candidate, "validation_average_precision": ap, "fit_seconds": seconds})
        if ap > best_ap:
            best_model, best_ap, best_fit_seconds = model, ap, seconds
    return best_model, best_fit_seconds, trials


def operating_point(labels: NDArray, scores: NDArray, threshold: float) -> dict:
    flags = scores >= threshold
    tp = int(np.count_nonzero(flags & (labels == 1)))
    fp = int(np.count_nonzero(flags & (labels == 0)))
    fn = int(np.count_nonzero(~flags & (labels == 1)))
    return {
        "threshold": threshold, "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "false_positives": fp, "false_negatives": fn,
    }


def calibration_metrics(labels: NDArray, scores: NDArray) -> dict:
    edges = np.linspace(0, 1, 11)
    bin_index = np.searchsorted(edges[1:-1], scores, side="right")
    reliability = []
    for index in range(len(edges) - 1):
        mask = bin_index == index
        if mask.any():
            reliability.append({
                "bounds": edges[index:index + 2].tolist(), "count": int(mask.sum()),
                "mean_score": float(scores[mask].mean()),
                "observed_fraud_fraction": float(labels[mask].mean()),
            })
    prevalence = float(labels.mean())
    return {
        "status": "uncalibrated", "natural_prevalence": prevalence,
        "brier": float(brier_score_loss(labels, scores)),
        "log_loss": float(log_loss(labels, scores, labels=[0, 1])),
        # A descriptive reference using the observed prevalence, not an evaluated fitted model.
        "constant_prevalence_reference_brier": prevalence * (1 - prevalence),
        "reliability_bins": reliability,
    }


def inference_latency(model, rows: NDArray) -> dict:
    for row in rows[:32]:
        model.predict_proba(row[None, :])
    timings = []
    for row in rows:
        start = perf_counter()
        model.predict_proba(row[None, :])
        timings.append((perf_counter() - start) * 1000)
    return {
        "rows": len(rows), "median_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
    }


def rolling_validation(features: NDArray, labels: NDArray, initial_test: NDArray) -> list[dict]:
    times = features[:, FEATURE_ORDER.index("Time")]
    development = np.flatnonzero(times < times[initial_test].min())
    ordered = development[np.argsort(times[development], kind="stable")]
    # Five boundaries within the pre-test period, corresponding approximately to
    # 40%, 50%, 60%, 70%, and 80% of the full CSV.
    candidates = len(ordered) * np.array([4, 5, 6, 7]) // 8
    boundaries = np.r_[np.searchsorted(times[ordered], times[ordered[candidates]]), len(ordered)]
    previous_thresholds = {}
    windows = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        train, validation = ordered[:start], ordered[start:end]
        if np.unique(labels[train]).size != 2 or np.unique(labels[validation]).size != 2:
            raise ValueError("Rolling windows require both classes in training and validation.")
        window = {
            "validation_time_seconds": [float(times[validation[0]]), float(times[validation[-1]])],
            "counts": split_counts(labels, {"train": train, "validation": validation}),
            "models": {},
        }
        for name, fit in (
            ("logistic_regression", fit_model),
            ("xgboost", lambda x, y: fit_xgboost(x, y, CANDIDATES[0])),
        ):
            model = fit(features[train], labels[train])
            scores = model.predict_proba(features[validation])[:, 1]
            threshold = select_threshold(labels[validation], scores)
            prior = previous_thresholds.get(name)
            window["models"][name] = {
                "selected_here": operating_point(labels[validation], scores, threshold),
                "previous_window_threshold": (
                    operating_point(labels[validation], scores, prior) if prior is not None else None
                ),
            }
            previous_thresholds[name] = threshold
        windows.append(window)
    return windows


def benchmark_design(
    features: NDArray, labels: NDArray, checksum: str, splits: dict,
    design: str, baseline_dir: Path, output_dir: Path,
) -> dict:
    baseline = json.loads((baseline_dir / "metadata.json").read_text(encoding="utf-8"))
    counts = split_counts(labels, splits)
    if (
        baseline["dataset_sha256"] != checksum or baseline["feature_order"] != list(FEATURE_ORDER)
        or baseline["split_counts"] != counts
    ):
        raise ValueError(f"The saved {design} baseline uses a different dataset or split.")

    train, validation, test = (splits[key] for key in ("train", "validation", "test"))
    train_x, train_y = features[train], labels[train]
    val_x, val_y = features[validation], labels[validation]
    test_x, test_y = features[test], labels[test]

    start = perf_counter()
    logistic = fit_model(train_x, train_y)
    logistic_seconds = perf_counter() - start
    xgb, xgb_seconds, trials = select_xgboost(train_x, train_y, val_x, val_y)

    output_dir.mkdir()
    model_path = output_dir / "model.ubj"
    xgb.save_model(model_path)
    inference_rows = test_x[np.linspace(0, len(test_x) - 1, 512, dtype=int)]
    results = {}
    for name, model, size, fit_seconds in (
        ("logistic_regression", logistic, (baseline_dir / "pipeline.joblib").stat().st_size, logistic_seconds),
        ("xgboost", xgb, model_path.stat().st_size, xgb_seconds),
    ):
        val_scores = model.predict_proba(val_x)[:, 1]
        threshold = select_threshold(val_y, val_scores)
        if name == "logistic_regression":
            if not np.isclose(threshold, baseline["threshold"], atol=1e-12, rtol=0):
                raise ValueError(f"The refitted {design} Logistic Regression threshold differs.")
            threshold = baseline["threshold"]
        test_scores = model.predict_proba(test_x)[:, 1]
        metrics = evaluate(test_y, test_scores, threshold)
        if name == "logistic_regression":
            for key, value in baseline["metrics"]["test"].items():
                actual = metrics[key]
                matches = actual == value if key == "confusion_matrix" else np.isclose(actual, value, rtol=0, atol=1e-12)
                if not matches:
                    raise ValueError(f"The refitted {design} Logistic Regression {key} differs.")
        results[name] = {
            "threshold": threshold, "train_fit_seconds": fit_seconds,
            "artifact_bytes": size, "single_row_inference": inference_latency(model, inference_rows),
            "validation": evaluate(val_y, val_scores, threshold), "test": metrics,
            "test_operating_point": operating_point(test_y, test_scores, threshold),
            "validation_tradeoffs": [
                operating_point(val_y, val_scores, point)
                for point in sorted(set((*TRADEOFF_THRESHOLDS, threshold)))
            ],
            "test_calibration": calibration_metrics(test_y, test_scores),
        }

    xgboost_result = results["xgboost"]
    selected = {key: xgb.get_params()[key] for key in ("max_depth", "n_estimators")}
    metadata = {
        "model_version": f"xgboost-{design}-v1", "feature_order": list(FEATURE_ORDER),
        "dataset_sha256": checksum, "split": SPLIT_DEFINITIONS[design], "split_counts": counts,
        "hyperparameters": xgboost_parameters(train_y, selected), "library_versions": {
            **library_versions(), "xgboost": xgboost_version,
        },
        "search_rule": "Highest validation average precision, ties use first candidate",
        "search_trials": trials, "search_total_fit_seconds": sum(trial["fit_seconds"] for trial in trials),
        "threshold_rule": THRESHOLD_RULE, "calibration_status": "uncalibrated",
        "benchmark_status": "Previously examined development benchmark",
        **xgboost_result,
    }
    write_json(output_dir / "metadata.json", metadata)
    return {"split_counts": counts, "models": results, "search_trials": trials}


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def plot_reliability(designs: dict, path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 5), layout="constrained")
    FigureCanvasAgg(figure)
    for axis, (name, design) in zip(figure.subplots(1, 2), designs.items()):
        axis.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
        for label, model in design["models"].items():
            bins = model["test_calibration"]["reliability_bins"]
            axis.plot(
                [point["mean_score"] for point in bins],
                [point["observed_fraud_fraction"] for point in bins],
                marker="o", label=label.replace("_", " ").title(),
            )
        axis.set(
            title=name.title(), xlabel="Mean model score", ylabel="Observed fraud fraction",
            xlim=(0, 1.02), ylim=(0, 1.02),
        )
        axis.legend()
    figure.suptitle("Reliability curves on development benchmarks (10 equal-width bins)")
    figure.savefig(path, dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir already exists. Choose a new directory.")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    features, labels, checksum = load_dataset(args.dataset)
    splits = {
        "stratified": split_indices(labels),
        "chronological": chronological_splits(features[:, FEATURE_ORDER.index("Time")], labels),
    }
    baseline_names = {
        "stratified": "logistic-regression-v1", "chronological": "logistic-regression-chronological-v1",
    }
    with TemporaryDirectory(dir=args.output_dir.parent) as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        with threadpool_limits(limits=1):
            designs = {
                name: benchmark_design(
                    features, labels, checksum, indices, name,
                    args.baseline_root / baseline_names[name], bundle / f"xgboost-{name}-v1",
                )
                for name, indices in splits.items()
            }
            windows = rolling_validation(features, labels, splits["chronological"]["test"])
        os.environ.setdefault("MPLCONFIGDIR", str(Path(staging) / "matplotlib"))
        plot_reliability(designs, bundle / "reliability.png")
        write_json(bundle / "comparison.json", {
            "benchmark_status": "Previously examined development benchmarks",
            "dataset_sha256": checksum, "split_definitions": SPLIT_DEFINITIONS,
            "confusion_matrix_order": "[[TN, FP], [FN, TP]]",
            "designs": designs, "rolling_validation": windows,
            "rolling_xgboost_candidate": CANDIDATES[0],
            "runtime_seconds": perf_counter() - started,
        })
        bundle.rename(args.output_dir)
    print(f"Saved XGBoost models and benchmark report to {args.output_dir}")


if __name__ == "__main__":
    main()
