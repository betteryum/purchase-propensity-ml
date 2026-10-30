from __future__ import annotations

import argparse
import gc
import json
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from purchase_propensity.data.local_snapshot import (
    DEFAULT_MANIFEST,
    load_local_split,
)
from purchase_propensity.evaluation.classification import (
    evaluate_probability_scores,
)
from purchase_propensity.features.contract import (
    FeatureContract,
    load_feature_contract,
)
from purchase_propensity.features.preprocessing import (
    build_linear_preprocessor,
    split_model_inputs,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_DUMMY_METRICS = (
    ROOT / "reports" / "metrics" / "dummy_prior_validation.json"
)
DEFAULT_METRICS = (
    ROOT / "reports" / "metrics" / "logistic_baseline_validation.json"
)
DEFAULT_COEFFICIENTS = (
    ROOT / "reports" / "model_diagnostics" / "logistic_baseline_coefficients.csv"
)
DEFAULT_MODEL = ROOT / "artifacts" / "models" / "logistic_baseline.joblib"


def build_logistic_pipeline(
    contract: FeatureContract,
    *,
    max_iter: int = 100,
    verbose: int = 0,
) -> Pipeline:
    """Build the fixed, untuned Logistic Regression baseline."""

    classifier = LogisticRegression(
        solver="newton-cholesky",
        C=1.0,
        l1_ratio=0.0,
        class_weight=None,
        fit_intercept=True,
        tol=1e-4,
        max_iter=max_iter,
        verbose=verbose,
    )
    return Pipeline(
        steps=[
            ("preprocessor", build_linear_preprocessor(contract)),
            ("classifier", classifier),
        ],
        verbose=bool(verbose),
    )


evaluate_scores = evaluate_probability_scores


def load_dummy_metrics(path: Path, contract: FeatureContract) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Dummy baseline metrics are required for comparison: {path}"
        )
    metrics = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "run_type": "dummy_prior_baseline",
        "contract_version": contract.version,
        "source_table": contract.full_table_name,
        "evaluation_split": "validation",
        "test_accessed": False,
    }
    mismatches = {
        key: (metrics.get(key), value)
        for key, value in expected.items()
        if metrics.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Dummy baseline is not comparable: {mismatches}")
    return metrics


def coefficient_table(pipeline: Pipeline) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    names = preprocessor.get_feature_names_out()
    coefficients = classifier.coef_.ravel()
    if len(names) != len(coefficients):
        raise ValueError("Coefficient count does not match transformed features.")
    return pd.DataFrame(
        {
            "feature": names,
            "coefficient": coefficients,
            "odds_ratio": np.exp(np.clip(coefficients, -50, 50)),
            "absolute_coefficient": np.abs(coefficients),
        }
    ).sort_values("absolute_coefficient", ascending=False, ignore_index=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the fixed Logistic Regression baseline."
    )
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--dummy-metrics",
        type=Path,
        default=DEFAULT_DUMMY_METRICS,
    )
    parser.add_argument("--metrics-output", type=Path, default=DEFAULT_METRICS)
    parser.add_argument(
        "--coefficients-output",
        type=Path,
        default=DEFAULT_COEFFICIENTS,
    )
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--verbose", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = load_feature_contract(args.contract)
    dummy = load_dummy_metrics(args.dummy_metrics, contract)

    print("Loading the complete training split ...")
    train = load_local_split(
        "train",
        contract,
        columns=contract.download_columns,
        manifest_path=args.manifest,
    )
    train_inputs = split_model_inputs(train, contract, expected_split="train")
    train_rows = len(train_inputs.y)
    train_positives = int(train_inputs.y.sum())
    del train
    gc.collect()

    pipeline = build_logistic_pipeline(
        contract,
        max_iter=args.max_iter,
        verbose=args.verbose,
    )
    print("Fitting preprocessing and Logistic Regression on train only ...")
    fit_started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.fit(train_inputs.X, train_inputs.y)
    fit_seconds = time.perf_counter() - fit_started
    convergence_warnings = [
        str(item.message)
        for item in caught
        if issubclass(item.category, ConvergenceWarning)
    ]
    if convergence_warnings:
        raise RuntimeError(
            "Logistic Regression did not converge. Increase --max-iter and "
            f"rerun. Warnings: {convergence_warnings}"
        )

    del train_inputs
    gc.collect()

    print("Loading the complete validation split ...")
    validation = load_local_split(
        "validation",
        contract,
        columns=contract.download_columns,
        manifest_path=args.manifest,
    )
    validation_inputs = split_model_inputs(
        validation,
        contract,
        expected_split="validation",
    )
    del validation
    gc.collect()

    print("Scoring validation without refitting ...")
    predict_started = time.perf_counter()
    positive_index = int(
        np.flatnonzero(pipeline.named_steps["classifier"].classes_ == 1)[0]
    )
    y_score = pipeline.predict_proba(validation_inputs.X)[:, positive_index]
    predict_seconds = time.perf_counter() - predict_started
    metrics = evaluate_probability_scores(
        validation_inputs.metadata,
        validation_inputs.y,
        y_score,
    )

    classifier = pipeline.named_steps["classifier"]
    preprocessor = pipeline.named_steps["preprocessor"]
    coefficients = coefficient_table(pipeline)
    comparison = {
        "average_precision_absolute_change": float(
            metrics["average_precision"] - dummy["average_precision"]
        ),
        "average_precision_ratio": float(
            metrics["average_precision"] / dummy["average_precision"]
        ),
        "roc_auc_absolute_change": float(
            metrics["roc_auc"] - dummy["roc_auc"]
        ),
        "log_loss_absolute_change": float(
            metrics["log_loss"] - dummy["log_loss"]
        ),
        "brier_score_absolute_change": float(
            metrics["brier_score"] - dummy["brier_score"]
        ),
    }

    payload = {
        "run_type": "logistic_regression_baseline",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "sklearn_version": sklearn.__version__,
        "contract_version": contract.version,
        "source_table": contract.full_table_name,
        "fit_split": "train",
        "evaluation_split": "validation",
        "test_accessed": False,
        "train_rows": int(train_rows),
        "train_positives": int(train_positives),
        "train_positive_rate": float(train_positives / train_rows),
        "model_parameters": {
            "solver": classifier.solver,
            "C": float(classifier.C),
            "l1_ratio": float(classifier.l1_ratio),
            "class_weight": classifier.class_weight,
            "fit_intercept": bool(classifier.fit_intercept),
            "tol": float(classifier.tol),
            "max_iter": int(classifier.max_iter),
        },
        "actual_iterations": int(classifier.n_iter_[0]),
        "converged": True,
        "fit_seconds": float(fit_seconds),
        "validation_predict_seconds": float(predict_seconds),
        "raw_feature_count": len(contract.model_features),
        "transformed_feature_count": int(
            len(preprocessor.get_feature_names_out())
        ),
        "intercept": float(classifier.intercept_[0]),
        "coefficient_count": int(classifier.coef_.size),
        "nonzero_coefficient_count": int(np.count_nonzero(classifier.coef_)),
        **metrics,
        "comparison_to_dummy": comparison,
    }

    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_output.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    args.coefficients_output.parent.mkdir(parents=True, exist_ok=True)
    coefficients.to_csv(args.coefficients_output, index=False)
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.model_output)

    print("Logistic Regression baseline completed")
    print(f"Train: {train_rows:,} rows, {train_positives:,} positives")
    print(
        f"Validation: {metrics['validation_rows']:,} rows, "
        f"{metrics['validation_positives']:,} positives"
    )
    print(
        f"Features: {payload['raw_feature_count']} raw -> "
        f"{payload['transformed_feature_count']} transformed"
    )
    print(
        f"Converged: {payload['converged']} in "
        f"{payload['actual_iterations']} iterations"
    )
    print(f"Fit seconds: {fit_seconds:.2f}")
    print(f"Average precision: {metrics['average_precision']:.10f}")
    print(f"ROC AUC: {metrics['roc_auc']:.10f}")
    print(f"Log loss: {metrics['log_loss']:.10f}")
    print(f"Brier score: {metrics['brier_score']:.10f}")
    print(
        "AP ratio vs Dummy: "
        f"{comparison['average_precision_ratio']:.4f}x"
    )
    print(f"Metrics: {args.metrics_output}")
    print(f"Coefficients: {args.coefficients_output}")
    print(f"Model pipeline: {args.model_output}")


if __name__ == "__main__":
    main()
