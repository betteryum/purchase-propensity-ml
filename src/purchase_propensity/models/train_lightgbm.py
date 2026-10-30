from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from purchase_propensity.data.local_snapshot import (
    DEFAULT_MANIFEST,
    load_local_split,
)
from purchase_propensity.features.contract import (
    FeatureContract,
    load_feature_contract,
)
from purchase_propensity.features.preprocessing import (
    build_linear_preprocessor,
    split_model_inputs,
)
from purchase_propensity.evaluation.classification import (
    evaluate_probability_scores,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_DUMMY_METRICS = (
    ROOT / "reports" / "metrics" / "dummy_prior_validation.json"
)
DEFAULT_LOGISTIC_METRICS = (
    ROOT / "reports" / "metrics" / "logistic_baseline_validation.json"
)
DEFAULT_METRICS = (
    ROOT / "reports" / "metrics" / "lightgbm_baseline_validation.json"
)
DEFAULT_IMPORTANCE = (
    ROOT / "reports" / "model_diagnostics" / "lightgbm_feature_importance.csv"
)
DEFAULT_MODEL = ROOT / "artifacts" / "models" / "lightgbm_baseline.joblib"


def build_lightgbm_pipeline(
    contract: FeatureContract,
    *,
    n_jobs: int = -1,
    verbosity: int = -1,
) -> Pipeline:
    """Build the fixed, untuned tree-based candidate."""

    classifier = LGBMClassifier(
        boosting_type="gbdt",
        objective="binary",
        n_estimators=100,
        learning_rate=0.1,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=1.0,
        subsample_freq=0,
        colsample_bytree=1.0,
        reg_alpha=0.0,
        reg_lambda=0.0,
        class_weight=None,
        random_state=42,
        n_jobs=n_jobs,
        deterministic=True,
        force_col_wise=True,
        importance_type="gain",
        verbosity=verbosity,
    )
    return Pipeline(
        steps=[
            ("preprocessor", build_linear_preprocessor(contract)),
            ("classifier", classifier),
        ]
    )


def load_reference_metrics(
    path: Path,
    *,
    expected_run_type: str,
    contract: FeatureContract,
) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required reference metrics do not exist: {path}")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "run_type": expected_run_type,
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
        raise ValueError(f"Reference run is not comparable: {mismatches}")
    return metrics


def compare_metrics(
    candidate: dict[str, Any],
    reference: dict[str, Any],
) -> dict[str, float]:
    return {
        "average_precision_absolute_change": float(
            candidate["average_precision"] - reference["average_precision"]
        ),
        "average_precision_ratio": float(
            candidate["average_precision"] / reference["average_precision"]
        ),
        "roc_auc_absolute_change": float(
            candidate["roc_auc"] - reference["roc_auc"]
        ),
        "log_loss_absolute_change": float(
            candidate["log_loss"] - reference["log_loss"]
        ),
        "brier_score_absolute_change": float(
            candidate["brier_score"] - reference["brier_score"]
        ),
    }


def feature_importance_table(pipeline: Pipeline) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    names = preprocessor.get_feature_names_out()
    booster = classifier.booster_
    gains = booster.feature_importance(importance_type="gain")
    splits = booster.feature_importance(importance_type="split")
    if len(names) != len(gains) or len(names) != len(splits):
        raise ValueError("Feature importance count does not match transformed width.")
    total_gain = float(gains.sum())
    gain_fraction = gains / total_gain if total_gain > 0 else np.zeros_like(gains)
    return pd.DataFrame(
        {
            "feature": names,
            "gain": gains,
            "gain_fraction": gain_fraction,
            "split_count": splits,
        }
    ).sort_values(
        ["gain", "split_count"],
        ascending=False,
        ignore_index=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the fixed LightGBM tree-based candidate."
    )
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--dummy-metrics",
        type=Path,
        default=DEFAULT_DUMMY_METRICS,
    )
    parser.add_argument(
        "--logistic-metrics",
        type=Path,
        default=DEFAULT_LOGISTIC_METRICS,
    )
    parser.add_argument("--metrics-output", type=Path, default=DEFAULT_METRICS)
    parser.add_argument(
        "--importance-output",
        type=Path,
        default=DEFAULT_IMPORTANCE,
    )
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--verbosity", type=int, default=-1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = load_feature_contract(args.contract)
    dummy = load_reference_metrics(
        args.dummy_metrics,
        expected_run_type="dummy_prior_baseline",
        contract=contract,
    )
    logistic = load_reference_metrics(
        args.logistic_metrics,
        expected_run_type="logistic_regression_baseline",
        contract=contract,
    )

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

    pipeline = build_lightgbm_pipeline(
        contract,
        n_jobs=args.n_jobs,
        verbosity=args.verbosity,
    )
    print("Fitting preprocessing and LightGBM on train only ...")
    fit_started = time.perf_counter()
    pipeline.fit(train_inputs.X, train_inputs.y)
    fit_seconds = time.perf_counter() - fit_started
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
    importance = feature_importance_table(pipeline)
    model_parameters = classifier.get_params(deep=False)
    selected_parameters = {
        key: model_parameters[key]
        for key in [
            "boosting_type",
            "objective",
            "n_estimators",
            "learning_rate",
            "num_leaves",
            "max_depth",
            "min_child_samples",
            "subsample",
            "subsample_freq",
            "colsample_bytree",
            "reg_alpha",
            "reg_lambda",
            "class_weight",
            "random_state",
            "deterministic",
            "force_col_wise",
        ]
    }

    payload = {
        "run_type": "lightgbm_baseline",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "sklearn_version": sklearn.__version__,
        "lightgbm_version": lightgbm.__version__,
        "contract_version": contract.version,
        "source_table": contract.full_table_name,
        "fit_split": "train",
        "evaluation_split": "validation",
        "test_accessed": False,
        "train_rows": int(train_rows),
        "train_positives": int(train_positives),
        "train_positive_rate": float(train_positives / train_rows),
        "model_parameters": selected_parameters,
        "fit_seconds": float(fit_seconds),
        "validation_predict_seconds": float(predict_seconds),
        "raw_feature_count": len(contract.model_features),
        "transformed_feature_count": int(
            len(preprocessor.get_feature_names_out())
        ),
        "fitted_tree_count": int(classifier.n_estimators_),
        **metrics,
        "comparison_to_dummy": compare_metrics(metrics, dummy),
        "comparison_to_logistic": compare_metrics(metrics, logistic),
    }

    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_output.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    args.importance_output.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(args.importance_output, index=False)
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.model_output)

    print("LightGBM baseline completed")
    print(f"Train: {train_rows:,} rows, {train_positives:,} positives")
    print(
        f"Validation: {metrics['validation_rows']:,} rows, "
        f"{metrics['validation_positives']:,} positives"
    )
    print(
        f"Features: {payload['raw_feature_count']} raw -> "
        f"{payload['transformed_feature_count']} transformed"
    )
    print(f"Trees fitted: {payload['fitted_tree_count']}")
    print(f"Fit seconds: {fit_seconds:.2f}")
    print(f"Average precision: {metrics['average_precision']:.10f}")
    print(f"ROC AUC: {metrics['roc_auc']:.10f}")
    print(f"Log loss: {metrics['log_loss']:.10f}")
    print(f"Brier score: {metrics['brier_score']:.10f}")
    print(
        "AP ratio vs Dummy: "
        f"{payload['comparison_to_dummy']['average_precision_ratio']:.4f}x"
    )
    print(
        "AP ratio vs Logistic: "
        f"{payload['comparison_to_logistic']['average_precision_ratio']:.4f}x"
    )
    print(f"Metrics: {args.metrics_output}")
    print(f"Feature importance: {args.importance_output}")
    print(f"Model pipeline: {args.model_output}")


if __name__ == "__main__":
    main()
