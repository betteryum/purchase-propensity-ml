from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier

from purchase_propensity.data.local_snapshot import (
    DEFAULT_MANIFEST,
    load_local_split,
)
from purchase_propensity.evaluation.classification import (
    evaluate_probability_scores,
)
from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.project_paths import project_root

ROOT = project_root()
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_METRICS = ROOT / "reports" / "metrics" / "dummy_prior_validation.json"
DEFAULT_MODEL = ROOT / "artifacts" / "models" / "dummy_prior.joblib"


def fit_dummy_prior(y_train: pd.Series) -> DummyClassifier:
    """Fit the deterministic no-information probability baseline."""

    if set(y_train.unique().tolist()) != {0, 1}:
        raise ValueError("Training target must contain both binary classes.")
    placeholder = np.zeros((len(y_train), 1), dtype=np.uint8)
    return DummyClassifier(strategy="prior").fit(placeholder, y_train)


def positive_probabilities(
    model: DummyClassifier,
    rows: int,
) -> np.ndarray:
    placeholder = np.zeros((rows, 1), dtype=np.uint8)
    positive_index = int(np.flatnonzero(model.classes_ == 1)[0])
    return model.predict_proba(placeholder)[:, positive_index]


def evaluate_dummy(
    model: DummyClassifier,
    validation: pd.DataFrame,
    *,
    target: str,
    cutoff_column: str = "cutoff_date",
) -> dict[str, Any]:
    y_true = validation[target].astype("int8")
    y_score = positive_probabilities(model, len(validation))
    metrics = evaluate_probability_scores(
        validation[[cutoff_column]],
        y_true,
        y_score,
        cutoff_column=cutoff_column,
    )
    metrics["predicted_positive_probability"] = float(y_score[0])
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the prior DummyClassifier and evaluate validation."
    )
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--metrics-output", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = load_feature_contract(args.contract)
    columns = [
        "cutoff_date",
        contract.split_column,
        contract.target,
    ]

    print("Loading complete train labels from the local snapshot ...")
    train = load_local_split(
        "train",
        contract,
        columns=columns,
        manifest_path=args.manifest,
    )
    print("Loading complete validation labels from the local snapshot ...")
    validation = load_local_split(
        "validation",
        contract,
        columns=columns,
        manifest_path=args.manifest,
    )

    model = fit_dummy_prior(train[contract.target].astype("int8"))
    metrics = evaluate_dummy(
        model,
        validation,
        target=contract.target,
    )
    payload = {
        "run_type": "dummy_prior_baseline",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "sklearn_version": sklearn.__version__,
        "contract_version": contract.version,
        "source_table": contract.full_table_name,
        "strategy": "prior",
        "fit_split": "train",
        "evaluation_split": "validation",
        "test_accessed": False,
        "train_rows": len(train),
        "train_positives": int(train[contract.target].sum()),
        "train_positive_rate": float(train[contract.target].mean()),
        **metrics,
    }

    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_output.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_output)

    print("Dummy prior baseline completed")
    print(f"Train: {len(train):,} rows, {payload['train_positives']:,} positives")
    print(
        f"Validation: {len(validation):,} rows, "
        f"{payload['validation_positives']:,} positives"
    )
    print(f"Constant probability: {payload['predicted_positive_probability']:.10f}")
    print(f"Validation prevalence: {payload['validation_positive_rate']:.10f}")
    print(f"Average precision: {payload['average_precision']:.10f}")
    print(f"ROC AUC: {payload['roc_auc']:.6f}")
    print(f"Log loss: {payload['log_loss']:.10f}")
    print(f"Brier score: {payload['brier_score']:.10f}")
    print(f"Accuracy at 0.5: {payload['accuracy_at_0_5']:.10f}")
    print(f"Metrics: {args.metrics_output}")
    print(f"Model: {args.model_output}")


if __name__ == "__main__":
    main()
