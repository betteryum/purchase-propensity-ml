from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from purchase_propensity.data.local_snapshot import DEFAULT_MANIFEST, load_local_split
from purchase_propensity.evaluation.classification import evaluate_probability_scores
from purchase_propensity.evaluation.ranking import (
    DEFAULT_TOP_FRACTIONS,
    evaluate_ranking_scores,
)
from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.features.preprocessing import split_model_inputs
from purchase_propensity.models.train_dummy import positive_probabilities
from purchase_propensity.project_paths import project_root

ROOT = project_root()
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_DUMMY_MODEL = ROOT / "artifacts" / "models" / "dummy_prior.joblib"
DEFAULT_LOGISTIC_MODEL = ROOT / "artifacts" / "models" / "logistic_baseline.joblib"
DEFAULT_LIGHTGBM_MODEL = ROOT / "artifacts" / "models" / "lightgbm_baseline.joblib"
DEFAULT_JSON = ROOT / "reports" / "metrics" / "model_scorecard.json"
DEFAULT_SUMMARY = ROOT / "reports" / "metrics" / "model_scorecard.csv"
DEFAULT_WEEKLY = ROOT / "reports" / "metrics" / "model_weekly_topk.csv"


def portable_model_path(path: Path) -> str:
    """Return a shareable model path without exposing a local home directory."""

    resolved = path.resolve()
    repository_root = ROOT.resolve()
    try:
        return resolved.relative_to(repository_root).as_posix()
    except ValueError:
        return path.name


def positive_class_scores(model: Any, X: pd.DataFrame) -> np.ndarray:
    classifier = (
        model.named_steps["classifier"] if hasattr(model, "named_steps") else model
    )
    positive_index = int(np.flatnonzero(classifier.classes_ == 1)[0])
    return model.predict_proba(X)[:, positive_index]


def flatten_summary(model_name: str, result: dict[str, Any]) -> dict[str, Any]:
    probability = result["probability"]
    row = {
        "model": model_name,
        "average_precision": probability["average_precision"],
        "roc_auc": probability["roc_auc"],
        "log_loss": probability["log_loss"],
        "brier_score": probability["brier_score"],
        "scoring_seconds": result["scoring_seconds"],
    }
    for fraction in result["ranking"]["fractions"]:
        label = f"{fraction['top_percent']:g}pct"
        micro = fraction["micro"]
        row[f"precision_at_{label}"] = micro["deterministic_precision"]
        row[f"recall_at_{label}"] = micro["deterministic_recall"]
        row[f"lift_at_{label}"] = micro["deterministic_lift"]
        row[f"expected_precision_at_{label}"] = micro["tie_aware_expected_precision"]
        row[f"expected_recall_at_{label}"] = micro["tie_aware_expected_recall"]
        row[f"expected_lift_at_{label}"] = micro["tie_aware_expected_lift"]
    return row


def weekly_rows(model_name: str, result: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"model": model_name, **weekly}
        for fraction in result["ranking"]["fractions"]
        for weekly in fraction["by_cutoff"]
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate saved baselines under one probability and Top-K protocol."
    )
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dummy-model", type=Path, default=DEFAULT_DUMMY_MODEL)
    parser.add_argument("--logistic-model", type=Path, default=DEFAULT_LOGISTIC_MODEL)
    parser.add_argument("--lightgbm-model", type=Path, default=DEFAULT_LIGHTGBM_MODEL)
    parser.add_argument("--json-output", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--weekly-output", type=Path, default=DEFAULT_WEEKLY)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = load_feature_contract(args.contract)
    print("Loading complete validation data once ...")
    validation = load_local_split(
        "validation",
        contract,
        columns=contract.download_columns,
        manifest_path=args.manifest,
    )
    inputs = split_model_inputs(validation, contract, expected_split="validation")
    model_paths = {
        "dummy_prior": args.dummy_model,
        "logistic_baseline": args.logistic_model,
        "lightgbm_baseline": args.lightgbm_model,
    }

    results: dict[str, Any] = {}
    summary: list[dict[str, Any]] = []
    weekly: list[dict[str, Any]] = []
    for model_name, path in model_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Saved model does not exist: {path}")
        print(f"Scoring {model_name} ...")
        model = joblib.load(path)
        started = time.perf_counter()
        scores = (
            positive_probabilities(model, len(inputs.y))
            if model_name == "dummy_prior"
            else positive_class_scores(model, inputs.X)
        )
        result = {
            "model_path": portable_model_path(path),
            "scoring_seconds": float(time.perf_counter() - started),
            "probability": evaluate_probability_scores(
                inputs.metadata, inputs.y, scores
            ),
            "ranking": evaluate_ranking_scores(
                inputs.metadata,
                inputs.y,
                scores,
                top_fractions=DEFAULT_TOP_FRACTIONS,
            ),
        }
        results[model_name] = result
        summary.append(flatten_summary(model_name, result))
        weekly.extend(weekly_rows(model_name, result))

    payload = {
        "run_type": "unified_validation_scorecard",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "contract_version": contract.version,
        "source_table": contract.full_table_name,
        "evaluation_split": "validation",
        "test_accessed": False,
        "top_fractions": list(DEFAULT_TOP_FRACTIONS),
        "models": results,
    }
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    summary_frame = pd.DataFrame(summary)
    summary_frame.to_csv(args.summary_output, index=False)
    pd.DataFrame(weekly).to_csv(args.weekly_output, index=False)

    display_columns = [
        "model",
        "average_precision",
        "roc_auc",
        "log_loss",
        "expected_precision_at_1pct",
        "expected_recall_at_1pct",
        "expected_lift_at_1pct",
    ]
    print("\nUnified validation scorecard")
    print(summary_frame[display_columns].to_string(index=False))
    print(f"\nJSON: {args.json_output}")
    print(f"Summary CSV: {args.summary_output}")
    print(f"Weekly Top-K CSV: {args.weekly_output}")


if __name__ == "__main__":
    main()
