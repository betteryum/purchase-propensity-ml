from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from mlflow import MlflowClient

from purchase_propensity.deployment.artifact import file_sha256
from purchase_propensity.project_paths import project_root
from purchase_propensity.scoring.contracts import SCORING_PROTOCOL
from purchase_propensity.tracking.mlflow_utils import sqlite_tracking_uri

ROOT = project_root()
DEFAULT_RECEIPT = ROOT / "reports" / "phase4" / "batch_scoring_receipt.json"
EXPECTED_OUTPUT_COLUMNS = [
    "visitor_id",
    "cutoff_date",
    "purchase_probability",
    "score_rank",
    "score_rank_fraction",
    "selected_top_1pct",
    "model_name",
    "artifact_sha256",
    "batch_id",
]


def validate_receipt(receipt: dict[str, Any]) -> None:
    expected = {
        "issue": 29,
        "protocol_version": SCORING_PROTOCOL,
        "cutoff_date": "2016-09-05",
        "model_name": "lgbm_r4_stochastic_regularized",
        "artifact_run_id": "bfb130e4d930436ebeacd0404874e409",
        "artifact_sha256": (
            "4e82e81d67d856ca8fc14506c7fc8723caa96a4eb39e0ea2ef341b7f8478c704"
        ),
        "input_rows": 59_752,
        "output_rows": 59_752,
        "selected_top_1pct_rows": 598,
        "labels_included": False,
        "test_accessed": False,
        "evaluation_claim": False,
    }
    for key, expected_value in expected.items():
        if receipt.get(key) != expected_value:
            raise ValueError(
                f"Scoring receipt field {key!r} differs from the contract: "
                f"{receipt.get(key)!r} != {expected_value!r}"
            )
    if receipt.get("output_columns") != EXPECTED_OUTPUT_COLUMNS:
        raise ValueError("Scoring receipt output columns differ from the contract.")
    if receipt.get("git", {}).get("git.dirty") != "false":
        raise ValueError("Scoring evidence was generated from a dirty worktree.")
    if not receipt.get("scoring_run_id") or not receipt.get("batch_id"):
        raise ValueError("Scoring receipt is missing run or batch identity.")


def validate_predictions(frame: pd.DataFrame, receipt: dict[str, Any]) -> None:
    if list(frame.columns) != EXPECTED_OUTPUT_COLUMNS:
        raise ValueError("Prediction file schema differs from the contract.")
    if len(frame) != receipt["output_rows"]:
        raise ValueError("Prediction row count differs from the receipt.")
    if frame[["visitor_id", "cutoff_date"]].duplicated().any():
        raise ValueError("Predictions contain duplicate visitor-cutoff rows.")
    probability = frame["purchase_probability"].to_numpy(dtype=float)
    if not np.isfinite(probability).all():
        raise ValueError("Predictions contain nonfinite probabilities.")
    if ((probability < 0.0) | (probability > 1.0)).any():
        raise ValueError("Predictions contain probabilities outside [0, 1].")
    expected_rank = np.arange(1, len(frame) + 1)
    if not np.array_equal(frame["score_rank"].to_numpy(), expected_rank):
        raise ValueError("Prediction ranks are not consecutive from one.")
    if not frame["purchase_probability"].is_monotonic_decreasing:
        raise ValueError("Predictions are not sorted by descending probability.")
    expected_fraction = expected_rank / len(frame)
    if not np.allclose(
        frame["score_rank_fraction"].to_numpy(),
        expected_fraction,
        rtol=0.0,
        atol=0.0,
    ):
        raise ValueError("Prediction rank fractions are incorrect.")
    selected_count = math.ceil(len(frame) * 0.01)
    expected_selected = expected_rank <= selected_count
    if not np.array_equal(
        frame["selected_top_1pct"].to_numpy(),
        expected_selected,
    ):
        raise ValueError("Top 1% selection flags are incorrect.")
    for column, expected_value in {
        "model_name": receipt["model_name"],
        "artifact_sha256": receipt["artifact_sha256"],
        "batch_id": receipt["batch_id"],
    }.items():
        if set(frame[column]) != {expected_value}:
            raise ValueError(f"Prediction column {column!r} is inconsistent.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the Issue #29 scoring evidence."
    )
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--tracking-uri", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    validate_receipt(receipt)
    input_path = ROOT / receipt["input_path"]
    output_path = ROOT / receipt["output_path"]
    if file_sha256(input_path) != receipt["input_sha256"]:
        raise ValueError("Scoring input SHA-256 differs from the receipt.")
    if file_sha256(output_path) != receipt["output_sha256"]:
        raise ValueError("Prediction output SHA-256 differs from the receipt.")
    frame = pd.read_parquet(output_path)
    validate_predictions(frame, receipt)

    client = MlflowClient(tracking_uri=args.tracking_uri or sqlite_tracking_uri())
    run = client.get_run(receipt["scoring_run_id"])
    required_tags = {
        "phase": "phase-4",
        "issue": "29",
        "run_stage": "batch_scoring_smoke",
        "artifact_run_id": receipt["artifact_run_id"],
        "artifact_sha256": receipt["artifact_sha256"],
        "batch_id": receipt["batch_id"],
        "cutoff_date": receipt["cutoff_date"],
        "test_accessed": "false",
        "evaluation_claim": "false",
        "git.dirty": "false",
    }
    for key, expected_value in required_tags.items():
        if run.data.tags.get(key) != expected_value:
            raise ValueError(f"MLflow tag {key!r} differs from the scoring receipt.")

    print("Issue #29 acceptance checks passed")
    print(f"Run ID: {receipt['scoring_run_id']}")
    print(f"Batch ID: {receipt['batch_id']}")
    print(f"Cutoff: {receipt['cutoff_date']}")
    print(f"Input rows: {receipt['input_rows']:,}")
    print(f"Output rows: {receipt['output_rows']:,}")
    print(f"Selected top 1%: {receipt['selected_top_1pct_rows']:,}")
    print(
        "Probability range: "
        f"[{receipt['minimum_probability']:.8f}, "
        f"{receipt['maximum_probability']:.8f}]"
    )
    print(f"Output SHA-256: {receipt['output_sha256']}")
    print("Labels included: false")
    print("Test accessed: false")
    print("Evaluation claim: false")


if __name__ == "__main__":
    main()
