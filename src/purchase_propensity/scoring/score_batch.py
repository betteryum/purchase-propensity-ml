from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from purchase_propensity.deployment.artifact import (
    UnifiedModelArtifact,
    file_sha256,
    load_unified_artifact,
)
from purchase_propensity.project_paths import project_root
from purchase_propensity.scoring.contracts import (
    SCORING_PROTOCOL,
    SMOKE_INPUT_PROTOCOL,
    canonical_fingerprint,
    read_json,
    read_scoring_config,
)
from purchase_propensity.tracking.mlflow_utils import (
    configure_tracking,
    git_metadata,
)

ROOT = project_root()
DEFAULT_CONFIG = ROOT / "configs" / "phase4_scoring.yaml"


def validate_artifact_receipt(
    receipt: dict[str, Any],
    config: dict[str, Any],
) -> None:
    artifact_config = config["artifact"]
    expected = {
        "issue": 28,
        "protocol_version": artifact_config["expected_format"],
        "model_name": artifact_config["expected_model_name"],
        "artifact_run_id": artifact_config["expected_artifact_run_id"],
        "artifact_sha256": artifact_config["expected_artifact_sha256"],
        "test_accessed": False,
        "evaluation_claim": False,
    }
    for key, expected_value in expected.items():
        if receipt.get(key) != expected_value:
            raise ValueError(
                f"Artifact receipt field {key!r} differs from the scoring "
                f"contract: {receipt.get(key)!r} != {expected_value!r}"
            )


def validate_input_receipt(
    receipt: dict[str, Any],
    *,
    input_path: Path,
    expected_cutoff: str,
) -> None:
    expected = {
        "protocol_version": SMOKE_INPUT_PROTOCOL,
        "source_split": "train",
        "source_cutoff": expected_cutoff,
        "labels_included": False,
        "test_accessed": False,
    }
    for key, expected_value in expected.items():
        if receipt.get(key) != expected_value:
            raise ValueError(
                f"Input receipt field {key!r} differs from the smoke "
                f"contract: {receipt.get(key)!r} != {expected_value!r}"
            )
    if receipt.get("input_sha256") != file_sha256(input_path):
        raise ValueError("Scoring input SHA-256 differs from its receipt.")


def validate_scoring_input(
    frame: pd.DataFrame,
    artifact: UnifiedModelArtifact,
    config: dict[str, Any],
    *,
    expected_cutoff: str,
) -> pd.DataFrame:
    contract = config["input_contract"]
    identifier = contract["identifier_column"]
    cutoff_column = contract["cutoff_column"]
    expected_columns = [identifier, cutoff_column, *artifact.raw_features]
    missing = set(expected_columns) - set(frame.columns)
    unexpected = set(frame.columns) - set(expected_columns)
    if missing or unexpected:
        raise ValueError(
            f"Scoring input schema mismatch. Missing={sorted(missing)}; "
            f"unexpected={sorted(unexpected)}"
        )
    forbidden = set(contract["forbidden_columns"]) & set(frame.columns)
    if forbidden:
        raise ValueError(
            f"Scoring input contains forbidden columns: {sorted(forbidden)}"
        )
    if frame.empty:
        raise ValueError("Scoring input cannot be empty.")
    if frame[identifier].isna().any():
        raise ValueError("Scoring input visitor IDs contain missing values.")
    visitor_ids = frame[identifier].astype("string")
    if visitor_ids.str.strip().eq("").any():
        raise ValueError("Scoring input visitor IDs contain empty values.")
    cutoff_dates = pd.to_datetime(frame[cutoff_column], errors="raise").dt.date
    expected_date = date.fromisoformat(expected_cutoff)
    if set(cutoff_dates) != {expected_date}:
        raise ValueError(
            "Scoring input must contain exactly the requested cutoff date."
        )
    duplicated = pd.DataFrame(
        {identifier: visitor_ids, cutoff_column: cutoff_dates}
    ).duplicated([identifier, cutoff_column])
    if duplicated.any():
        raise ValueError(
            f"Scoring input contains {int(duplicated.sum())} duplicate "
            "visitor-cutoff rows."
        )
    for column in artifact.metadata["numeric_features"]:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise TypeError(f"Numeric feature {column!r} has a nonnumeric dtype.")
        values = frame[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Numeric feature {column!r} contains infinity.")
    prepared = frame.loc[:, expected_columns].copy()
    prepared[identifier] = visitor_ids
    prepared[cutoff_column] = cutoff_dates
    return prepared


def build_batch_id(
    *,
    input_sha256: str,
    artifact_sha256: str,
    cutoff_date: str,
) -> str:
    return canonical_fingerprint(
        {
            "protocol": SCORING_PROTOCOL,
            "input_sha256": input_sha256,
            "artifact_sha256": artifact_sha256,
            "cutoff_date": cutoff_date,
        }
    )[:24]


def build_ranked_predictions(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    *,
    model_name: str,
    artifact_sha256: str,
    batch_id: str,
    top_fraction: float,
) -> pd.DataFrame:
    if probabilities.shape != (len(frame),):
        raise ValueError(
            f"Probability shape {probabilities.shape} does not match "
            f"{len(frame)} input rows."
        )
    if not np.isfinite(probabilities).all():
        raise ValueError("Batch probabilities contain NaN or infinity.")
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ValueError("Batch probabilities fall outside [0, 1].")
    output = pd.DataFrame(
        {
            "visitor_id": frame["visitor_id"].astype("string"),
            "cutoff_date": frame["cutoff_date"],
            "purchase_probability": probabilities.astype(float),
        }
    )
    output = output.sort_values(
        ["purchase_probability", "visitor_id"],
        ascending=[False, True],
        kind="mergesort",
        ignore_index=True,
    )
    output["score_rank"] = np.arange(1, len(output) + 1, dtype=np.int64)
    output["score_rank_fraction"] = output["score_rank"] / len(output)
    selected_count = math.ceil(len(output) * top_fraction)
    output["selected_top_1pct"] = output["score_rank"] <= selected_count
    output["model_name"] = model_name
    output["artifact_sha256"] = artifact_sha256
    output["batch_id"] = batch_id
    return output


def atomic_parquet_write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".parquet",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        frame.to_parquet(temporary_path, index=False)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score one label-free visitor-cutoff batch."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--input-receipt", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--receipt", type=Path, default=None)
    parser.add_argument("--cutoff-date", default=None)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = read_scoring_config(config_path)
    smoke = config["smoke_batch"]
    input_path = (args.input or ROOT / smoke["input_path"]).resolve()
    input_receipt_path = (
        args.input_receipt or ROOT / smoke["input_receipt_path"]
    ).resolve()
    output_path = (
        args.output or ROOT / config["outputs"]["predictions_path"]
    ).resolve()
    receipt_path = (args.receipt or ROOT / config["outputs"]["receipt_path"]).resolve()
    cutoff_date = args.cutoff_date or str(smoke["cutoff_date"])
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Use --overwrite explicitly."
        )

    git_tags = git_metadata(ROOT)
    if (
        config["tracking"]["require_clean_git"]
        and git_tags["git.dirty"] != "false"
        and not args.allow_dirty
    ):
        raise RuntimeError(
            "Final Issue #29 evidence requires a clean Git worktree. "
            "Commit the implementation before scoring."
        )

    artifact_receipt = read_json(ROOT / config["artifact"]["receipt_path"])
    validate_artifact_receipt(artifact_receipt, config)
    artifact = load_unified_artifact(
        ROOT / artifact_receipt["artifact_path"],
        expected_sha256=artifact_receipt["artifact_sha256"],
    )
    input_receipt = read_json(input_receipt_path)
    validate_input_receipt(
        input_receipt,
        input_path=input_path,
        expected_cutoff=cutoff_date,
    )
    frame = pd.read_parquet(input_path)
    frame = validate_scoring_input(
        frame,
        artifact,
        config,
        expected_cutoff=cutoff_date,
    )
    input_sha256 = file_sha256(input_path)
    batch_id = build_batch_id(
        input_sha256=input_sha256,
        artifact_sha256=artifact_receipt["artifact_sha256"],
        cutoff_date=cutoff_date,
    )

    started = time.perf_counter()
    probabilities = artifact.predict_proba(frame)
    output = build_ranked_predictions(
        frame,
        probabilities,
        model_name=artifact_receipt["model_name"],
        artifact_sha256=artifact_receipt["artifact_sha256"],
        batch_id=batch_id,
        top_fraction=float(config["ranking"]["top_fraction"]),
    )
    scoring_seconds = time.perf_counter() - started
    atomic_parquet_write(output, output_path)
    output_sha256 = file_sha256(output_path)
    selected_count = int(output["selected_top_1pct"].sum())

    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri,
        experiment_name=config["tracking"]["experiment_name"],
    )
    client.set_experiment_tag(experiment_id, "stage", "pipeline")
    client.set_experiment_tag(experiment_id, "issue", "29")
    tags = {
        "project": "purchase-propensity-ml",
        "phase": "phase-4",
        "issue": "29",
        "run_stage": "batch_scoring_smoke",
        "model_name": artifact_receipt["model_name"],
        "artifact_run_id": artifact_receipt["artifact_run_id"],
        "artifact_sha256": artifact_receipt["artifact_sha256"],
        "scoring_protocol": SCORING_PROTOCOL,
        "batch_id": batch_id,
        "cutoff_date": cutoff_date,
        "test_accessed": "false",
        "evaluation_claim": "false",
        **git_tags,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with mlflow.start_run(
        run_name="phase4_batch_scoring_smoke",
        tags=tags,
    ) as run:
        receipt = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "issue": 29,
            "protocol_version": SCORING_PROTOCOL,
            "scoring_run_id": run.info.run_id,
            "batch_id": batch_id,
            "cutoff_date": cutoff_date,
            "model_name": artifact_receipt["model_name"],
            "artifact_run_id": artifact_receipt["artifact_run_id"],
            "artifact_sha256": artifact_receipt["artifact_sha256"],
            "input_path": input_path.relative_to(ROOT).as_posix(),
            "input_receipt_path": input_receipt_path.relative_to(ROOT).as_posix(),
            "input_sha256": input_sha256,
            "input_rows": len(frame),
            "input_columns": list(frame.columns),
            "output_path": output_path.relative_to(ROOT).as_posix(),
            "output_sha256": output_sha256,
            "output_rows": len(output),
            "output_columns": list(output.columns),
            "selected_top_1pct_rows": selected_count,
            "minimum_probability": float(output["purchase_probability"].min()),
            "maximum_probability": float(output["purchase_probability"].max()),
            "scoring_seconds": float(scoring_seconds),
            "git": git_tags,
            "labels_included": False,
            "test_accessed": False,
            "evaluation_claim": False,
        }
        receipt_path.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        mlflow.log_params(
            {
                "batch_id": batch_id,
                "cutoff_date": cutoff_date,
                "artifact_sha256": artifact_receipt["artifact_sha256"],
                "input_rows": len(frame),
                "input_feature_count": len(artifact.raw_features),
                "top_fraction": config["ranking"]["top_fraction"],
            }
        )
        mlflow.log_metrics(
            {
                "scoring_seconds": scoring_seconds,
                "output_rows": float(len(output)),
                "selected_top_1pct_rows": float(selected_count),
                "minimum_probability": receipt["minimum_probability"],
                "maximum_probability": receipt["maximum_probability"],
            }
        )
        mlflow.log_artifact(str(config_path), artifact_path="scoring")
        mlflow.log_artifact(str(receipt_path), artifact_path="scoring")
        mlflow.log_artifact(str(output_path), artifact_path="predictions")

    print("Issue #29 batch scoring completed")
    print(f"MLflow run: {receipt['scoring_run_id']}")
    print(f"Batch ID: {batch_id}")
    print(f"Cutoff: {cutoff_date}")
    print(f"Input rows: {len(frame):,}")
    print(f"Output rows: {len(output):,}")
    print(f"Selected top 1%: {selected_count:,}")
    print(f"Scoring seconds: {scoring_seconds:.3f}")
    print(f"Predictions: {output_path}")
    print(f"Receipt: {receipt_path}")
    print("Labels included: false")
    print("Test accessed: false")
    print("Evaluation claim: false")


if __name__ == "__main__":
    main()
