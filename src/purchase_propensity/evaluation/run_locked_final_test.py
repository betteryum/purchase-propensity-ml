from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
import yaml

from purchase_propensity.data.download_bigquery import sha256_file
from purchase_propensity.data.local_snapshot import (
    DEFAULT_MANIFEST,
    read_manifest,
    validate_manifest,
)
from purchase_propensity.evaluation.classification import evaluate_probability_scores
from purchase_propensity.evaluation.ranking import evaluate_ranking_scores
from purchase_propensity.experiments.run_regularized_lightgbm import modeling_contract
from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.features.preprocessing import split_model_inputs
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    build_run_metrics,
    configure_tracking,
    git_metadata,
)

ROOT = project_root()
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_CONFIG = ROOT / "configs" / "phase3_final_test.yaml"
DEFAULT_SELECTION_MANIFEST = ROOT / "reports" / "metrics" / "final_model_manifest.json"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "final_test"
DEFAULT_RECEIPT = DEFAULT_OUTPUT_DIR / "final_test_access_receipt.json"
DEFAULT_METRICS = DEFAULT_OUTPUT_DIR / "final_test_metrics.json"
DEFAULT_WEEKLY = DEFAULT_OUTPUT_DIR / "final_test_weekly_metrics.csv"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(path)


def claim_once(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as output:
            json.dump(payload, output, indent=2, sort_keys=True)
            output.write("\n")
    except FileExistsError as error:
        raise RuntimeError(
            f"Final test access was already claimed: {path}. "
            "Do not delete the receipt or rerun. Inspect the recorded attempt."
        ) from error


def download_model_artifact(client: Any, run_id: str) -> tuple[Any, Path, str]:
    artifact_root = Path(client.download_artifacts(run_id, "model"))
    files = sorted(artifact_root.rglob("*.joblib"))
    require(
        len(files) == 1, f"Expected one selected joblib artifact; found {len(files)}."
    )
    return joblib.load(files[0]), files[0], sha256_file(files[0])


def load_authorized_test(
    *,
    contract: Any,
    model_contract: Any,
    manifest_path: Path,
    root: Path,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    manifest = read_manifest(manifest_path)
    validate_manifest(manifest, contract)
    records = sorted(
        (row for row in manifest["files"] if row["split"] == "test"),
        key=lambda row: row["cutoff_date"],
    )
    require(records, "The test snapshot is not materialized in the local manifest.")
    require(
        sum(int(row["rows"]) for row in records)
        == contract.expected_split_rows["test"],
        "Test manifest row count mismatch.",
    )
    require(
        sum(int(row["positives"]) for row in records)
        == contract.expected_split_positives["test"],
        "Test manifest positive count mismatch.",
    )
    frames = []
    for record in records:
        path = root / record["relative_path"]
        require(path.exists(), f"Missing test parquet: {path}")
        require(
            sha256_file(path) == record["sha256"],
            f"Test snapshot hash mismatch: {path}",
        )
        frame = pd.read_parquet(path, columns=list(model_contract.download_columns))
        require(len(frame) == int(record["rows"]), f"Test parquet row mismatch: {path}")
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    require(
        len(result) == contract.expected_split_rows["test"],
        "Loaded test row count mismatch.",
    )
    require(
        int(result[contract.target].sum()) == contract.expected_split_positives["test"],
        "Loaded test positive count mismatch.",
    )
    require(
        set(result[contract.split_column].unique()) == {"test"},
        "Loaded test split marker mismatch.",
    )
    return result, records


def degradation(
    test_metrics: dict[str, float], validation: dict[str, Any]
) -> dict[str, float]:
    mapping = {
        "average_precision": "validation_average_precision",
        "roc_auc": "validation_roc_auc",
        "log_loss": "validation_log_loss",
        "brier_score": "validation_brier_score",
        "expected_lift_at_1pct": "validation_expected_lift_at_1pct",
        "weekly_min_expected_lift_at_1pct": "weekly_min_expected_lift_at_1pct",
    }
    output = {}
    for short, test_name in mapping.items():
        baseline = float(validation[short])
        value = float(test_metrics[test_name])
        output[f"{short}_test_minus_validation"] = value - baseline
        output[f"{short}_test_to_validation_ratio"] = value / baseline
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the one-time locked Issue #26 test evaluation."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument(
        "--selection-manifest", type=Path, default=DEFAULT_SELECTION_MANIFEST
    )
    parser.add_argument("--snapshot-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--metrics-output", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--weekly-output", type=Path, default=DEFAULT_WEEKLY)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    frozen = config["frozen_model"]
    auth = config["authorization"]
    require(
        os.environ.get(auth["environment_variable"]) == auth["required_value"],
        "Explicit final-test authorization is missing.",
    )
    require(
        frozen["evaluation_mode"] == "frozen_train_only_artifact_no_refit",
        "Refitting is forbidden in Issue #26.",
    )
    require(
        config["reporting"]["post_test_tuning_allowed"] is False,
        "Post-test tuning must be disabled.",
    )
    git = git_metadata()
    require(
        git["git.dirty"] == "false", "Final test requires a clean committed worktree."
    )
    selection = json.loads(args.selection_manifest.read_text(encoding="utf-8"))
    require(
        selection["selected_model_name"] == frozen["model_name"],
        "Frozen model name drift.",
    )
    require(
        selection["selected_source_run_id"] == frozen["source_run_id"],
        "Frozen source run drift.",
    )
    require(
        selection["selection_decision_run_id"] == frozen["selection_decision_run_id"],
        "Selection decision run drift.",
    )
    require(
        selection["selected_model_uri"] == frozen["model_uri"],
        "Frozen model URI drift.",
    )
    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )
    source = client.get_run(frozen["source_run_id"])
    decision = client.get_run(frozen["selection_decision_run_id"])
    for label, run in [("source", source), ("selection", decision)]:
        require(
            run.data.tags.get("record_status") == "current",
            f"Frozen {label} run is not current.",
        )
        require(
            run.data.tags.get("test_accessed") == "false",
            f"Frozen {label} run already accessed test.",
        )
    validation_names = {
        "average_precision": "validation_average_precision",
        "roc_auc": "validation_roc_auc",
        "log_loss": "validation_log_loss",
        "brier_score": "validation_brier_score",
        "expected_lift_at_1pct": "validation_expected_lift_at_1pct",
        "weekly_min_expected_lift_at_1pct": "weekly_min_expected_lift_at_1pct",
    }
    live_validation = {
        name: float(source.data.metrics[metric])
        for name, metric in validation_names.items()
    }
    for name, value in live_validation.items():
        require(
            abs(value - float(config["validation_benchmark"][name])) < 0.0005,
            f"Frozen validation benchmark drift: {name}.",
        )
    live_validation.update(
        {
            "rows": int(source.data.metrics["validation_rows"]),
            "positives": int(source.data.metrics["validation_positives"]),
            "positive_rate": float(source.data.metrics["validation_positive_rate"]),
        }
    )
    existing = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="tags.issue = '26' AND tags.record_status = 'current'",
        max_results=10,
    )
    require(not existing, "A current Issue #26 final-test run already exists.")
    started = {
        "protocol_version": config["version"],
        "issue": 26,
        "status": "started",
        "attempt": 1,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "git": git,
        "source_run_id": frozen["source_run_id"],
        "selection_decision_run_id": frozen["selection_decision_run_id"],
        "test_accessed": True,
    }
    claim_once(args.receipt, started)
    try:
        contract = load_feature_contract(args.contract)
        model_contract = modeling_contract(
            contract, config["representation"]["drop_features"]
        )
        pipeline, _model_path, model_sha256 = download_model_artifact(
            client, frozen["source_run_id"]
        )
        test_frame, snapshot_records = load_authorized_test(
            contract=contract,
            model_contract=model_contract,
            manifest_path=args.snapshot_manifest,
            root=ROOT,
        )
        inputs = split_model_inputs(test_frame, model_contract, expected_split="test")
        scoring_started = time.perf_counter()
        probabilities = pipeline.predict_proba(inputs.X)[:, 1]
        scoring_seconds = time.perf_counter() - scoring_started
        probability = evaluate_probability_scores(
            inputs.metadata, inputs.y, probabilities
        )
        ranking = evaluate_ranking_scores(
            inputs.metadata,
            inputs.y,
            probabilities,
            top_fractions=tuple(
                float(value) for value in config["reporting"]["top_fractions"]
            ),
        )
        result = {
            "probability": probability,
            "ranking": ranking,
            "scoring_seconds": scoring_seconds,
        }
        flat = build_run_metrics(result)
        expected = config["expected_test"]
        require(
            int(flat["validation_rows"]) == int(expected["rows"]),
            "Final test row count mismatch.",
        )
        require(
            int(flat["validation_positives"]) == int(expected["positives"]),
            "Final test positive count mismatch.",
        )
        cutoff_rows = probability["by_cutoff"]
        require(
            len(cutoff_rows) == int(expected["cutoff_count"]),
            "Final test cutoff count mismatch.",
        )
        require(
            cutoff_rows[0]["cutoff_date"] == str(expected["first_cutoff"]),
            "Final test first cutoff mismatch.",
        )
        require(
            cutoff_rows[-1]["cutoff_date"] == str(expected["last_cutoff"]),
            "Final test last cutoff mismatch.",
        )
        comparisons = degradation(flat, live_validation)
        payload = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "issue": 26,
            "protocol_version": config["version"],
            "model_name": frozen["model_name"],
            "source_run_id": frozen["source_run_id"],
            "selection_decision_run_id": frozen["selection_decision_run_id"],
            "model_uri": frozen["model_uri"],
            "model_sha256": model_sha256,
            "evaluation_mode": frozen["evaluation_mode"],
            "test_accessed": True,
            "post_test_tuning_allowed": False,
            "snapshot_files": snapshot_records,
            "test": result,
            "validation_benchmark": live_validation,
            "test_vs_validation": comparisons,
        }
        write_json(args.metrics_output, payload)
        weekly_rows = next(
            row for row in ranking["fractions"] if row["top_percent"] == 1.0
        )["by_cutoff"]
        args.weekly_output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(weekly_rows).to_csv(args.weekly_output, index=False)
        tags = {
            "project": "purchase-propensity-ml",
            "phase": "phase-3",
            "issue": "26",
            "run_stage": "one_time_final_test",
            "model_name": frozen["model_name"],
            "source_model_run_id": frozen["source_run_id"],
            "selection_decision_run_id": frozen["selection_decision_run_id"],
            "evaluation_split": "test",
            "test_accessed": "true",
            "one_time_access": "true",
            "post_test_tuning_allowed": "false",
            "record_status": "current",
            **git,
        }
        with mlflow.start_run(run_name="locked_final_test_r4", tags=tags) as run:
            final_run_id = run.info.run_id
            mlflow.log_params(
                {
                    "model_uri": frozen["model_uri"],
                    "model_sha256": model_sha256,
                    "evaluation_mode": frozen["evaluation_mode"],
                    "selected_tree_count": frozen["selected_tree_count"],
                    "feature_windows": config["representation"]["feature_windows"],
                    "probability_representation": config["representation"][
                        "probability_representation"
                    ],
                }
            )
            mlflow.log_metrics(
                {
                    f"test_{key.removeprefix('validation_')}": value
                    for key, value in flat.items()
                }
            )
            mlflow.log_metrics(comparisons)
            mlflow.log_artifact(str(args.config), artifact_path="final_test")
            mlflow.log_artifact(str(args.metrics_output), artifact_path="final_test")
            mlflow.log_artifact(str(args.weekly_output), artifact_path="final_test")
            completed = {
                **started,
                "status": "completed",
                "completed_at_utc": datetime.now(UTC).isoformat(),
                "final_test_run_id": final_run_id,
                "model_sha256": model_sha256,
                "metrics_path": str(args.metrics_output.relative_to(ROOT)),
            }
            write_json(args.receipt, completed)
            mlflow.log_artifact(str(args.receipt), artifact_path="final_test")
        print("Issue #26 one-time final test evaluation completed")
        print(f"Final test run: {final_run_id}")
        print(
            f"Rows={int(flat['validation_rows']):,} positives={int(flat['validation_positives']):,}"
        )
        print(
            f"AP={flat['validation_average_precision']:.6f} "
            f"ROC_AUC={flat['validation_roc_auc']:.6f} "
            f"log_loss={flat['validation_log_loss']:.6f} "
            f"Brier={flat['validation_brier_score']:.6f}"
        )
        print(
            f"Lift@1%={flat['validation_expected_lift_at_1pct']:.3f} "
            f"weekly-min={flat['weekly_min_expected_lift_at_1pct']:.3f}"
        )
        print("TEST IS NOW CONSUMED. Do not tune or rerun.")
    except Exception as error:
        failed = {
            **started,
            "status": "failed",
            "failed_at_utc": datetime.now(UTC).isoformat(),
            "error_type": type(error).__name__,
            "error_message": str(error),
        }
        write_json(args.receipt, failed)
        raise


if __name__ == "__main__":
    main()
