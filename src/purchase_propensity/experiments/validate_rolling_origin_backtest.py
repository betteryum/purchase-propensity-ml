from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from purchase_propensity.experiments.run_rolling_origin_backtest import (
    DEFAULT_CONFIG,
    DEFAULT_CONTRACT,
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT_DIR,
    SCORE_METRICS,
    build_fold_plans,
    difference_rows,
    load_yaml,
    scorecard_row,
    summary_rows,
    validate_protocol,
    validate_train_only_manifest,
)
from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    configure_tracking,
    file_sha256,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(left: Any, right: Any, *, message: str) -> None:
    require(
        math.isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-12),
        message,
    )


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required evidence does not exist: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_result(
    result: dict[str, Any],
    plan: dict[str, Any],
    config: dict[str, Any],
) -> None:
    model_key = result["model_key"]
    require(model_key in {"logistic", "r4"}, "Unexpected model key.")
    model = config["models"][model_key]
    require(result["protocol_version"] == config["version"], "Protocol drift.")
    require(result["issue"] == 56, "Result is not bound to Issue #56.")
    require(result["phase"] == "phase-3a", "Result phase mismatch.")
    require(
        result["experiment_family"] == "rolling_origin_backtest",
        "Result experiment-family mismatch.",
    )
    require(result["test_accessed"] is False, "Result reports test access.")
    require(
        result["may_change_final_selection"] is False,
        "Result permits reopening model selection.",
    )
    require(result["model_name"] == model["model_name"], "Model-name drift.")
    require(
        result["approved_source_run_id"] == model["approved_source_run_id"],
        "Approved source-run drift.",
    )
    if model_key == "r4":
        require(result["selected_tree_count"] == 168, "R4 tree-count drift.")
        require(result["random_state"] == 42, "R4 seed drift.")
    else:
        require(result["selected_tree_count"] is None, "Unexpected Logistic trees.")
        require(result["random_state"] is None, "Unexpected Logistic seed.")
    require(result["fold_id"] == plan["fold_id"], "Fold ID mismatch.")
    require(
        result["training_cutoffs"] == plan["training_cutoffs"],
        "Expanding training cutoffs differ from protocol.",
    )
    require(
        result["preprocessor_fit_cutoffs"] == plan["training_cutoffs"],
        "Preprocessor was not fit only on fold training cutoffs.",
    )
    require(
        result["purged_cutoffs"] == plan["purged_cutoffs"],
        "Purge cutoffs differ from protocol.",
    )
    require(
        result["evaluation_cutoffs"] == plan["evaluation_cutoffs"],
        "Evaluation cutoffs differ from protocol.",
    )
    for name in [
        "train_rows",
        "train_positives",
        "purged_rows",
        "purged_positives",
        "evaluation_rows",
        "evaluation_positives",
    ]:
        require(int(result[name]) == int(plan[name]), f"{name} mismatch.")
    require(
        result["preprocessor_fit_rows"] == result["train_rows"],
        "Preprocessor fit-row count differs from fold training rows.",
    )
    require(
        result["model_parameters"] == model["parameters"],
        "Logged model parameters differ from the frozen protocol.",
    )
    require(
        result["representation"] == model["representation"],
        "Logged representation differs from the frozen protocol.",
    )
    require(
        int(result["transformed_feature_count"]) > int(result["raw_feature_count"]),
        "Preprocessing did not produce the expected expanded feature space.",
    )
    expected_raw = 25 if model_key == "logistic" else 24
    require(
        int(result["raw_feature_count"]) == expected_raw,
        "Raw feature count differs from the approved representation.",
    )
    require(
        len(result["probability_evaluation"]["by_cutoff"]) == 4,
        "Probability evidence does not contain all four evaluation weeks.",
    )
    one_percent = result["ranking_evaluation"]["fractions"]
    require(len(one_percent) == 1, "Ranking evidence must contain top 1% only.")
    require(
        float(one_percent[0]["top_fraction"]) == 0.01,
        "Ranking evidence uses the wrong capacity.",
    )
    require(
        len(one_percent[0]["by_cutoff"]) == 4,
        "Ranking evidence does not contain all four evaluation weeks.",
    )
    for name in SCORE_METRICS:
        require(math.isfinite(float(result[name])), f"Non-finite metric: {name}.")
    for name in [
        "average_precision",
        "roc_auc",
        "precision_at_1pct",
        "recall_at_1pct",
    ]:
        require(0 <= float(result[name]) <= 1, f"Metric outside [0,1]: {name}.")
    require(float(result["log_loss"]) >= 0, "Log loss must be non-negative.")
    require(float(result["brier_score"]) >= 0, "Brier score must be non-negative.")
    require(float(result["lift_at_1pct"]) >= 0, "Lift must be non-negative.")
    require(bool(result.get("mlflow_run_id")), "MLflow run ID is missing.")


def _validate_csv_outputs(
    results: list[dict[str, Any]],
    differences: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    *,
    output_dir: Path,
) -> None:
    scorecard = pd.read_csv(output_dir / "rolling_origin_fold_scorecard.csv")
    difference_frame = pd.read_csv(output_dir / "rolling_origin_fold_differences.csv")
    summary_frame = pd.read_csv(output_dir / "rolling_origin_summary.csv")
    weekly = pd.read_csv(output_dir / "rolling_origin_weekly_metrics.csv")
    require(len(scorecard) == 8, "Fold scorecard must contain eight rows.")
    require(
        not scorecard.duplicated(["fold_id", "model_key"]).any(),
        "Fold scorecard contains duplicate model-fold rows.",
    )
    require(len(difference_frame) == 4, "Difference table must contain four rows.")
    require(len(weekly) == 32, "Weekly evidence must contain 32 rows.")
    require(
        not weekly.duplicated(["fold_id", "model_key", "cutoff_date"]).any(),
        "Weekly evidence contains duplicate rows.",
    )

    expected_scorecard = pd.DataFrame([scorecard_row(row) for row in results])
    expected_scorecard = expected_scorecard.sort_values(
        ["fold_id", "model_key"]
    ).reset_index(drop=True)
    actual_scorecard = scorecard.sort_values(["fold_id", "model_key"]).reset_index(
        drop=True
    )
    require(
        list(actual_scorecard.columns) == list(expected_scorecard.columns),
        "Fold scorecard columns differ from the JSON evidence.",
    )
    for column in expected_scorecard.columns:
        if pd.api.types.is_numeric_dtype(expected_scorecard[column]):
            require(
                np.allclose(
                    actual_scorecard[column].astype(float),
                    expected_scorecard[column].astype(float),
                    rtol=1e-10,
                    atol=1e-12,
                ),
                f"Fold scorecard numeric mismatch: {column}.",
            )
        else:
            require(
                actual_scorecard[column].astype(str).tolist()
                == expected_scorecard[column].astype(str).tolist(),
                f"Fold scorecard text mismatch: {column}.",
            )

    expected_differences = (
        pd.DataFrame(differences).sort_values("fold_id").reset_index(drop=True)
    )
    actual_differences = difference_frame.sort_values("fold_id").reset_index(drop=True)
    require(
        list(actual_differences.columns) == list(expected_differences.columns),
        "Difference CSV columns differ from JSON evidence.",
    )
    for metric in SCORE_METRICS:
        require(
            np.allclose(
                actual_differences[metric],
                expected_differences[metric],
                rtol=1e-10,
                atol=1e-12,
            ),
            f"Difference CSV mismatch: {metric}.",
        )

    expected_summary = (
        pd.DataFrame(summaries)
        .sort_values(["subject_type", "subject", "metric"])
        .reset_index(drop=True)
    )
    actual_summary = summary_frame.sort_values(
        ["subject_type", "subject", "metric"]
    ).reset_index(drop=True)
    require(
        len(actual_summary) == len(expected_summary),
        "Summary CSV row count differs from JSON evidence.",
    )
    for name in ["mean", "sample_sd", "min", "max"]:
        require(
            np.allclose(
                actual_summary[name],
                expected_summary[name],
                rtol=1e-10,
                atol=1e-12,
            ),
            f"Summary CSV mismatch: {name}.",
        )


def _validate_mlflow(
    results: list[dict[str, Any]],
    registry: dict[str, Any],
    *,
    experiment: str,
    tracking_uri: str | None,
    manifest_sha256: str,
) -> None:
    client, experiment_id = configure_tracking(
        tracking_uri=tracking_uri, experiment_name=experiment
    )
    require(registry["test_accessed"] is False, "Registry reports test access.")
    require(len(registry["runs"]) == 8, "Registry must contain eight runs.")
    registry_map = {
        (int(row["fold_id"]), row["model_key"]): row for row in registry["runs"]
    }
    require(len(registry_map) == 8, "Registry contains duplicate model-fold keys.")
    for result in results:
        key = (int(result["fold_id"]), result["model_key"])
        require(key in registry_map, f"Registry is missing {key}.")
        row = registry_map[key]
        require(
            row["run_id"] == result["mlflow_run_id"],
            f"Registry run ID mismatch for {key}.",
        )
        run = client.get_run(row["run_id"])
        tags = run.data.tags
        expected_tags = {
            "phase": "phase-3a",
            "issue": "56",
            "experiment_family": "rolling_origin_backtest",
            "model_name": result["model_name"],
            "fold_id": str(result["fold_id"]),
            "evaluation_split": "train_backtest",
            "test_accessed": "false",
            "selection_eligible": "false",
            "may_change_final_selection": "false",
            "record_status": "current",
            "protocol_version": result["protocol_version"],
            "data_manifest_sha256": manifest_sha256,
            "experiment_fingerprint": result["experiment_fingerprint"],
            "git.dirty": "false",
        }
        for name, expected in expected_tags.items():
            require(tags.get(name) == expected, f"MLflow tag mismatch: {name}.")
        require(tags.get("git.commit") not in {None, "unknown"}, "Git commit missing.")
        for name, expected in {
            **{metric: result[metric] for metric in SCORE_METRICS},
            "evaluation_rows": result["evaluation_rows"],
            "evaluation_positives": result["evaluation_positives"],
        }.items():
            close(
                run.data.metrics[name],
                expected,
                message=f"MLflow metric mismatch: {key} {name}.",
            )
        current = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=(
                f"tags.experiment_fingerprint = '{result['experiment_fingerprint']}'"
            ),
            max_results=20,
        )
        current = [
            item for item in current if item.data.tags.get("record_status") == "current"
        ]
        require(
            len(current) == 1 and current[0].info.run_id == row["run_id"],
            f"Exactly one current MLflow run is required for {key}.",
        )
        artifacts = {
            item.path for item in client.list_artifacts(row["run_id"], "evidence")
        }
        require(
            {
                "evidence/model_fold_result.json",
                "evidence/weekly_metrics.csv",
            }
            <= artifacts,
            f"MLflow evidence artifacts are incomplete for {key}.",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate Phase 3A Issue #56 rolling-origin evidence."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    validate_protocol(config)
    contract = load_feature_contract(args.contract)
    manifest = _read_json(args.manifest)
    validate_train_only_manifest(manifest, contract)
    plans = build_fold_plans(config, manifest)
    payload = _read_json(args.output_dir / "rolling_origin_results.json")
    registry = _read_json(args.output_dir / "rolling_origin_registry.json")

    require(payload["issue"] == 56, "Evidence issue mismatch.")
    require(payload["phase"] == "phase-3a", "Evidence phase mismatch.")
    require(
        payload["experiment_family"] == "rolling_origin_backtest",
        "Evidence family mismatch.",
    )
    require(payload["test_accessed"] is False, "Evidence reports test access.")
    require(
        payload["may_change_final_selection"] is False,
        "Evidence permits reopening final selection.",
    )
    require(
        payload["train_only_manifest_sha256"] == file_sha256(args.manifest),
        "Evidence manifest identity mismatch.",
    )
    require(
        payload["config_sha256"] == file_sha256(args.config),
        "Evidence config identity mismatch.",
    )
    require(
        payload["contract_sha256"] == file_sha256(args.contract),
        "Evidence contract identity mismatch.",
    )

    results = payload["results"]
    require(len(results) == 8, "Exactly eight model-fold results are required.")
    result_map = {(int(row["fold_id"]), row["model_key"]): row for row in results}
    require(len(result_map) == 8, "Duplicate model-fold result detected.")
    for plan in plans:
        for model_key in ("logistic", "r4"):
            key = (int(plan["fold_id"]), model_key)
            require(key in result_map, f"Missing model-fold result: {key}.")
            _validate_result(result_map[key], plan, config)
        require(
            result_map[(plan["fold_id"], "logistic")]["evaluation_identity_sha256"]
            == result_map[(plan["fold_id"], "r4")]["evaluation_identity_sha256"],
            f"Fold {plan['fold_id']} models used different evaluation rows.",
        )

    expected_differences = difference_rows(results)
    require(len(payload["differences"]) == 4, "Four paired differences required.")
    for expected, actual in zip(
        expected_differences, payload["differences"], strict=True
    ):
        require(expected["fold_id"] == actual["fold_id"], "Difference fold mismatch.")
        for metric in SCORE_METRICS:
            close(
                expected[metric],
                actual[metric],
                message=f"Paired difference mismatch: {metric}.",
            )

    scorecard = pd.DataFrame([scorecard_row(row) for row in results])
    difference_frame = pd.DataFrame(expected_differences)
    expected_summaries = summary_rows(scorecard, difference_frame)
    require(
        len(payload["summaries"]) == len(expected_summaries),
        "Summary row count mismatch.",
    )
    _validate_csv_outputs(
        results,
        expected_differences,
        expected_summaries,
        output_dir=args.output_dir,
    )
    _validate_mlflow(
        results,
        registry,
        experiment=args.experiment,
        tracking_uri=args.tracking_uri,
        manifest_sha256=file_sha256(args.manifest),
    )
    print("Issue #56 process acceptance passed.")
    print("All four locked folds and eight model-fold runs are present.")
    print("No performance direction was required for acceptance.")
    print("test_accessed=false")


if __name__ == "__main__":
    main()
