from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from purchase_propensity.experiments.run_r4_seed_stability import (
    DEFAULT_CONFIG,
    DEFAULT_CONTRACT,
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SCORECARD,
    LOCKED_PARAMETERS,
    LOCKED_SEEDS,
    SCORE_METRICS,
    SUMMARY_METRICS,
    load_logistic_reference,
    load_seed_42_source_reference,
    load_yaml,
    logistic_comparison_rows,
    scorecard_row,
    seed_42_reproduction,
    summary_rows,
    validate_protocol,
    validate_train_validation_manifest,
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
    seed: int,
    config: dict[str, Any],
    contract: Any,
) -> None:
    require(result["protocol_version"] == config["version"], "Protocol drift.")
    require(result["issue"] == 57, "Result is not bound to Issue #57.")
    require(result["phase"] == "phase-3a", "Result phase mismatch.")
    require(
        result["experiment_family"] == "r4_seed_stability",
        "Result experiment-family mismatch.",
    )
    require(result["seed"] == seed, "Seed-result identity mismatch.")
    require(
        result["is_selected_reference_seed"] is (seed == 42),
        "Selected-reference-seed flag mismatch.",
    )
    require(result["selected_seed_remains"] == 42, "Selected seed changed.")
    require(
        result["model_name"] == config["model"]["model_name"],
        "Model-name drift.",
    )
    require(
        result["source_run_id"] == config["reference"]["selected_source_run_id"],
        "Selected source-run drift.",
    )
    require(result["selected_tree_count"] == 168, "Tree-count drift.")
    require(result["test_accessed"] is False, "Result reports test access.")
    require(
        result["may_change_final_selection"] is False,
        "Result permits reopening model selection.",
    )
    require(result["fit_split"] == "train", "Fit split drift.")
    require(
        result["evaluation_split"] == "validation",
        "Evaluation split drift.",
    )
    require(
        result["train_rows"] == contract.expected_split_rows["train"],
        "Train row-count mismatch.",
    )
    require(
        result["train_positives"] == contract.expected_split_positives["train"],
        "Train positive-count mismatch.",
    )
    require(
        result["validation_rows"] == contract.expected_split_rows["validation"],
        "Validation row-count mismatch.",
    )
    require(
        result["validation_positives"]
        == contract.expected_split_positives["validation"],
        "Validation positive-count mismatch.",
    )
    require(result["raw_feature_count"] == 24, "Raw feature-count drift.")
    require(
        result["transformed_feature_count"] == 182,
        "Transformed feature-count drift.",
    )
    require(
        result["representation"] == config["representation"],
        "Representation drift.",
    )
    parameters = result["model_parameters"]
    require(parameters["random_state"] == seed, "random_state mismatch.")
    require(parameters["n_estimators"] == 168, "Estimator-count mismatch.")
    for name, expected in LOCKED_PARAMETERS.items():
        require(parameters[name] == expected, f"Non-seed parameter drift: {name}.")
    require(
        len(result["probability_evaluation"]["by_cutoff"]) == 4,
        "Probability evidence must contain four validation weeks.",
    )
    ranking = result["ranking_evaluation"]["fractions"]
    require(len(ranking) == 1, "Ranking evidence must contain top 1% only.")
    require(
        float(ranking[0]["top_fraction"]) == 0.01,
        "Ranking evidence uses the wrong capacity.",
    )
    require(
        len(ranking[0]["by_cutoff"]) == 4,
        "Ranking evidence must contain four validation weeks.",
    )
    for metric in SCORE_METRICS:
        require(math.isfinite(float(result[metric])), f"Non-finite metric: {metric}.")
    for metric in [
        "average_precision",
        "roc_auc",
        "precision_at_1pct",
        "recall_at_1pct",
    ]:
        require(
            0 <= float(result[metric]) <= 1,
            f"Metric outside [0,1]: {metric}.",
        )
    require(float(result["log_loss"]) >= 0, "Log loss must be non-negative.")
    require(float(result["brier_score"]) >= 0, "Brier score must be non-negative.")
    require(float(result["lift_at_1pct"]) >= 0, "Lift must be non-negative.")
    require(bool(result.get("mlflow_run_id")), "MLflow run ID missing.")
    require(
        result["mlflow_run_id"] != result["source_run_id"],
        "The new seed-42 audit may not reuse the original source run.",
    )


def _validate_csv_outputs(
    results: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    logistic_comparisons: list[dict[str, Any]],
    *,
    output_dir: Path,
) -> None:
    scorecard = pd.read_csv(output_dir / "r4_seed_stability_scorecard.csv")
    summary = pd.read_csv(output_dir / "r4_seed_stability_summary.csv")
    logistic = pd.read_csv(output_dir / "r4_seed_stability_logistic_comparison.csv")
    weekly = pd.read_csv(output_dir / "r4_seed_stability_weekly_metrics.csv")
    require(len(scorecard) == 5, "Scorecard must contain five seeds.")
    require(scorecard["seed"].tolist() == list(LOCKED_SEEDS), "Seed order drift.")
    require(scorecard["seed"].nunique() == 5, "Duplicate seed scorecard row.")
    require(len(weekly) == 20, "Weekly evidence must contain 20 rows.")
    require(
        not weekly.duplicated(["seed", "cutoff_date"]).any(),
        "Weekly evidence contains duplicate rows.",
    )
    expected_scorecard = pd.DataFrame([scorecard_row(row) for row in results])
    require(
        list(scorecard.columns) == list(expected_scorecard.columns),
        "Scorecard columns differ from JSON evidence.",
    )
    for column in expected_scorecard.columns:
        if pd.api.types.is_numeric_dtype(expected_scorecard[column]):
            require(
                np.allclose(
                    scorecard[column].astype(float),
                    expected_scorecard[column].astype(float),
                    rtol=1e-10,
                    atol=1e-12,
                ),
                f"Scorecard numeric mismatch: {column}.",
            )
        else:
            require(
                scorecard[column].astype(str).tolist()
                == expected_scorecard[column].astype(str).tolist(),
                f"Scorecard text mismatch: {column}.",
            )
    expected_summary = pd.DataFrame(summaries)
    require(
        summary["metric"].tolist() == list(SUMMARY_METRICS),
        "Summary metric order drift.",
    )
    for column in [
        "mean",
        "sample_sd",
        "coefficient_of_variation",
        "min",
        "max",
    ]:
        require(
            np.allclose(
                summary[column].astype(float),
                expected_summary[column].astype(float),
                rtol=1e-10,
                atol=1e-12,
                equal_nan=True,
            ),
            f"Summary mismatch: {column}.",
        )
    expected_logistic = pd.DataFrame(logistic_comparisons)
    require(
        logistic["metric"].tolist() == list(SCORE_METRICS),
        "Logistic comparison metric order drift.",
    )
    require(
        logistic["r4_seeds_better"].tolist()
        == expected_logistic["r4_seeds_better"].tolist(),
        "Logistic descriptive counts differ from JSON evidence.",
    )


def _validate_mlflow(
    results: list[dict[str, Any]],
    registry: dict[str, Any],
    *,
    experiment: str,
    tracking_uri: str | None,
    manifest_sha256: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    client, experiment_id = configure_tracking(
        tracking_uri=tracking_uri, experiment_name=experiment
    )
    source = load_seed_42_source_reference(client, config)
    require(registry["test_accessed"] is False, "Registry reports test access.")
    require(registry["selected_seed_remains"] == 42, "Registry changed seed.")
    require(len(registry["runs"]) == 5, "Registry must contain five runs.")
    registry_map = {int(row["seed"]): row for row in registry["runs"]}
    require(len(registry_map) == 5, "Registry contains duplicate seeds.")
    run_ids = {row["run_id"] for row in registry["runs"]}
    require(len(run_ids) == 5, "Registry run IDs are not unique.")
    require(source["run_id"] not in run_ids, "Source run was reused as an audit run.")
    for result in results:
        seed = int(result["seed"])
        require(seed in registry_map, f"Registry is missing seed {seed}.")
        row = registry_map[seed]
        require(
            row["run_id"] == result["mlflow_run_id"],
            f"Registry run ID mismatch for seed {seed}.",
        )
        run = client.get_run(row["run_id"])
        tags = run.data.tags
        expected_tags = {
            "phase": "phase-3a",
            "issue": "57",
            "experiment_family": "r4_seed_stability",
            "model_name": config["model"]["model_name"],
            "random_state": str(seed),
            "is_selected_reference_seed": str(seed == 42).lower(),
            "fit_split": "train",
            "evaluation_split": "validation",
            "test_accessed": "false",
            "selection_eligible": "false",
            "may_change_final_selection": "false",
            "record_status": "current",
            "protocol_version": config["version"],
            "data_manifest_sha256": manifest_sha256,
            "source_run_id": source["run_id"],
            "experiment_fingerprint": result["experiment_fingerprint"],
            "git.dirty": "false",
        }
        for name, expected in expected_tags.items():
            require(tags.get(name) == expected, f"MLflow tag mismatch: {name}.")
        require(tags.get("git.commit") not in {None, "unknown"}, "Git commit missing.")
        require(
            int(run.data.params["random_state"]) == seed,
            "MLflow random_state parameter mismatch.",
        )
        for metric, expected in {
            **{name: result[name] for name in SCORE_METRICS},
            "fit_seconds": result["fit_seconds"],
            "transformed_feature_count": result["transformed_feature_count"],
        }.items():
            close(
                run.data.metrics[metric],
                expected,
                message=f"MLflow metric mismatch: seed {seed} {metric}.",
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
            f"Exactly one current MLflow run is required for seed {seed}.",
        )
        evidence = {
            item.path for item in client.list_artifacts(row["run_id"], "evidence")
        }
        require(
            {"evidence/seed_result.json", "evidence/weekly_metrics.csv"} <= evidence,
            f"MLflow evidence artifacts incomplete for seed {seed}.",
        )
        models = client.list_artifacts(row["run_id"], "model")
        require(len(models) == 1, f"Model artifact missing for seed {seed}.")
    return source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate Phase 3A Issue #57 five-seed evidence."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--scorecard", type=Path, default=DEFAULT_SCORECARD)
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
    validate_train_validation_manifest(manifest, contract)
    require(
        file_sha256(args.manifest) == config["data"]["manifest_sha256"],
        "Manifest identity mismatch.",
    )
    require(
        file_sha256(args.contract) == config["data"]["feature_contract_sha256"],
        "Feature-contract identity mismatch.",
    )
    payload = _read_json(args.output_dir / "r4_seed_stability_results.json")
    registry = _read_json(args.output_dir / "r4_seed_stability_registry.json")
    reference_file = _read_json(
        args.output_dir / "r4_seed_stability_reference_comparison.json"
    )
    require(payload["issue"] == 57, "Evidence issue mismatch.")
    require(payload["phase"] == "phase-3a", "Evidence phase mismatch.")
    require(
        payload["experiment_family"] == "r4_seed_stability",
        "Evidence family mismatch.",
    )
    require(payload["test_accessed"] is False, "Evidence reports test access.")
    require(
        payload["may_change_final_selection"] is False,
        "Evidence permits reopening final selection.",
    )
    require(payload["selected_seed_remains"] == 42, "Selected seed changed.")
    require(
        payload["predeclared_seeds"] == list(LOCKED_SEEDS),
        "Predeclared seed list drift.",
    )
    require(
        payload["config_sha256"] == file_sha256(args.config),
        "Evidence config identity mismatch.",
    )
    require(
        payload["contract_sha256"] == file_sha256(args.contract),
        "Evidence contract identity mismatch.",
    )
    require(
        payload["manifest_sha256"] == file_sha256(args.manifest),
        "Evidence manifest identity mismatch.",
    )
    results = payload["results"]
    require(len(results) == 5, "Exactly five seed results are required.")
    result_map = {int(row["seed"]): row for row in results}
    require(tuple(result_map) == LOCKED_SEEDS, "Seed result order drift.")
    for seed in LOCKED_SEEDS:
        _validate_result(result_map[seed], seed, config, contract)
    require(
        len({row["train_identity_sha256"] for row in results}) == 1,
        "Seeds used different training rows.",
    )
    require(
        len({row["validation_identity_sha256"] for row in results}) == 1,
        "Seeds used different validation rows.",
    )
    require(
        len({row["nonseed_parameter_fingerprint"] for row in results}) == 1,
        "A non-seed model parameter changed across runs.",
    )
    nonseed_parameters = []
    for row in results:
        nonseed_parameters.append(
            {
                name: value
                for name, value in row["model_parameters"].items()
                if name != "random_state"
            }
        )
    require(
        all(value == nonseed_parameters[0] for value in nonseed_parameters),
        "Resolved non-seed parameters differ across runs.",
    )
    require(
        len({row["mlflow_run_id"] for row in results}) == 5,
        "Seed run IDs are not unique.",
    )

    logistic_reference = load_logistic_reference(args.scorecard, config, contract)
    scorecard = pd.DataFrame([scorecard_row(row) for row in results])
    expected_summaries = summary_rows(scorecard)
    expected_logistic = logistic_comparison_rows(results, logistic_reference["metrics"])
    require(
        len(payload["summaries"]) == len(expected_summaries),
        "Summary row count mismatch.",
    )
    require(
        len(payload["logistic_comparisons"]) == len(expected_logistic),
        "Logistic comparison row count mismatch.",
    )
    _validate_csv_outputs(
        results,
        expected_summaries,
        expected_logistic,
        output_dir=args.output_dir,
    )
    source = _validate_mlflow(
        results,
        registry,
        experiment=args.experiment,
        tracking_uri=args.tracking_uri,
        manifest_sha256=file_sha256(args.manifest),
        config=config,
    )
    expected_reproduction = seed_42_reproduction(result_map[42], source, config)
    require(
        expected_reproduction["all_metrics_within_tolerance"] is True,
        "New seed 42 did not reproduce the selected source run.",
    )
    require(
        payload["seed_42_reproduction"] == expected_reproduction,
        "Results JSON seed-42 comparison mismatch.",
    )
    require(
        reference_file == expected_reproduction,
        "Reference-comparison artifact mismatch.",
    )
    require("winner" not in payload, "A seed winner was selected.")
    require("best_seed" not in payload, "A best seed was selected.")
    print("Issue #57 process acceptance passed.")
    print("All five predeclared seeds have independent current MLflow runs.")
    print("Only random_state changed across R4 runs.")
    print("Seed 42 reproduced the selected source run within tolerance.")
    print("No seed selection or performance-direction gate was applied.")
    print("test_accessed=false")


if __name__ == "__main__":
    main()
