from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from purchase_propensity.experiments.run_regularized_lightgbm import (
    DEFAULT_CONFIG,
    load_config,
)
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    configure_tracking,
)


REQUIRED_METRICS = {
    "validation_average_precision",
    "validation_roc_auc",
    "validation_log_loss",
    "validation_brier_score",
    "validation_rows",
    "validation_positives",
    "validation_expected_precision_at_1pct",
    "validation_expected_recall_at_1pct",
    "validation_expected_lift_at_1pct",
    "weekly_min_expected_lift_at_1pct",
    "weekly_max_expected_lift_at_1pct",
    "ap_change_vs_logistic",
    "ap_change_vs_default_lightgbm",
    "lift_1pct_change_vs_logistic",
    "selected_tree_count",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_run(
    run: Any,
    spec: dict[str, Any],
    *,
    expected_raw_features: int,
    expected_transformed_features: int,
) -> dict[str, Any]:
    tags = run.data.tags
    params = run.data.params
    metrics = run.data.metrics
    name = spec["name"]
    _require(tags.get("model_name") == name, f"Wrong model_name for {name}.")
    _require(tags.get("issue") == "50", f"Wrong issue tag for {name}.")
    _require(tags.get("git.dirty") == "false", f"Dirty Git run: {name}.")
    _require(tags.get("test_accessed") == "false", f"Test accessed: {name}.")
    _require(
        tags.get("selection_eligible") == "true",
        f"Run is not selection eligible: {name}.",
    )
    _require(
        tags.get("record_status") == "current",
        f"Run is not current: {name}.",
    )
    _require(
        int(params["raw_feature_count"]) == expected_raw_features,
        f"Raw feature count mismatch: {name}.",
    )
    _require(
        int(params["transformed_feature_count"])
        == expected_transformed_features,
        f"Transformed feature count mismatch: {name}.",
    )
    missing = REQUIRED_METRICS - set(metrics)
    _require(not missing, f"Missing metrics for {name}: {sorted(missing)}")
    _require(
        int(metrics["validation_rows"]) == 205112,
        f"Validation row mismatch: {name}.",
    )
    _require(
        int(metrics["validation_positives"]) == 403,
        f"Validation positive mismatch: {name}.",
    )
    selected = int(float(params["selected_tree_count"]))
    maximum = int(float(params["max_estimators"]))
    _require(1 <= selected <= maximum, f"Invalid selected trees for {name}.")
    return {
        "model": name,
        "trees": selected,
        "average_precision": metrics["validation_average_precision"],
        "roc_auc": metrics["validation_roc_auc"],
        "log_loss": metrics["validation_log_loss"],
        "brier_score": metrics["validation_brier_score"],
        "expected_lift_at_1pct": metrics[
            "validation_expected_lift_at_1pct"
        ],
        "weekly_min_lift_at_1pct": metrics[
            "weekly_min_expected_lift_at_1pct"
        ],
        "ap_change_vs_logistic": metrics["ap_change_vs_logistic"],
        "git_dirty": tags["git.dirty"],
        "test_accessed": tags["test_accessed"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate current Issue #50 LightGBM MLflow runs."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )
    current = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            "tags.issue = '50' AND tags.record_status = 'current'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=100,
    )
    by_name: dict[str, list[Any]] = {}
    for run in current:
        by_name.setdefault(run.data.tags.get("model_name", ""), []).append(run)

    rows = []
    expected_names = {spec["name"] for spec in config["candidates"]}
    _require(set(by_name) == expected_names, "Current candidate set is incomplete.")
    for spec in config["candidates"]:
        runs = by_name[spec["name"]]
        _require(
            len(runs) == 1,
            f"Expected one current run for {spec['name']}; found {len(runs)}.",
        )
        rows.append(
            validate_run(
                runs[0],
                spec,
                expected_raw_features=int(
                    config["representation"]["expected_raw_features"]
                ),
                expected_transformed_features=int(
                    config["representation"]["expected_transformed_features"]
                ),
            )
        )

    print("Issue #50 acceptance checks passed")
    header = (
        "model trees AP ROC_AUC log_loss Brier Lift@1% "
        "weekly_min_lift delta_AP_vs_logistic"
    )
    print(header)
    for row in rows:
        print(
            row["model"],
            row["trees"],
            f"{row['average_precision']:.6f}",
            f"{row['roc_auc']:.6f}",
            f"{row['log_loss']:.6f}",
            f"{row['brier_score']:.6f}",
            f"{row['expected_lift_at_1pct']:.3f}",
            f"{row['weekly_min_lift_at_1pct']:.3f}",
            f"{row['ap_change_vs_logistic']:+.6f}",
        )


if __name__ == "__main__":
    main()
