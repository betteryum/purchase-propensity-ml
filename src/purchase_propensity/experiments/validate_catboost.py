from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from purchase_propensity.experiments.run_catboost import DEFAULT_CONFIG, load_config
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
    "ap_change_vs_lgbm_r4",
    "lift_1pct_change_vs_logistic",
    "lift_1pct_change_vs_lgbm_r4",
    "selected_iteration_count",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_run(
    run: Any, spec: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    tags, params, metrics = run.data.tags, run.data.params, run.data.metrics
    name = spec["name"]
    require(tags.get("model_name") == name, f"Wrong model name: {name}")
    require(tags.get("issue") == "51", f"Wrong issue tag: {name}")
    require(tags.get("git.dirty") == "false", f"Dirty Git run: {name}")
    require(tags.get("test_accessed") == "false", f"Test accessed: {name}")
    require(tags.get("selection_eligible") == "true", f"Not selection eligible: {name}")
    require(tags.get("record_status") == "current", f"Not current: {name}")
    require(
        params.get("native_categorical") == "True", f"Not native categorical: {name}"
    )
    require(params.get("has_time") == "True", f"has_time is disabled: {name}")
    require(
        int(params["raw_feature_count"])
        == int(config["representation"]["expected_raw_features"]),
        f"Raw feature mismatch: {name}",
    )
    require(
        int(params["numeric_feature_count"])
        == int(config["representation"]["expected_numeric_features"]),
        f"Numeric feature mismatch: {name}",
    )
    require(
        int(params["categorical_feature_count"])
        == int(config["representation"]["expected_categorical_features"]),
        f"Categorical feature mismatch: {name}",
    )
    missing = REQUIRED_METRICS - set(metrics)
    require(not missing, f"Missing metrics for {name}: {sorted(missing)}")
    require(
        int(metrics["validation_rows"]) == 205112, f"Validation rows mismatch: {name}"
    )
    require(
        int(metrics["validation_positives"]) == 403,
        f"Validation positives mismatch: {name}",
    )
    selected = int(float(params["selected_iteration_count"]))
    maximum = int(float(params["max_iterations"]))
    require(1 <= selected <= maximum, f"Invalid selected iterations: {name}")
    return {
        "model": name,
        "iterations": selected,
        "average_precision": metrics["validation_average_precision"],
        "roc_auc": metrics["validation_roc_auc"],
        "log_loss": metrics["validation_log_loss"],
        "brier_score": metrics["validation_brier_score"],
        "expected_lift_at_1pct": metrics["validation_expected_lift_at_1pct"],
        "weekly_min_lift_at_1pct": metrics["weekly_min_expected_lift_at_1pct"],
        "ap_change_vs_logistic": metrics["ap_change_vs_logistic"],
        "ap_change_vs_lgbm_r4": metrics["ap_change_vs_lgbm_r4"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate current Issue #51 CatBoost runs."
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
        filter_string="tags.issue = '51' AND tags.record_status = 'current'",
        order_by=["attributes.start_time DESC"],
        max_results=100,
    )
    by_name: dict[str, list[Any]] = {}
    for run in current:
        by_name.setdefault(run.data.tags.get("model_name", ""), []).append(run)
    expected = {spec["name"] for spec in config["candidates"]}
    require(set(by_name) == expected, "Current CatBoost candidate set is incomplete.")
    rows = []
    for spec in config["candidates"]:
        runs = by_name[spec["name"]]
        require(
            len(runs) == 1,
            f"Expected one current run for {spec['name']}; found {len(runs)}",
        )
        rows.append(validate_run(runs[0], spec, config))
    print("Issue #51 acceptance checks passed")
    print(
        "model iterations AP ROC_AUC log_loss Brier Lift@1% weekly_min_lift delta_AP_vs_logistic delta_AP_vs_LGBM_R4"
    )
    for row in rows:
        print(
            row["model"],
            row["iterations"],
            f"{row['average_precision']:.6f}",
            f"{row['roc_auc']:.6f}",
            f"{row['log_loss']:.6f}",
            f"{row['brier_score']:.6f}",
            f"{row['expected_lift_at_1pct']:.3f}",
            f"{row['weekly_min_lift_at_1pct']:.3f}",
            f"{row['ap_change_vs_logistic']:+.6f}",
            f"{row['ap_change_vs_lgbm_r4']:+.6f}",
        )


if __name__ == "__main__":
    main()
