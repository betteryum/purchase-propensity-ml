from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from purchase_propensity.experiments.run_ranking import DEFAULT_CONFIG, load_config
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    configure_tracking,
)

REQUIRED_METRICS = {
    "validation_average_precision",
    "validation_roc_auc",
    "validation_macro_weekly_average_precision",
    "validation_macro_weekly_roc_auc",
    "validation_rows",
    "validation_positives",
    "validation_expected_precision_at_1pct",
    "validation_expected_recall_at_1pct",
    "validation_expected_lift_at_1pct",
    "weekly_min_expected_lift_at_1pct",
    "weekly_max_expected_lift_at_1pct",
    "selected_tree_count",
    "ap_change_vs_lgbm_r4",
    "lift_1pct_change_vs_lgbm_r4",
    "weekly_min_lift_change_vs_lgbm_r4",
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
    require(tags.get("issue") == "52", f"Wrong issue tag: {name}")
    require(tags.get("git.dirty") == "false", f"Dirty Git run: {name}")
    require(tags.get("test_accessed") == "false", f"Test accessed: {name}")
    require(tags.get("record_status") == "current", f"Not current: {name}")
    require(tags.get("selection_eligible") == "true", f"Not selection eligible: {name}")
    require(
        tags.get("score_semantics") == "ranking_margin_not_probability",
        f"Wrong score semantics: {name}",
    )
    require(
        tags.get("probability_metrics_available") == "false",
        f"Probability claim made for ranker: {name}",
    )
    require(
        int(params["raw_feature_count"])
        == int(config["representation"]["expected_raw_features"]),
        f"Raw feature mismatch: {name}",
    )
    require(
        int(params["transformed_feature_count"])
        == int(config["representation"]["expected_transformed_features"]),
        f"Transformed feature mismatch: {name}",
    )
    require(params["group_column"] == "cutoff_date", f"Wrong query group: {name}")
    require(
        int(params["original_train_cutoff_count"]) == 34,
        f"Train cutoff count mismatch: {name}",
    )
    require(
        int(params["original_validation_cutoff_count"]) == 4,
        f"Validation cutoff count mismatch: {name}",
    )
    require(
        int(params["train_group_count"]) == 237, f"Train query count mismatch: {name}"
    )
    require(
        int(params["validation_group_count"]) == 23,
        f"Validation query count mismatch: {name}",
    )
    require(int(params["max_query_rows"]) == 10000, f"Query limit mismatch: {name}")
    require(
        params["query_uses_target"] == "False",
        f"Target-informed query construction: {name}",
    )
    missing = REQUIRED_METRICS - set(metrics)
    require(not missing, f"Missing metrics for {name}: {sorted(missing)}")
    require("validation_log_loss" not in metrics, f"Invalid log-loss claim: {name}")
    require("validation_brier_score" not in metrics, f"Invalid Brier claim: {name}")
    require(
        int(metrics["validation_rows"]) == 205112, f"Validation rows mismatch: {name}"
    )
    require(
        int(metrics["validation_positives"]) == 403,
        f"Validation positives mismatch: {name}",
    )
    trees = int(float(params["selected_tree_count"]))
    require(
        1 <= trees <= int(float(params["max_estimators"])),
        f"Invalid tree count: {name}",
    )
    return {
        "model": name,
        "trees": trees,
        "average_precision": metrics["validation_average_precision"],
        "roc_auc": metrics["validation_roc_auc"],
        "macro_weekly_ap": metrics["validation_macro_weekly_average_precision"],
        "expected_precision_at_1pct": metrics["validation_expected_precision_at_1pct"],
        "expected_recall_at_1pct": metrics["validation_expected_recall_at_1pct"],
        "expected_lift_at_1pct": metrics["validation_expected_lift_at_1pct"],
        "weekly_min_lift_at_1pct": metrics["weekly_min_expected_lift_at_1pct"],
        "lift_change_vs_r4": metrics["lift_1pct_change_vs_lgbm_r4"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate current Issue #52 ranking runs."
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
        filter_string="tags.issue = '52' AND tags.record_status = 'current'",
        order_by=["attributes.start_time DESC"],
        max_results=100,
    )
    by_name: dict[str, list[Any]] = {}
    for run in current:
        by_name.setdefault(run.data.tags.get("model_name", ""), []).append(run)
    expected = {spec["name"] for spec in config["candidates"]}
    require(set(by_name) == expected, "Current ranking candidate set is incomplete.")
    rows = []
    for spec in config["candidates"]:
        runs = by_name[spec["name"]]
        require(
            len(runs) == 1,
            f"Expected one current run for {spec['name']}; found {len(runs)}",
        )
        rows.append(validate_run(runs[0], spec, config))
    print("Issue #52 acceptance checks passed")
    print(
        "model trees pooled_AP macro_weekly_AP ROC_AUC Precision@1% Recall@1% Lift@1% weekly_min_lift delta_Lift_vs_R4"
    )
    for row in rows:
        print(
            row["model"],
            row["trees"],
            f"{row['average_precision']:.6f}",
            f"{row['macro_weekly_ap']:.6f}",
            f"{row['roc_auc']:.6f}",
            f"{row['expected_precision_at_1pct']:.6f}",
            f"{row['expected_recall_at_1pct']:.6f}",
            f"{row['expected_lift_at_1pct']:.3f}",
            f"{row['weekly_min_lift_at_1pct']:.3f}",
            f"{row['lift_change_vs_r4']:+.3f}",
        )


if __name__ == "__main__":
    main()
