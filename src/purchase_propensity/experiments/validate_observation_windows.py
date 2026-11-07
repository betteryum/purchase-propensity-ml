from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from purchase_propensity.data.observation_windows import (
    DEFAULT_CONFIG,
    load_window_config,
)
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    configure_tracking,
)

ROOT = project_root()
DEFAULT_DECISION = ROOT / "reports" / "metrics" / "observation_window_decision.json"
REQUIRED = {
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
    "selected_tree_count",
    "ap_change_vs_mixed_r4",
    "lift_1pct_change_vs_mixed_r4",
    "weekly_min_lift_change_vs_mixed_r4",
    "train_history_coverage",
    "validation_history_coverage",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate Issue #23 and apply the preregistered adoption rule."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--decision-output", type=Path, default=DEFAULT_DECISION)
    return parser.parse_args()


def row_from_run(run: Any) -> dict[str, Any]:
    tags, params, metrics = run.data.tags, run.data.params, run.data.metrics
    window = int(params["observation_window_days"])
    require(tags.get("issue") == "23", f"Wrong issue for window {window}")
    require(tags.get("record_status") == "current", f"Not current: {window}")
    require(tags.get("selection_eligible") == "true", f"Not eligible: {window}")
    require(tags.get("test_accessed") == "false", f"Test accessed: {window}")
    require(tags.get("git.dirty") == "false", f"Dirty Git run: {window}")
    require(
        tags.get("data_contract_version") == "observation-window-v1",
        f"Wrong data contract: {window}",
    )
    missing = REQUIRED - set(metrics)
    require(not missing, f"Missing metrics for {window}d: {sorted(missing)}")
    require(int(metrics["validation_rows"]) == 205112, f"Row mismatch: {window}")
    require(int(metrics["validation_positives"]) == 403, f"Positive mismatch: {window}")
    return {
        "window_days": window,
        "model_name": tags["model_name"],
        "run_id": run.info.run_id,
        "trees": int(metrics["selected_tree_count"]),
        "ap": metrics["validation_average_precision"],
        "roc_auc": metrics["validation_roc_auc"],
        "log_loss": metrics["validation_log_loss"],
        "brier": metrics["validation_brier_score"],
        "precision_1pct": metrics["validation_expected_precision_at_1pct"],
        "recall_1pct": metrics["validation_expected_recall_at_1pct"],
        "lift_1pct": metrics["validation_expected_lift_at_1pct"],
        "weekly_min_lift": metrics["weekly_min_expected_lift_at_1pct"],
        "history_coverage": metrics["validation_history_coverage"],
    }


def main() -> None:
    args = parse_args()
    config = load_window_config(args.config)
    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="tags.issue = '23' AND tags.record_status = 'current'",
        max_results=100,
    )
    rows = [row_from_run(run) for run in runs]
    require(
        {row["window_days"] for row in rows} == set(config["windows_days"]),
        "Current 7/14/30-day run set is incomplete.",
    )
    require(len(rows) == 3, "Expected exactly three current Issue #23 runs.")

    benchmark_runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            "tags.issue = '50' AND tags.record_status = 'current' "
            "AND tags.model_name = 'lgbm_r4_stochastic_regularized'"
        ),
        max_results=10,
    )
    require(len(benchmark_runs) == 1, "Expected one current mixed-window R4 run.")
    benchmark_metrics = benchmark_runs[0].data.metrics
    benchmark = {
        "model_name": "lgbm_r4_stochastic_regularized",
        "run_id": benchmark_runs[0].info.run_id,
        "ap": benchmark_metrics["validation_average_precision"],
        "lift_1pct": benchmark_metrics["validation_expected_lift_at_1pct"],
        "weekly_min_lift": benchmark_metrics["weekly_min_expected_lift_at_1pct"],
    }
    configured = config["mixed_window_r4_benchmark"]
    require(
        abs(benchmark["ap"] - float(configured["average_precision"])) < 0.000001,
        "Live R4 AP differs from preregistered benchmark.",
    )
    require(
        abs(benchmark["lift_1pct"] - float(configured["expected_lift_at_1pct"]))
        < 0.001,
        "Live R4 Lift@1% differs from preregistered benchmark.",
    )
    require(
        abs(
            benchmark["weekly_min_lift"]
            - float(configured["weekly_min_expected_lift_at_1pct"])
        )
        < 0.001,
        "Live R4 weekly-min Lift differs from preregistered benchmark.",
    )
    tolerance = float(config["adoption_rule"]["tie_tolerance_ap"])
    max_ap = max(row["ap"] for row in rows)
    near_best = [row for row in rows if max_ap - row["ap"] <= tolerance]
    best = min(near_best, key=lambda row: row["window_days"])
    rule = config["adoption_rule"]
    passes = (
        best["ap"] >= benchmark["ap"] + float(rule["minimum_ap_improvement"])
        and best["lift_1pct"]
        >= benchmark["lift_1pct"] - float(rule["maximum_lift_at_1pct_drop"])
        and best["weekly_min_lift"]
        >= benchmark["weekly_min_lift"] - float(rule["maximum_weekly_min_lift_drop"])
    )
    decision = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "issue": 23,
        "test_accessed": False,
        "protocol_version": config["version"],
        "window_runs": sorted(rows, key=lambda row: row["window_days"]),
        "mixed_window_r4_benchmark": benchmark,
        "best_symmetric_window": best["window_days"],
        "best_symmetric_window_model": best["model_name"],
        "adopt_symmetric_window": passes,
        "selected_representation": (
            best["model_name"] if passes else benchmark["model_name"]
        ),
        "adoption_rule": rule,
    }
    args.decision_output.parent.mkdir(parents=True, exist_ok=True)
    args.decision_output.write_text(
        json.dumps(decision, indent=2, sort_keys=True), encoding="utf-8"
    )
    print("Issue #23 acceptance checks passed")
    print(
        "window trees AP ROC_AUC log_loss Brier Precision@1% "
        "Recall@1% Lift@1% weekly_min_lift history_coverage"
    )
    for row in sorted(rows, key=lambda item: item["window_days"]):
        print(
            row["window_days"],
            row["trees"],
            f"{row['ap']:.6f}",
            f"{row['roc_auc']:.6f}",
            f"{row['log_loss']:.6f}",
            f"{row['brier']:.6f}",
            f"{row['precision_1pct']:.6f}",
            f"{row['recall_1pct']:.6f}",
            f"{row['lift_1pct']:.3f}",
            f"{row['weekly_min_lift']:.3f}",
            f"{row['history_coverage']:.6f}",
        )
    print("\nMIXED 7+30 R4 BENCHMARK")
    print(
        f"AP={benchmark['ap']:.6f} Lift@1%={benchmark['lift_1pct']:.3f} "
        f"weekly-min={benchmark['weekly_min_lift']:.3f}"
    )
    print(f"Best symmetric window: {best['window_days']} days")
    print(f"Adopt symmetric window: {passes}")
    print(f"Selected representation: {decision['selected_representation']}")
    print(f"Decision record: {args.decision_output}")


if __name__ == "__main__":
    main()
