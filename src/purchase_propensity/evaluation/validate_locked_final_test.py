from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from purchase_propensity.evaluation.run_locked_final_test import (
    DEFAULT_CONFIG,
    DEFAULT_METRICS,
    DEFAULT_RECEIPT,
    DEFAULT_WEEKLY,
    load_yaml,
)
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    configure_tracking,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the one-time Issue #26 final test evidence."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--weekly", type=Path, default=DEFAULT_WEEKLY)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    payload = json.loads(args.metrics.read_text(encoding="utf-8"))
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    frozen = config["frozen_model"]
    require(receipt["status"] == "completed", "Final-test receipt is not completed.")
    require(receipt["attempt"] == 1, "Final test was attempted more than once.")
    require(receipt["test_accessed"] is True, "Receipt does not disclose test access.")
    require(payload["test_accessed"] is True, "Metrics do not disclose test access.")
    require(
        payload["post_test_tuning_allowed"] is False, "Post-test tuning was enabled."
    )
    require(payload["source_run_id"] == frozen["source_run_id"], "Source run drift.")
    require(
        payload["selection_decision_run_id"] == frozen["selection_decision_run_id"],
        "Decision run drift.",
    )
    require(payload["model_uri"] == frozen["model_uri"], "Model URI drift.")
    probability = payload["test"]["probability"]
    expected = config["expected_test"]
    require(
        probability["validation_rows"] == expected["rows"], "Test row count mismatch."
    )
    require(
        probability["validation_positives"] == expected["positives"],
        "Test positive count mismatch.",
    )
    require(
        len(probability["by_cutoff"]) == expected["cutoff_count"],
        "Test cutoff count mismatch.",
    )
    for name in ["average_precision", "roc_auc", "log_loss", "brier_score"]:
        require(
            math.isfinite(float(probability[name])), f"Non-finite final metric: {name}."
        )
    require(
        args.weekly.exists() and args.weekly.stat().st_size > 0,
        "Weekly final-test evidence missing.",
    )
    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="tags.issue = '26' AND tags.record_status = 'current'",
        max_results=10,
    )
    require(len(runs) == 1, "Expected exactly one current Issue #26 run.")
    run = runs[0]
    require(
        run.info.run_id == receipt["final_test_run_id"],
        "Final-test MLflow run mismatch.",
    )
    require(
        run.data.tags.get("test_accessed") == "true", "MLflow test access tag missing."
    )
    require(
        run.data.tags.get("one_time_access") == "true", "MLflow one-time tag missing."
    )
    require(
        run.data.tags.get("post_test_tuning_allowed") == "false",
        "MLflow permits post-test tuning.",
    )
    require(
        run.data.tags.get("source_model_run_id") == frozen["source_run_id"],
        "MLflow source drift.",
    )
    require(
        run.data.tags.get("git.dirty") == "false",
        "Final-test run was not produced from a clean commit.",
    )
    require(
        len(client.list_artifacts(run.info.run_id, path="final_test")) >= 4,
        "Final-test artifacts incomplete (config, metrics, weekly table, and receipt are required).",
    )
    ranking = payload["test"]["ranking"]
    top_one = next(row for row in ranking["fractions"] if row["top_percent"] == 1.0)
    weekly = [row["tie_aware_expected_lift"] for row in top_one["by_cutoff"]]
    print("Issue #26 acceptance checks passed")
    print(f"Final test run: {run.info.run_id}")
    print(
        f"Rows={probability['validation_rows']:,} positives={probability['validation_positives']:,} prevalence={probability['validation_positive_rate']:.8f}"
    )
    print(
        f"AP={probability['average_precision']:.6f} "
        f"ROC_AUC={probability['roc_auc']:.6f} "
        f"log_loss={probability['log_loss']:.6f} "
        f"Brier={probability['brier_score']:.6f}"
    )
    print(
        f"Precision@1%={top_one['micro']['tie_aware_expected_precision']:.6f} "
        f"Recall@1%={top_one['micro']['tie_aware_expected_recall']:.6f} "
        f"Lift@1%={top_one['micro']['tie_aware_expected_lift']:.3f} "
        f"weekly-min={min(weekly):.3f} weekly-max={max(weekly):.3f}"
    )
    print("Integrity acceptance is independent of metric quality.")
    print("Test is consumed; model changes are forbidden for this final estimate.")


if __name__ == "__main__":
    main()
