from __future__ import annotations

import argparse

from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    configure_tracking,
)


EXPECTED_MODELS = {
    "dummy_prior",
    "logistic_baseline",
    "lightgbm_baseline",
}
REQUIRED_METRICS = {
    "validation_average_precision",
    "validation_roc_auc",
    "validation_log_loss",
    "validation_brier_score",
    "validation_expected_precision_at_1pct",
    "validation_expected_recall_at_1pct",
    "validation_expected_lift_at_1pct",
    "weekly_min_expected_lift_at_1pct",
    "weekly_max_expected_lift_at_1pct",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Phase 3 baseline runs.")
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
    )
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="tags.run_stage = 'baseline'",
        order_by=["attributes.start_time DESC"],
        max_results=100,
    )
    latest_by_model = {}
    for run in runs:
        model_name = run.data.tags.get("model_name")
        latest_by_model.setdefault(model_name, run)

    if set(latest_by_model) != EXPECTED_MODELS:
        raise AssertionError(
            f"Expected baseline models {EXPECTED_MODELS}, got {set(latest_by_model)}"
        )

    for model_name, run in sorted(latest_by_model.items()):
        if run.data.tags.get("test_accessed") != "false":
            raise AssertionError(f"{model_name} does not preserve the test lock.")
        missing_metrics = REQUIRED_METRICS - set(run.data.metrics)
        if missing_metrics:
            raise AssertionError(
                f"{model_name} is missing metrics: {sorted(missing_metrics)}"
            )
        artifact_paths = {
            artifact.path for artifact in client.list_artifacts(run.info.run_id)
        }
        required_artifacts = {
            "contracts",
            "documentation",
            "environment",
            "evaluation",
            "model",
            "scorecards",
        }
        missing_artifacts = required_artifacts - artifact_paths
        if missing_artifacts:
            raise AssertionError(
                f"{model_name} is missing artifacts: {sorted(missing_artifacts)}"
            )
        print(
            model_name,
            "run_id=", run.info.run_id,
            "AP=", round(run.data.metrics["validation_average_precision"], 6),
            "Lift@1%=", round(
                run.data.metrics["validation_expected_lift_at_1pct"], 3
            ),
            "git.dirty=", run.data.tags.get("git.dirty"),
        )

    print("MLflow baseline registry acceptance checks passed")


if __name__ == "__main__":
    main()
