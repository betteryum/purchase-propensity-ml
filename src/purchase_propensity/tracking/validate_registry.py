from __future__ import annotations

import argparse
import math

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
REQUIRED_PARAMETERS = {
    "source_table",
    "fit_split",
    "evaluation_split",
    "target",
    "top_fractions",
    "contract_version",
    "python_version",
    "mlflow_version",
    "sklearn_version",
    "model_class",
}
EXPECTED_RESULTS = {
    "dummy_prior": {
        "validation_average_precision": 0.0019647802176371932,
        "validation_expected_lift_at_1pct": 1.0,
    },
    "logistic_baseline": {
        "validation_average_precision": 0.04789449045368939,
        "validation_expected_lift_at_1pct": 25.287389,
    },
    "lightgbm_baseline": {
        "validation_average_precision": 0.03429794654579601,
        "validation_expected_lift_at_1pct": 24.543643,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Phase 3 baseline runs.")
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Permit development runs whose Git worktree was dirty.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
    )
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            "tags.run_stage = 'baseline' and tags.record_status = 'current'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=100,
    )
    latest_by_model = {}
    for run in runs:
        model_name = run.data.tags.get("model_name")
        if model_name in latest_by_model:
            raise AssertionError(f"Multiple current runs exist for {model_name}.")
        latest_by_model[model_name] = run

    if set(latest_by_model) != EXPECTED_MODELS:
        raise AssertionError(
            f"Expected baseline models {EXPECTED_MODELS}, got {set(latest_by_model)}"
        )

    for model_name, run in sorted(latest_by_model.items()):
        if run.data.tags.get("test_accessed") != "false":
            raise AssertionError(f"{model_name} does not preserve the test lock.")
        if run.data.tags.get("selection_eligible") != "true":
            raise AssertionError(f"{model_name} is not selection eligible.")
        if not args.allow_dirty and run.data.tags.get("git.dirty") != "false":
            raise AssertionError(
                f"{model_name} was registered from a dirty worktree. "
                "Commit the reproducibility files and register a clean run."
            )
        missing_metrics = REQUIRED_METRICS - set(run.data.metrics)
        if missing_metrics:
            raise AssertionError(
                f"{model_name} is missing metrics: {sorted(missing_metrics)}"
            )
        missing_parameters = REQUIRED_PARAMETERS - set(run.data.params)
        if missing_parameters:
            raise AssertionError(
                f"{model_name} is missing parameters: "
                f"{sorted(missing_parameters)}"
            )
        for metric_name, expected in EXPECTED_RESULTS[model_name].items():
            actual = run.data.metrics[metric_name]
            if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-10):
                raise AssertionError(
                    f"{model_name} {metric_name}: expected {expected}, got {actual}"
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
