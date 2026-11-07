from __future__ import annotations

import argparse
from typing import Any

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
    "selected_epochs",
    "ap_change_vs_lgbm_r2",
    "ap_change_vs_lgbm_r4",
    "lift_1pct_change_vs_lgbm_r2",
    "lift_1pct_change_vs_lgbm_r4",
    "weekly_min_lift_change_vs_lgbm_r2",
    "weekly_min_lift_change_vs_lgbm_r4",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the current Issue #53 MLflow run."
    )
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="tags.issue = '53' AND tags.record_status = 'current'",
        order_by=["attributes.start_time DESC"],
        max_results=20,
    )
    require(len(runs) == 1, f"Expected one current Issue #53 run; found {len(runs)}")
    run: Any = runs[0]
    tags, params, metrics = run.data.tags, run.data.params, run.data.metrics
    require(tags.get("model_name") == "ft_transformer_gpu_v1", "Wrong model name.")
    require(
        tags.get("execution_platform") == "kaggle", "Run was not imported from Kaggle."
    )
    require(tags.get("gpu_used") == "true", "GPU use was not recorded.")
    require(tags.get("git.dirty") == "false", "Run does not reference a clean commit.")
    require(tags.get("test_accessed") == "false", "Test was accessed.")
    require(tags.get("selection_eligible") == "true", "Run is not selection eligible.")
    require(
        tags.get("kaggle_kernel_url", "").startswith("https://www.kaggle.com/code/"),
        "Missing Kaggle kernel URL.",
    )
    require(
        tags.get("kaggle_dataset_url", "").startswith(
            "https://www.kaggle.com/datasets/"
        ),
        "Missing Kaggle dataset URL.",
    )
    missing = REQUIRED_METRICS - set(metrics)
    require(not missing, f"Missing metrics: {sorted(missing)}")
    require(int(metrics["validation_rows"]) == 205112, "Validation row mismatch.")
    require(
        int(metrics["validation_positives"]) == 403, "Validation positive mismatch."
    )
    require(
        1 <= int(metrics["selected_epochs"]) <= 20, "Selected epoch count is invalid."
    )
    require(
        params.get("rtdl_revisiting_models_version") == "0.0.2",
        "Unpinned RTDL version.",
    )
    root_artifacts = client.list_artifacts(run.info.run_id, "kaggle_evidence")
    names = {item.path.rsplit("/", 1)[-1] for item in root_artifacts}
    required_artifacts = {
        "run_manifest.json",
        "input_manifest.json",
        "metrics.json",
        "model_state.pt",
        "preprocessor.json",
        "training_history.csv",
        "validation_predictions.parquet",
        "phase3_ft_transformer.yaml",
        "remote_refs.json",
    }
    require(
        required_artifacts <= names,
        f"Missing MLflow artifacts: {sorted(required_artifacts - names)}",
    )
    print("Issue #53 acceptance checks passed")
    print(
        "model epochs AP ROC_AUC log_loss Brier Precision@1% Recall@1% "
        "Lift@1% weekly_min_lift delta_AP_vs_R4 delta_Lift_vs_R4 "
        "delta_weekly_min_vs_R4"
    )
    print(
        tags["model_name"],
        int(metrics["selected_epochs"]),
        f"{metrics['validation_average_precision']:.6f}",
        f"{metrics['validation_roc_auc']:.6f}",
        f"{metrics['validation_log_loss']:.6f}",
        f"{metrics['validation_brier_score']:.6f}",
        f"{metrics['validation_expected_precision_at_1pct']:.6f}",
        f"{metrics['validation_expected_recall_at_1pct']:.6f}",
        f"{metrics['validation_expected_lift_at_1pct']:.3f}",
        f"{metrics['weekly_min_expected_lift_at_1pct']:.3f}",
        f"{metrics['ap_change_vs_lgbm_r4']:+.6f}",
        f"{metrics['lift_1pct_change_vs_lgbm_r4']:+.3f}",
        f"{metrics['weekly_min_lift_change_vs_lgbm_r4']:+.3f}",
    )
    print(f"Kaggle notebook: {tags['kaggle_kernel_url']}")
    print(f"Kaggle dataset: {tags['kaggle_dataset_url']}")


if __name__ == "__main__":
    main()
