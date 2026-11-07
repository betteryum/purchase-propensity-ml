from __future__ import annotations

import argparse
import json
import math
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from purchase_propensity.evaluation.classification import evaluate_probability_scores
from purchase_propensity.evaluation.ranking import (
    DEFAULT_TOP_FRACTIONS,
    evaluate_ranking_scores,
)
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    build_run_metrics,
    configure_tracking,
    file_sha256,
    git_metadata,
)

ROOT = project_root()
DEFAULT_REGISTRY = ROOT / "reports" / "metrics" / "ft_transformer_registry.json"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(left: float, right: float, tolerance: float = 1e-10) -> bool:
    return math.isclose(float(left), float(right), rel_tol=tolerance, abs_tol=tolerance)


def verify_bundle(root: Path) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    required = {
        "run_manifest.json",
        "input_manifest.json",
        "phase3_ft_transformer.yaml",
        "metrics.json",
        "preprocessor.json",
        "training_history.csv",
        "model_state.pt",
        "validation_predictions.parquet",
        "remote_refs.json",
    }
    actual = {path.name for path in root.iterdir() if path.is_file()}
    require(
        required <= actual, f"Evidence bundle is missing: {sorted(required - actual)}"
    )
    run_manifest = json.loads((root / "run_manifest.json").read_text())
    input_manifest = json.loads((root / "input_manifest.json").read_text())
    remote_metrics = json.loads((root / "metrics.json").read_text())
    require(run_manifest["test_accessed"] is False, "Remote run accessed test.")
    require(run_manifest["execution_platform"] == "kaggle", "Wrong execution platform.")
    require(run_manifest["gpu_available"] is True, "Remote run did not use GPU.")
    require(input_manifest["test_included"] is False, "Kaggle input included test.")
    require(
        set(input_manifest["files"]) == {"train", "validation"},
        "Unexpected remote splits.",
    )
    for filename, expected in run_manifest["artifact_sha256"].items():
        require(
            file_sha256(root / filename) == expected,
            f"Artifact hash mismatch: {filename}",
        )
    predictions = pd.read_parquet(root / "validation_predictions.parquet")
    require(
        set(predictions["data_split"].unique()) == {"validation"},
        "Predictions are not validation-only.",
    )
    require(len(predictions) == 205112, "Validation row count mismatch.")
    require(
        int(predictions["target"].sum()) == 403, "Validation positive count mismatch."
    )
    require(
        not predictions.duplicated(["visitor_id", "cutoff_date"]).any(),
        "Duplicate visitor-cutoffs.",
    )
    require(np.isfinite(predictions["score"]).all(), "Non-finite GPU scores.")
    require(
        predictions["score"].between(0, 1).all(), "GPU scores are not probabilities."
    )
    return run_manifest, remote_metrics, predictions


def extract_evidence(archive_path: Path, destination: Path) -> None:
    """Extract an evidence zip only after rejecting path traversal entries."""

    with zipfile.ZipFile(archive_path) as archive:
        destination_root = destination.resolve()
        for member in archive.infolist():
            member_path = (destination / member.filename).resolve()
            require(
                member_path == destination_root
                or destination_root in member_path.parents,
                f"Unsafe evidence archive member: {member.filename}",
            )
        archive.extractall(destination)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify and register Kaggle GPU evidence in local MLflow."
    )
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--registry-output", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    git = git_metadata()
    require(
        git["git.dirty"] == "false",
        "Clean the local Git worktree before MLflow registration.",
    )
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        extract_evidence(args.evidence, root)
        run_manifest, remote_metrics, predictions = verify_bundle(root)
        require(
            git["git.commit"] == run_manifest["git_commit"],
            "Local HEAD does not match the Kaggle source commit.",
        )
        metadata = predictions[["visitor_id", "cutoff_date", "data_split"]]
        target = predictions["target"].astype("int8")
        scores = predictions["score"].to_numpy(dtype="float64")
        probability = evaluate_probability_scores(metadata, target, scores)
        ranking = evaluate_ranking_scores(
            metadata, target, scores, top_fractions=DEFAULT_TOP_FRACTIONS
        )
        for name in ["average_precision", "roc_auc", "log_loss", "brier_score"]:
            require(
                close(probability[name], remote_metrics["probability"][name], 1e-9),
                f"Remote and local metric mismatch: {name}",
            )
        result = {
            "scoring_seconds": 0.0,
            "probability": probability,
            "ranking": ranking,
        }
        metrics = build_run_metrics(result)
        one_percent = next(
            row for row in ranking["fractions"] if row["top_percent"] == 1.0
        )
        client, experiment_id = configure_tracking(
            tracking_uri=args.tracking_uri, experiment_name=args.experiment
        )
        benchmark_runs = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=("tags.issue = '50' AND tags.record_status = 'current'"),
            max_results=100,
        )
        benchmarks = {
            run.data.tags.get("model_name"): run
            for run in benchmark_runs
            if run.data.tags.get("model_name")
            in {"lgbm_r2_leaf_constrained", "lgbm_r4_stochastic_regularized"}
        }
        require(
            set(benchmarks)
            == {"lgbm_r2_leaf_constrained", "lgbm_r4_stochastic_regularized"},
            "Current LightGBM R2/R4 benchmark runs are required.",
        )
        for benchmark_name, benchmark_run in benchmarks.items():
            suffix = "r2" if "_r2_" in benchmark_name else "r4"
            benchmark_metrics = benchmark_run.data.metrics
            metrics[f"ap_change_vs_lgbm_{suffix}"] = (
                metrics["validation_average_precision"]
                - benchmark_metrics["validation_average_precision"]
            )
            metrics[f"lift_1pct_change_vs_lgbm_{suffix}"] = (
                metrics["validation_expected_lift_at_1pct"]
                - benchmark_metrics["validation_expected_lift_at_1pct"]
            )
            metrics[f"weekly_min_lift_change_vs_lgbm_{suffix}"] = (
                metrics["weekly_min_expected_lift_at_1pct"]
                - benchmark_metrics["weekly_min_expected_lift_at_1pct"]
            )
        fingerprint = file_sha256(args.evidence)
        matches = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=f"tags.evidence_fingerprint = '{fingerprint}'",
            max_results=10,
        )
        current = [
            run for run in matches if run.data.tags.get("record_status") == "current"
        ]
        if current and not args.force:
            print(f"Keeping existing Kaggle run: {current[0].info.run_id}")
            return
        old_runs = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string="tags.issue = '53' AND tags.record_status = 'current'",
            max_results=100,
        )
        for old in old_runs:
            client.set_tag(old.info.run_id, "record_status", "superseded")
            client.set_tag(old.info.run_id, "selection_eligible", "false")
        remote = run_manifest["remote_refs"]
        tags = {
            "project": "purchase-propensity-ml",
            "phase": "phase-3",
            "issue": "53",
            "model_name": run_manifest["model_name"],
            "model_family": "tabular_deep_learning",
            "candidate_family": "ft_transformer_gpu",
            "run_stage": "model_candidate",
            "evaluation_split": "validation",
            "test_accessed": "false",
            "selection_eligible": "true",
            "record_status": "current",
            "git.commit": run_manifest["git_commit"],
            "git.dirty": "false",
            "git.branch": git["git.branch"],
            "execution_platform": "kaggle",
            "gpu_used": "true",
            "evidence_fingerprint": fingerprint,
            "evaluation_protocol": "probability-topk-v1",
            "kaggle_kernel_url": remote["kernel_url"],
            "kaggle_dataset_url": remote["dataset_url"],
        }
        parameters = {
            "protocol_version": run_manifest["protocol_version"],
            "selected_epochs": remote_metrics["selected_epochs"],
            "gpu_name": run_manifest["gpu_name"],
            "python_version": run_manifest["python_version"],
            "torch_version": run_manifest["torch_version"],
            "cuda_version": run_manifest["cuda_version"],
            "rtdl_revisiting_models_version": run_manifest[
                "rtdl_revisiting_models_version"
            ],
            "train_input_sha256": json.loads(
                (root / "input_manifest.json").read_text()
            )["files"]["train"]["sha256"],
            "validation_input_sha256": json.loads(
                (root / "input_manifest.json").read_text()
            )["files"]["validation"]["sha256"],
        }
        with mlflow.start_run(run_name=run_manifest["model_name"], tags=tags) as run:
            mlflow.log_params(parameters)
            mlflow.log_metrics(metrics)
            mlflow.log_metric(
                "selected_epochs", float(remote_metrics["selected_epochs"])
            )
            mlflow.log_metric(
                "validation_expected_lift_at_1pct_recomputed",
                float(one_percent["micro"]["tie_aware_expected_lift"]),
            )
            mlflow.log_dict(probability, "evaluation/probability.json")
            mlflow.log_dict(ranking, "evaluation/ranking.json")
            mlflow.log_artifacts(str(root), artifact_path="kaggle_evidence")
            run_id = run.info.run_id
    output = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "issue": 53,
        "run_id": run_id,
        "model_name": run_manifest["model_name"],
        "evidence_sha256": fingerprint,
        "test_accessed": False,
        "kaggle_kernel_url": run_manifest["remote_refs"]["kernel_url"],
        "metrics": metrics,
    }
    args.registry_output.parent.mkdir(parents=True, exist_ok=True)
    args.registry_output.write_text(
        json.dumps(output, indent=2, sort_keys=True), encoding="utf-8"
    )
    print("Kaggle evidence verified and registered in local MLflow")
    print(f"Run ID: {run_id}")
    print(f"AP: {probability['average_precision']:.6f}")
    print(f"Lift@1%: {one_percent['micro']['tie_aware_expected_lift']:.3f}")
    print(
        f"Weekly min Lift@1%: {min(row['tie_aware_expected_lift'] for row in one_percent['by_cutoff']):.3f}"
    )


if __name__ == "__main__":
    main()
