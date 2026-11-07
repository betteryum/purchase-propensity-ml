from __future__ import annotations

import argparse
import json
import math
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import yaml

from purchase_propensity.evaluation.classification import evaluate_probability_scores
from purchase_propensity.evaluation.ranking import (
    DEFAULT_TOP_FRACTIONS,
    evaluate_ranking_scores,
)
from purchase_propensity.gpu.register_kaggle_run import extract_evidence, require
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    build_run_metrics,
    configure_tracking,
    file_sha256,
    git_metadata,
)

ROOT = project_root()
DEFAULT_REGISTRY = ROOT / "reports" / "metrics" / "deep_sensitivity_registry.json"
EXPECTED_CANDIDATES = {
    "ft_reference_seed_628",
    "ft_reference_seed_2026",
    "ft_small_regularized_seed_42",
    "resnet_reference_seed_42",
}


def close(left: float, right: float, tolerance: float = 1e-9) -> bool:
    return math.isclose(float(left), float(right), rel_tol=tolerance, abs_tol=tolerance)


def verify_bundle(
    root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    required = {
        "run_manifest.json",
        "input_manifest.json",
        "phase3_deep_sensitivity.yaml",
        "candidate_metrics.json",
        "preprocessor.json",
        "remote_refs.json",
    }
    actual = {path.name for path in root.iterdir() if path.is_file()}
    require(
        required <= actual, f"Evidence bundle is missing: {sorted(required - actual)}"
    )
    run_manifest = json.loads((root / "run_manifest.json").read_text())
    input_manifest = json.loads((root / "input_manifest.json").read_text())
    config = yaml.safe_load((root / "phase3_deep_sensitivity.yaml").read_text())
    require(run_manifest["issue"] == 54, "Wrong evidence issue.")
    require(run_manifest["test_accessed"] is False, "Remote run accessed test.")
    require(run_manifest["execution_platform"] == "kaggle", "Wrong platform.")
    require(run_manifest["gpu_available"] is True, "Remote run did not use GPU.")
    require(input_manifest["test_included"] is False, "Kaggle input included test.")
    require(
        set(input_manifest["files"]) == {"train", "validation"}, "Unexpected splits."
    )
    require(
        set(run_manifest["candidate_ids"]) == EXPECTED_CANDIDATES,
        "Candidate set mismatch.",
    )
    require(
        {item["candidate_id"] for item in config["candidates"]} == EXPECTED_CANDIDATES,
        "Config candidate set mismatch.",
    )
    for relative, expected in run_manifest["artifact_sha256"].items():
        path = root / relative
        require(path.is_file(), f"Missing hashed artifact: {relative}")
        require(file_sha256(path) == expected, f"Artifact hash mismatch: {relative}")

    candidates = []
    config_by_id = {item["candidate_id"]: item for item in config["candidates"]}
    for candidate_id in sorted(EXPECTED_CANDIDATES):
        candidate_root = root / candidate_id
        for filename in [
            "metrics.json",
            "training_history.csv",
            "model_state.pt",
            "validation_predictions.parquet",
        ]:
            require(
                (candidate_root / filename).is_file(),
                f"Missing {candidate_id}/{filename}",
            )
        remote_metrics = json.loads((candidate_root / "metrics.json").read_text())
        predictions = pd.read_parquet(candidate_root / "validation_predictions.parquet")
        require(
            set(predictions["data_split"].unique()) == {"validation"},
            "Not validation-only.",
        )
        require(len(predictions) == 205112, f"Row mismatch: {candidate_id}")
        require(
            int(predictions["target"].sum()) == 403,
            f"Positive mismatch: {candidate_id}",
        )
        require(
            not predictions.duplicated(["visitor_id", "cutoff_date"]).any(),
            f"Duplicate visitor-cutoffs: {candidate_id}",
        )
        require(
            np.isfinite(predictions["score"]).all(),
            f"Non-finite scores: {candidate_id}",
        )
        require(
            predictions["score"].between(0, 1).all(),
            f"Invalid probabilities: {candidate_id}",
        )

        metadata = predictions[["visitor_id", "cutoff_date", "data_split"]]
        target = predictions["target"].astype("int8")
        scores = predictions["score"].to_numpy(dtype="float64")
        probability = evaluate_probability_scores(metadata, target, scores)
        ranking = evaluate_ranking_scores(
            metadata, target, scores, top_fractions=DEFAULT_TOP_FRACTIONS
        )
        for metric_name in ["average_precision", "roc_auc", "log_loss", "brier_score"]:
            require(
                close(
                    probability[metric_name],
                    remote_metrics["probability"][metric_name],
                ),
                f"Remote/local metric mismatch: {candidate_id}/{metric_name}",
            )
        candidates.append(
            {
                "candidate_id": candidate_id,
                "spec": config_by_id[candidate_id],
                "remote_metrics": remote_metrics,
                "result": {
                    "scoring_seconds": 0.0,
                    "probability": probability,
                    "ranking": ranking,
                },
                "candidate_root": candidate_root,
            }
        )
    return run_manifest, config, candidates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify and register Issue #54 Kaggle screening evidence."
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
    require(git["git.dirty"] == "false", "Clean the worktree before registration.")
    evidence_fingerprint = file_sha256(args.evidence)
    registry_rows = []

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        extract_evidence(args.evidence, root)
        run_manifest, _config, candidates = verify_bundle(root)
        require(
            git["git.commit"] == run_manifest["git_commit"],
            "Local HEAD does not match the Kaggle source commit.",
        )
        client, experiment_id = configure_tracking(
            tracking_uri=args.tracking_uri, experiment_name=args.experiment
        )
        benchmark_runs = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string="tags.issue = '50' AND tags.record_status = 'current'",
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
            "Current LightGBM R2/R4 benchmarks are required.",
        )

        for candidate in candidates:
            candidate_id = candidate["candidate_id"]
            spec = candidate["spec"]
            result = candidate["result"]
            metrics = build_run_metrics(result)
            metrics["selected_epochs"] = float(
                candidate["remote_metrics"]["selected_epochs"]
            )
            for benchmark_name, benchmark_run in benchmarks.items():
                suffix = "r2" if "_r2_" in benchmark_name else "r4"
                benchmark = benchmark_run.data.metrics
                metrics[f"ap_change_vs_lgbm_{suffix}"] = (
                    metrics["validation_average_precision"]
                    - benchmark["validation_average_precision"]
                )
                metrics[f"lift_1pct_change_vs_lgbm_{suffix}"] = (
                    metrics["validation_expected_lift_at_1pct"]
                    - benchmark["validation_expected_lift_at_1pct"]
                )
                metrics[f"weekly_min_lift_change_vs_lgbm_{suffix}"] = (
                    metrics["weekly_min_expected_lift_at_1pct"]
                    - benchmark["weekly_min_expected_lift_at_1pct"]
                )

            registration_key = f"{evidence_fingerprint}:{candidate_id}"
            matches = client.search_runs(
                experiment_ids=[experiment_id],
                filter_string=f"tags.registration_key = '{registration_key}'",
                max_results=10,
            )
            current = [
                run
                for run in matches
                if run.data.tags.get("record_status") == "current"
            ]
            if current and not args.force:
                run_id = current[0].info.run_id
                print(f"Keeping existing run {candidate_id}: {run_id}")
                registry_rows.append(
                    {
                        "candidate_id": candidate_id,
                        "run_id": run_id,
                        "status": "existing",
                    }
                )
                continue

            old_runs = client.search_runs(
                experiment_ids=[experiment_id],
                filter_string=(
                    "tags.issue = '54' AND tags.record_status = 'current' "
                    f"AND tags.model_name = '{candidate_id}'"
                ),
                max_results=20,
            )
            for old in old_runs:
                client.set_tag(old.info.run_id, "record_status", "superseded")
                client.set_tag(old.info.run_id, "selection_eligible", "false")

            remote = run_manifest["remote_refs"]
            tags = {
                "project": "purchase-propensity-ml",
                "phase": "phase-3",
                "issue": "54",
                "model_name": candidate_id,
                "model_family": spec["family"],
                "candidate_family": "deep_sensitivity_screening",
                "variant": spec["variant"],
                "run_stage": "screening",
                "evaluation_split": "validation",
                "test_accessed": "false",
                "selection_eligible": "true",
                "record_status": "current",
                "git.commit": run_manifest["git_commit"],
                "git.dirty": "false",
                "git.branch": git["git.branch"],
                "execution_platform": "kaggle",
                "gpu_used": "true",
                "registration_key": registration_key,
                "evidence_fingerprint": evidence_fingerprint,
                "evaluation_protocol": "probability-topk-v1",
                "kaggle_kernel_url": remote["kernel_url"],
                "kaggle_dataset_url": remote["dataset_url"],
            }
            parameters = {
                "protocol_version": run_manifest["protocol_version"],
                "seed": int(spec["seed"]),
                "family": spec["family"],
                "variant": spec["variant"],
                "weight_decay": spec["weight_decay"],
                "architecture": json.dumps(spec["architecture"], sort_keys=True),
                "selected_epochs": candidate["remote_metrics"]["selected_epochs"],
                "gpu_name": run_manifest["gpu_name"],
                "python_version": run_manifest["python_version"],
                "torch_version": run_manifest["torch_version"],
                "cuda_version": run_manifest["cuda_version"],
                "rtdl_revisiting_models_version": run_manifest[
                    "rtdl_revisiting_models_version"
                ],
            }
            with mlflow.start_run(run_name=candidate_id, tags=tags) as run:
                mlflow.log_params(parameters)
                mlflow.log_metrics(metrics)
                mlflow.log_dict(result["probability"], "evaluation/probability.json")
                mlflow.log_dict(result["ranking"], "evaluation/ranking.json")
                mlflow.log_dict(spec, "training/candidate_spec.json")
                mlflow.log_artifact(
                    str(root / "phase3_deep_sensitivity.yaml"),
                    artifact_path="training",
                )
                mlflow.log_artifacts(
                    str(candidate["candidate_root"]),
                    artifact_path="kaggle_evidence/candidate",
                )
                for filename in [
                    "run_manifest.json",
                    "input_manifest.json",
                    "preprocessor.json",
                    "remote_refs.json",
                ]:
                    mlflow.log_artifact(
                        str(root / filename), artifact_path="kaggle_evidence/shared"
                    )
                run_id = run.info.run_id
            registry_rows.append(
                {"candidate_id": candidate_id, "run_id": run_id, "status": "registered"}
            )
            print(
                f"Registered {candidate_id}: run_id={run_id} "
                f"AP={metrics['validation_average_precision']:.6f} "
                f"Lift@1%={metrics['validation_expected_lift_at_1pct']:.3f}"
            )

    output = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "issue": 54,
        "evidence_sha256": evidence_fingerprint,
        "test_accessed": False,
        "runs": registry_rows,
    }
    args.registry_output.parent.mkdir(parents=True, exist_ok=True)
    args.registry_output.write_text(
        json.dumps(output, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"Registry: {args.registry_output}")


if __name__ == "__main__":
    main()
