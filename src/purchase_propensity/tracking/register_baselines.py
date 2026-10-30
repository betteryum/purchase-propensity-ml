from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow

from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    ROOT,
    build_run_metrics,
    configure_tracking,
    file_sha256,
    git_metadata,
    model_parameters,
    registration_key,
    safe_parameter_value,
    semantic_scorecard_fingerprint,
    validate_scorecard,
)


DEFAULT_SCORECARD = ROOT / "reports" / "metrics" / "model_scorecard.json"
DEFAULT_SUMMARY = ROOT / "reports" / "metrics" / "model_scorecard.csv"
DEFAULT_WEEKLY = ROOT / "reports" / "metrics" / "model_weekly_topk.csv"
DEFAULT_REGISTRY = ROOT / "reports" / "metrics" / "mlflow_baseline_registry.json"
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_PROTOCOL_DOC = ROOT / "docs" / "phases" / "phase-3-evaluation-metrics.md"

MODEL_PATHS = {
    "dummy_prior": ROOT / "artifacts" / "models" / "dummy_prior.joblib",
    "logistic_baseline": ROOT / "artifacts" / "models" / "logistic_baseline.joblib",
    "lightgbm_baseline": ROOT / "artifacts" / "models" / "lightgbm_baseline.joblib",
}
INDIVIDUAL_METRICS = {
    "dummy_prior": ROOT / "reports" / "metrics" / "dummy_prior_validation.json",
    "logistic_baseline": (
        ROOT / "reports" / "metrics" / "logistic_baseline_validation.json"
    ),
    "lightgbm_baseline": (
        ROOT / "reports" / "metrics" / "lightgbm_baseline_validation.json"
    ),
}
MODEL_FAMILIES = {
    "dummy_prior": "dummy",
    "logistic_baseline": "linear",
    "lightgbm_baseline": "gradient_boosted_tree",
}


def installed_version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def environment_text() -> str:
    completed = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        check=True,
        text=True,
        capture_output=True,
    )
    return completed.stdout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Register the three saved validation baselines in MLflow."
    )
    parser.add_argument("--scorecard", type=Path, default=DEFAULT_SCORECARD)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--registry-output", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Create new runs even when this exact scorecard is already registered.",
    )
    parser.add_argument(
        "--skip-model-artifacts",
        action="store_true",
        help="Do not copy joblib model files into the MLflow artifact store.",
    )
    return parser.parse_args()


def log_if_present(path: Path, artifact_path: str) -> None:
    if path.exists():
        mlflow.log_artifact(str(path), artifact_path=artifact_path)


def main() -> None:
    args = parse_args()
    payload: dict[str, Any] = json.loads(args.scorecard.read_text())
    validate_scorecard(payload)
    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
    )
    raw_scorecard_hash = file_sha256(args.scorecard)
    scorecard_fingerprint = semantic_scorecard_fingerprint(payload)
    git_tags = git_metadata()
    if git_tags["git.dirty"] == "true":
        print(
            "WARNING: the worktree is dirty; runs will be tagged git.dirty=true. "
            "Commit reproducibility files before using these as final evidence."
        )

    registry: list[dict[str, str]] = []
    for model_name, result in payload["models"].items():
        key = registration_key(model_name, scorecard_fingerprint)
        matching_runs = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=f"tags.registration_key = '{key}'",
            order_by=["attributes.start_time DESC"],
            max_results=100,
        )
        current_runs = [
            run
            for run in matching_runs
            if run.data.tags.get("record_status") == "current"
        ]
        if current_runs and not args.force:
            run_id = current_runs[0].info.run_id
            print(f"Keeping existing run for {model_name}: {run_id}")
            registry.append(
                {"model": model_name, "run_id": run_id, "status": "existing"}
            )
            continue
        for prior_run in matching_runs:
            client.set_tag(prior_run.info.run_id, "record_status", "superseded")
            client.set_tag(prior_run.info.run_id, "selection_eligible", "false")

        model_path = MODEL_PATHS[model_name]
        if not model_path.exists():
            raise FileNotFoundError(f"Saved model is missing: {model_path}")
        model = joblib.load(model_path)
        tags = {
            "project": "purchase-propensity-ml",
            "phase": "phase-3",
            "run_stage": "baseline",
            "run_origin": "existing-artifact-registration",
            "model_name": model_name,
            "model_family": MODEL_FAMILIES[model_name],
            "data_contract_version": payload["contract_version"],
            "evaluation_protocol": "probability-topk-v1",
            "evaluation_split": "validation",
            "test_accessed": "false",
            "registration_key": key,
            "scorecard_fingerprint": scorecard_fingerprint,
            "raw_scorecard_sha256": raw_scorecard_hash,
            "record_status": "current",
            "selection_eligible": "true",
            **git_tags,
        }
        parameters = {
            "source_table": payload["source_table"],
            "fit_split": "train",
            "evaluation_split": "validation",
            "target": "future_purchase_14d",
            "top_fractions": safe_parameter_value(payload["top_fractions"]),
            "contract_version": payload["contract_version"],
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "mlflow_version": installed_version("mlflow"),
            "sklearn_version": installed_version("scikit-learn"),
            "lightgbm_version": installed_version("lightgbm"),
            **model_parameters(model),
        }

        with mlflow.start_run(run_name=f"baseline_{model_name}", tags=tags) as run:
            mlflow.log_params(parameters)
            mlflow.log_metrics(build_run_metrics(result))
            mlflow.log_dict(result["probability"], "evaluation/probability.json")
            mlflow.log_dict(result["ranking"], "evaluation/ranking.json")
            mlflow.log_text(environment_text(), "environment/pip_freeze.txt")
            log_if_present(args.scorecard, "scorecards")
            log_if_present(DEFAULT_SUMMARY, "scorecards")
            log_if_present(DEFAULT_WEEKLY, "scorecards")
            log_if_present(DEFAULT_CONTRACT, "contracts")
            log_if_present(DEFAULT_PROTOCOL_DOC, "documentation")
            log_if_present(INDIVIDUAL_METRICS[model_name], "evaluation")
            if not args.skip_model_artifacts:
                mlflow.log_artifact(str(model_path), artifact_path="model")
            run_id = run.info.run_id

        print(f"Registered {model_name}: {run_id}")
        registry.append(
            {"model": model_name, "run_id": run_id, "status": "created"}
        )

    output = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "experiment": args.experiment,
        "tracking_backend": ".mlflow/mlflow.db",
        "artifact_root": ".mlflow/artifacts",
        "scorecard_fingerprint": scorecard_fingerprint,
        "raw_scorecard_sha256": raw_scorecard_hash,
        "test_accessed": False,
        "runs": registry,
    }
    args.registry_output.parent.mkdir(parents=True, exist_ok=True)
    args.registry_output.write_text(
        json.dumps(output, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"Registry manifest: {args.registry_output}")


if __name__ == "__main__":
    main()
