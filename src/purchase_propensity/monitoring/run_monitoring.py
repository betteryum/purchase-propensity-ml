from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import yaml

from purchase_propensity.deployment.artifact import file_sha256
from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.monitoring.checks import (
    REFERENCE_PROTOCOL,
    REPORT_PROTOCOL,
    build_reference_profile,
    evaluate_monitoring_batch,
    validate_batch_contract,
)
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import configure_tracking, git_metadata

ROOT = project_root()
DEFAULT_CONFIG = ROOT / "configs" / "phase4_monitoring.yaml"


def read_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError("Monitoring configuration must be a mapping.")
    if config.get("version") != "phase4-monitoring-v1" or config.get("issue") != 34:
        raise ValueError("Unexpected monitoring protocol or issue number.")
    if config["delayed_performance"]["status"] != "pending_labels":
        raise ValueError("Delayed performance must remain pending without labels.")
    return config


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build or evaluate the Phase 4 batch-monitoring profile."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--rebuild-reference", action="store_true")
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--allow-dirty", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = read_config(config_path)
    git = git_metadata(ROOT)
    if (
        config["tracking"]["require_clean_git"]
        and git["git.dirty"] != "false"
        and not args.allow_dirty
    ):
        raise RuntimeError(
            "Final Issue #34 evidence requires a clean Git worktree. "
            "Commit the implementation before generating monitoring evidence."
        )

    scoring_receipt_path = ROOT / config["sources"]["scoring_receipt_path"]
    scoring_receipt = read_json(scoring_receipt_path)
    if scoring_receipt.get("test_accessed") is not False:
        raise ValueError("Monitoring refuses scoring evidence that accessed test.")
    input_path = ROOT / scoring_receipt["input_path"]
    prediction_path = ROOT / scoring_receipt["output_path"]
    if file_sha256(input_path) != scoring_receipt["input_sha256"]:
        raise ValueError("Monitoring input hash differs from scoring receipt.")
    if file_sha256(prediction_path) != scoring_receipt["output_sha256"]:
        raise ValueError("Monitoring prediction hash differs from scoring receipt.")

    contract = load_feature_contract(ROOT / config["sources"]["feature_contract_path"])
    dropped = set(config["model"]["dropped_features"])
    numeric = tuple(
        value for value in contract.numeric_features if value not in dropped
    )
    categorical = tuple(
        value for value in contract.categorical_features if value not in dropped
    )
    raw_features = numeric + categorical
    inputs = pd.read_parquet(input_path)
    predictions = pd.read_parquet(prediction_path)
    batch = validate_batch_contract(
        inputs,
        predictions,
        raw_features=raw_features,
        numeric_features=numeric,
        categorical_features=categorical,
        top_fraction=float(config["thresholds"]["top_fraction"]),
    )
    identity = {
        "model_name": config["model"]["name"],
        "artifact_sha256": scoring_receipt["artifact_sha256"],
        "input_sha256": scoring_receipt["input_sha256"],
        "prediction_sha256": scoring_receipt["output_sha256"],
        "batch_id": scoring_receipt["batch_id"],
        "cutoff_date": scoring_receipt["cutoff_date"],
        "feature_contract_version": contract.version,
        "raw_feature_count": len(raw_features),
    }

    reference_path = ROOT / config["reference"]["profile_path"]
    if args.rebuild_reference:
        reference = build_reference_profile(
            inputs,
            predictions,
            numeric_features=numeric,
            categorical_features=categorical,
            numeric_bins=int(config["reference"]["numeric_bins"]),
            categorical_top_n=int(config["reference"]["categorical_top_n"]),
            identity={
                **identity,
                "created_at_utc": datetime.now(UTC).isoformat(),
                "reference_kind": "accepted_initial_scoring_batch",
            },
        )
        write_json(reference_path, reference)
    else:
        reference = read_json(reference_path)
    if reference.get("protocol_version") != REFERENCE_PROTOCOL:
        raise ValueError("Unexpected monitoring reference protocol.")
    for key in (
        "model_name",
        "artifact_sha256",
        "input_sha256",
        "prediction_sha256",
        "feature_contract_version",
    ):
        if reference.get(key) != identity[key]:
            raise ValueError(f"Monitoring reference identity mismatch: {key}")

    report = evaluate_monitoring_batch(
        reference,
        inputs,
        predictions,
        numeric_features=numeric,
        categorical_features=categorical,
        thresholds=config["thresholds"],
        identity={
            **identity,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "reference_path": reference_path.relative_to(ROOT).as_posix(),
            "reference_sha256": file_sha256(reference_path),
        },
    )
    report["batch_contract"] = batch
    report_path = ROOT / config["outputs"]["report_path"]
    receipt_path = ROOT / config["outputs"]["receipt_path"]
    write_json(report_path, report)

    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri,
        experiment_name=config["tracking"]["experiment_name"],
    )
    client.set_experiment_tag(experiment_id, "stage", "pipeline")
    client.set_experiment_tag(experiment_id, "issue", "34")
    tags = {
        "project": "purchase-propensity-ml",
        "phase": "phase-4",
        "issue": "34",
        "run_stage": "batch_monitoring",
        "model_name": identity["model_name"],
        "artifact_sha256": identity["artifact_sha256"],
        "batch_id": identity["batch_id"],
        "monitoring_status": report["status"],
        "labels_included": "false",
        "test_accessed": "false",
        "evaluation_claim": "false",
        **git,
    }
    with mlflow.start_run(run_name="phase4_batch_monitoring", tags=tags) as run:
        run_id = run.info.run_id
        mlflow.log_params(
            {
                "monitoring_protocol": REPORT_PROTOCOL,
                "reference_protocol": REFERENCE_PROTOCOL,
                "reference_kind": reference["reference_kind"],
                "raw_feature_count": len(raw_features),
                "numeric_feature_count": len(numeric),
                "categorical_feature_count": len(categorical),
                "delayed_performance_status": "pending_labels",
            }
        )
        values_by_kind: dict[str, list[float]] = {}
        for check in report["checks"]:
            values_by_kind.setdefault(check["kind"], []).append(check["value"])
        mlflow.log_metrics(
            {
                "monitoring_warning_count": report["check_counts"]["warning"],
                "monitoring_failure_count": report["check_counts"]["fail"],
                "maximum_feature_drift": max(
                    values_by_kind.get("feature_drift", [0.0])
                ),
                "maximum_data_quality_change": max(
                    values_by_kind.get("data_quality", [0.0])
                ),
                "prediction_js_divergence": next(
                    check["value"]
                    for check in report["checks"]
                    if check["name"] == "purchase_probability.js_divergence"
                ),
            }
        )
        receipt = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "issue": 34,
            "protocol_version": REPORT_PROTOCOL,
            "monitoring_run_id": run_id,
            "monitoring_status": report["status"],
            "model_name": identity["model_name"],
            "artifact_sha256": identity["artifact_sha256"],
            "batch_id": identity["batch_id"],
            "cutoff_date": identity["cutoff_date"],
            "input_rows": len(inputs),
            "selected_rows": batch["selected_rows"],
            "reference_path": reference_path.relative_to(ROOT).as_posix(),
            "reference_sha256": file_sha256(reference_path),
            "report_path": report_path.relative_to(ROOT).as_posix(),
            "report_sha256": file_sha256(report_path),
            "warning_count": report["check_counts"]["warning"],
            "failure_count": report["check_counts"]["fail"],
            "delayed_performance_status": "pending_labels",
            "git": git,
            "labels_included": False,
            "test_accessed": False,
            "evaluation_claim": False,
        }
        write_json(receipt_path, receipt)
        mlflow.log_artifact(str(config_path), artifact_path="monitoring")
        mlflow.log_artifact(str(reference_path), artifact_path="monitoring")
        mlflow.log_artifact(str(report_path), artifact_path="monitoring")
        mlflow.log_artifact(str(receipt_path), artifact_path="monitoring")

    print("Issue #34 monitoring run completed")
    print(f"MLflow run: {run_id}")
    print(f"Status: {report['status']}")
    print(f"Rows: {len(inputs):,}")
    print(f"Checks: {report['check_counts']}")
    print(f"Report: {report_path}")
    print("Delayed performance: pending_labels")
    print("Test accessed: false")
    print("Evaluation claim: false")
    if report["status"] == "fail":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
