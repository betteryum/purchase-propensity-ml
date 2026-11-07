from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mlflow import MlflowClient

from purchase_propensity.deployment.artifact import file_sha256
from purchase_propensity.monitoring.checks import REFERENCE_PROTOCOL, REPORT_PROTOCOL
from purchase_propensity.monitoring.run_monitoring import read_config
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import sqlite_tracking_uri

ROOT = project_root()
DEFAULT_CONFIG = ROOT / "configs" / "phase4_monitoring.yaml"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the Issue #34 monitoring evidence."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tracking-uri", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_config(args.config.resolve())
    reference_path = ROOT / config["reference"]["profile_path"]
    report_path = ROOT / config["outputs"]["report_path"]
    receipt_path = ROOT / config["outputs"]["receipt_path"]
    reference = read_json(reference_path)
    report = read_json(report_path)
    receipt = read_json(receipt_path)

    expected_receipt = {
        "issue": 34,
        "protocol_version": REPORT_PROTOCOL,
        "monitoring_status": "pass",
        "model_name": config["model"]["name"],
        "input_rows": 59_752,
        "selected_rows": 598,
        "warning_count": 0,
        "failure_count": 0,
        "delayed_performance_status": "pending_labels",
        "labels_included": False,
        "test_accessed": False,
        "evaluation_claim": False,
    }
    for key, expected in expected_receipt.items():
        if receipt.get(key) != expected:
            raise ValueError(
                f"Monitoring receipt field {key!r} differs: "
                f"{receipt.get(key)!r} != {expected!r}"
            )
    if receipt["git"].get("git.dirty") != "false":
        raise ValueError("Monitoring evidence was generated from a dirty worktree.")
    if reference.get("protocol_version") != REFERENCE_PROTOCOL:
        raise ValueError("Monitoring reference protocol differs.")
    if report.get("protocol_version") != REPORT_PROTOCOL:
        raise ValueError("Monitoring report protocol differs.")
    if file_sha256(reference_path) != receipt["reference_sha256"]:
        raise ValueError("Monitoring reference hash differs from receipt.")
    if file_sha256(report_path) != receipt["report_sha256"]:
        raise ValueError("Monitoring report hash differs from receipt.")
    if report["status"] != "pass" or report["check_counts"]["fail"] != 0:
        raise ValueError("Accepted monitoring report must pass without failures.")
    if report["delayed_performance"]["evaluation_performed"] is not False:
        raise ValueError("Unlabeled monitoring cannot claim performance evaluation.")

    client = MlflowClient(tracking_uri=args.tracking_uri or sqlite_tracking_uri())
    run = client.get_run(receipt["monitoring_run_id"])
    required_tags = {
        "phase": "phase-4",
        "issue": "34",
        "run_stage": "batch_monitoring",
        "monitoring_status": "pass",
        "labels_included": "false",
        "test_accessed": "false",
        "evaluation_claim": "false",
        "git.dirty": "false",
    }
    for key, expected in required_tags.items():
        if run.data.tags.get(key) != expected:
            raise ValueError(f"MLflow tag {key!r} differs from monitoring receipt.")

    print("Issue #34 acceptance checks passed")
    print(f"Run ID: {receipt['monitoring_run_id']}")
    print(f"Status: {receipt['monitoring_status']}")
    print(f"Rows: {receipt['input_rows']:,}")
    print(f"Selected top 1%: {receipt['selected_rows']:,}")
    print(f"Checks passed: {report['check_counts']['pass']}")
    print("Warnings: 0")
    print("Failures: 0")
    print("Delayed performance: pending_labels")
    print("Test accessed: false")
    print("Evaluation claim: false")


if __name__ == "__main__":
    main()
