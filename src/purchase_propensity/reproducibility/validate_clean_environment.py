from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from mlflow import MlflowClient

from purchase_propensity.deployment.artifact import file_sha256
from purchase_propensity.project_paths import project_root
from purchase_propensity.reproducibility.clean_environment import (
    DEFAULT_CONFIG,
    PROTOCOL,
    read_config,
)
from purchase_propensity.tracking.mlflow_utils import sqlite_tracking_uri

ROOT = project_root()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_report_payload(
    report: dict[str, Any],
    *,
    minimum_tests: int,
    required_integration_tests: int,
) -> None:
    expected = {
        "protocol_version": PROTOCOL,
        "issue": 35,
        "status": "pass",
        "labels_included": False,
        "test_accessed": False,
        "evaluation_claim": False,
    }
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"Clean reproduction report field {key!r} differs.")
    source = report["source"]
    if not source["initial_clone_clean"]:
        raise ValueError("Fresh clone was not clean before reproduction.")
    if not source["tracked_files_unchanged_after_run"]:
        raise ValueError("Reproduction modified tracked files.")
    isolated = report["isolated_environment"]
    if not isolated["package_imported_from_venv"]:
        raise ValueError("Package was not imported from the clean venv.")
    if isolated["system_site_packages"]:
        raise ValueError("Clean venv used system site packages.")
    checks = report["checks"]
    if not checks["quality_gate_passed"]:
        raise ValueError("Clean repository quality gate did not pass.")
    if checks["repository_tests_passed"] < minimum_tests:
        raise ValueError("Too few repository tests passed in the clean environment.")
    if not checks["integration_test_passed"]:
        raise ValueError("Clean train-to-score integration test did not pass.")
    if checks["integration_tests_passed"] != required_integration_tests:
        raise ValueError("Unexpected clean integration-test count.")
    for key in (
        "forbidden_runtime_paths_absent",
        "external_services_used",
        "production_snapshot_used",
        "locked_test_accessed",
    ):
        expected_value = key == "forbidden_runtime_paths_absent"
        if checks[key] is not expected_value:
            raise ValueError(f"Clean reproduction isolation field {key!r} differs.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the Issue #35 clean-environment evidence."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tracking-uri", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_config(args.config.resolve())
    outputs = config["outputs"]
    report_path = ROOT / outputs["report_path"]
    receipt_path = ROOT / outputs["receipt_path"]
    freeze_path = ROOT / outputs["freeze_path"]
    quality_log_path = ROOT / outputs["quality_log_path"]
    integration_log_path = ROOT / outputs["integration_log_path"]
    report = read_json(report_path)
    receipt = read_json(receipt_path)
    validate_report_payload(
        report,
        minimum_tests=config["environment"]["minimum_repository_tests"],
        required_integration_tests=config["environment"]["required_integration_tests"],
    )

    expected_receipt = {
        "issue": 35,
        "protocol_version": PROTOCOL,
        "status": "pass",
        "repository_tests_passed": report["checks"]["repository_tests_passed"],
        "integration_tests_passed": report["checks"]["integration_tests_passed"],
        "labels_included": False,
        "test_accessed": False,
        "evaluation_claim": False,
    }
    for key, value in expected_receipt.items():
        if receipt.get(key) != value:
            raise ValueError(f"Clean reproduction receipt field {key!r} differs.")
    if receipt["git"].get("git.dirty") != "false":
        raise ValueError("Reproduction started from a dirty source worktree.")
    hash_contract = {
        report_path: receipt["report_sha256"],
        freeze_path: receipt["freeze_sha256"],
        quality_log_path: receipt["quality_log_sha256"],
        integration_log_path: receipt["integration_log_sha256"],
    }
    for path, expected_hash in hash_contract.items():
        if file_sha256(path) != expected_hash:
            raise ValueError(f"Reproduction evidence hash differs: {path.name}")
    freeze = freeze_path.read_text(encoding="utf-8").lower()
    for package in ("lightgbm", "mlflow", "pandas", "pytest", "ruff"):
        if f"{package}==" not in freeze:
            raise ValueError(f"Resolved dependency missing from freeze: {package}")

    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", receipt["source_commit"], head],
        cwd=ROOT,
        check=False,
    )
    if ancestor.returncode != 0:
        raise ValueError("Reproduced source commit is not an ancestor of current HEAD.")

    client = MlflowClient(tracking_uri=args.tracking_uri or sqlite_tracking_uri())
    run = client.get_run(receipt["reproduction_run_id"])
    required_tags = {
        "phase": "phase-4",
        "issue": "35",
        "run_stage": "clean_environment_reproduction",
        "reproduction_status": "pass",
        "external_services_used": "false",
        "production_snapshot_used": "false",
        "test_accessed": "false",
        "evaluation_claim": "false",
        "git.dirty": "false",
    }
    for key, value in required_tags.items():
        if run.data.tags.get(key) != value:
            raise ValueError(f"MLflow tag {key!r} differs from reproduction receipt.")

    print("Issue #35 acceptance checks passed")
    print(f"Run ID: {receipt['reproduction_run_id']}")
    print(f"Source commit: {receipt['source_commit']}")
    print(f"Clean Python: {report['isolated_environment']['python']}")
    print(f"Repository tests: {receipt['repository_tests_passed']}")
    print(f"Integration tests: {receipt['integration_tests_passed']}")
    print(
        "Resolved packages:",
        report["isolated_environment"]["resolved_package_count"],
    )
    print("Wheel SHA-256:", receipt["wheel_sha256"])
    print("External services used: false")
    print("Production snapshot used: false")
    print("Test accessed: false")
    print("Evaluation claim: false")


if __name__ == "__main__":
    main()
