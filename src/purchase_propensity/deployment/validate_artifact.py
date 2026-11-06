from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

from mlflow import MlflowClient

from purchase_propensity.deployment.artifact import (
    ARTIFACT_FORMAT,
    load_unified_artifact,
)
from purchase_propensity.tracking.mlflow_utils import sqlite_tracking_uri


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RECEIPT = ROOT / "reports" / "phase4" / "artifact_receipt.json"


def validate_receipt(receipt: dict[str, Any]) -> None:
    expected = {
        "issue": 28,
        "protocol_version": ARTIFACT_FORMAT,
        "model_name": "lgbm_r4_stochastic_regularized",
        "contract_version": "modeling_v1",
        "source_training_run_id": "36408006d5684d9c88f0db4fd748dfd6",
        "source_model_sha256": (
            "61da89d137f3da118ccbe2f8c17773420570c9ec2a637cc63ee9ed8d1deae918"
        ),
        "raw_feature_count": 24,
        "transformed_feature_count": 186,
        "pipeline_steps": ["preprocessor", "classifier"],
        "probe_split": "train",
        "probe_rows": 512,
        "prediction_max_absolute_difference": 0.0,
        "test_accessed": False,
        "evaluation_claim": False,
    }
    for key, expected_value in expected.items():
        if receipt.get(key) != expected_value:
            raise ValueError(
                f"Artifact receipt field {key!r} differs from the contract: "
                f"{receipt.get(key)!r} != {expected_value!r}"
            )
    if receipt.get("git", {}).get("git.dirty") != "false":
        raise ValueError("Artifact was packaged from a dirty Git worktree.")
    if not receipt.get("artifact_run_id"):
        raise ValueError("Artifact receipt is missing its MLflow run ID.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the Issue #28 unified model artifact."
    )
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--tracking-uri", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    validate_receipt(receipt)
    artifact = load_unified_artifact(
        ROOT / receipt["artifact_path"],
        expected_sha256=receipt["artifact_sha256"],
    )

    current_versions = {
        key: version(distribution)
        for key, distribution in {
            "joblib": "joblib",
            "lightgbm": "lightgbm",
            "numpy": "numpy",
            "pandas": "pandas",
            "scikit-learn": "scikit-learn",
        }.items()
    }
    expected_versions = artifact.metadata["package_versions"]
    if expected_versions.get("python") != platform.python_version():
        raise ValueError(
            "Runtime Python differs from the artifact: "
            f"{platform.python_version()!r} != "
            f"{expected_versions.get('python')!r}"
        )
    for key, current in current_versions.items():
        if expected_versions.get(key) != current:
            raise ValueError(
                f"Runtime package {key} differs from the artifact: "
                f"{current!r} != {expected_versions.get(key)!r}"
            )

    client = MlflowClient(
        tracking_uri=args.tracking_uri or sqlite_tracking_uri()
    )
    run = client.get_run(receipt["artifact_run_id"])
    required_tags = {
        "phase": "phase-4",
        "issue": "28",
        "run_stage": "unified_artifact_packaging",
        "source_training_run_id": receipt["source_training_run_id"],
        "artifact_format": ARTIFACT_FORMAT,
        "test_accessed": "false",
        "evaluation_claim": "false",
        "git.dirty": "false",
    }
    for key, expected_value in required_tags.items():
        if run.data.tags.get(key) != expected_value:
            raise ValueError(
                f"MLflow tag {key!r} differs from the artifact receipt."
            )

    print("Issue #28 acceptance checks passed")
    print(f"Run ID: {receipt['artifact_run_id']}")
    print(f"Artifact format: {receipt['protocol_version']}")
    print(f"Artifact SHA-256: {receipt['artifact_sha256']}")
    print(f"Pipeline steps: {', '.join(receipt['pipeline_steps'])}")
    print(f"Raw features: {receipt['raw_feature_count']}")
    print(f"Probe rows: {receipt['probe_rows']}")
    print(
        "Prediction max absolute difference: "
        f"{receipt['prediction_max_absolute_difference']:.17g}"
    )
    print("Runtime versions match: true")
    print("Test accessed: false")
    print("Evaluation claim: false")


if __name__ == "__main__":
    main()
