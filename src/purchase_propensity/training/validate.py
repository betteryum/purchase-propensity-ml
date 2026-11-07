from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mlflow import MlflowClient

from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import file_sha256, sqlite_tracking_uri
from purchase_propensity.training.config import load_phase4_training_config

ROOT = project_root()
DEFAULT_CONFIG = ROOT / "configs" / "phase4_training.yaml"


def validate_receipt_payload(
    receipt: dict[str, Any],
    *,
    config_fingerprint: str,
    model_path: Path,
) -> None:
    expected = {
        "issue": 27,
        "protocol_version": "phase4-training-v1",
        "purpose": "deployment_candidate",
        "model_name": "lgbm_r4_stochastic_regularized",
        "source_run_id": "85a0150d05bf4961a892b1379bdc88b0",
        "fit_splits": ["train", "validation"],
        "fit_rows": 2_421_644,
        "fit_positives": 4_038,
        "raw_feature_count": 24,
        "test_accessed": False,
        "evaluation_claim": False,
    }
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError(
                f"Receipt field {key!r} differs from the frozen contract: "
                f"{receipt.get(key)!r} != {value!r}"
            )
    if receipt.get("config_fingerprint") != config_fingerprint:
        raise ValueError("Receipt config fingerprint does not match the YAML.")
    if receipt.get("git", {}).get("git.dirty") != "false":
        raise ValueError("Final training evidence did not start from clean Git.")
    if not receipt.get("phase4_run_id"):
        raise ValueError("Receipt is missing the Phase 4 MLflow run ID.")
    if int(receipt.get("transformed_feature_count", 0)) < 1:
        raise ValueError("Receipt has no transformed model features.")
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    if file_sha256(model_path) != receipt.get("model_sha256"):
        raise ValueError("Local model SHA-256 differs from the receipt.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate Issue #27 training evidence."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tracking-uri", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_phase4_training_config(args.config, repository_root=ROOT)
    receipt_path = config.resolve(ROOT, config.raw["outputs"]["receipt_path"])
    if not receipt_path.exists():
        raise FileNotFoundError(receipt_path)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    model_path = config.resolve(ROOT, receipt["model_path"])
    validate_receipt_payload(
        receipt,
        config_fingerprint=config.fingerprint,
        model_path=model_path,
    )

    tracking_uri = args.tracking_uri or sqlite_tracking_uri()
    client = MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(receipt["phase4_run_id"])
    required_tags = {
        "phase": "phase-4",
        "issue": "27",
        "run_stage": "deployment_candidate_training",
        "source_run_id": receipt["source_run_id"],
        "config_fingerprint": config.fingerprint,
        "test_accessed": "false",
        "evaluation_claim": "false",
        "git.dirty": "false",
    }
    for key, value in required_tags.items():
        if run.data.tags.get(key) != value:
            raise ValueError(f"MLflow tag {key!r} differs from the receipt contract.")

    print("Issue #27 acceptance checks passed")
    print(f"Run ID: {receipt['phase4_run_id']}")
    print(f"Rows: {receipt['fit_rows']:,}")
    print(f"Positives: {receipt['fit_positives']:,}")
    print(
        "Features: "
        f"{receipt['raw_feature_count']} -> "
        f"{receipt['transformed_feature_count']}"
    )
    print(f"Model SHA-256: {receipt['model_sha256']}")
    print("Test accessed: false")
    print("Evaluation claim: false")


if __name__ == "__main__":
    main()
