from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml

from purchase_propensity.data.local_snapshot import (
    read_manifest,
    records_for_split,
    validate_manifest,
)
from purchase_propensity.deployment.artifact import (
    ARTIFACT_FORMAT,
    file_sha256,
    load_unified_artifact,
    validate_fitted_pipeline,
)
from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import (
    configure_tracking,
    git_metadata,
)
from purchase_propensity.training.config import load_phase4_training_config
from purchase_propensity.training.train import modeling_contract

ROOT = project_root()
DEFAULT_CONFIG = ROOT / "configs" / "phase4_artifact.yaml"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if config.get("version") != ARTIFACT_FORMAT or config.get("issue") != 28:
        raise ValueError("Artifact configuration has an unexpected protocol.")
    return config


def package_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "joblib": version("joblib"),
        "lightgbm": version("lightgbm"),
        "numpy": version("numpy"),
        "pandas": version("pandas"),
        "scikit-learn": version("scikit-learn"),
    }


def validate_source_receipt(
    receipt: dict[str, Any],
    config: dict[str, Any],
    source_model_path: Path,
) -> None:
    source = config["source"]
    expected = {
        "issue": 27,
        "protocol_version": "phase4-training-v1",
        "purpose": "deployment_candidate",
        "model_name": source["expected_model_name"],
        "phase4_run_id": source["expected_training_run_id"],
        "model_sha256": source["expected_source_model_sha256"],
        "test_accessed": False,
        "evaluation_claim": False,
    }
    for key, expected_value in expected.items():
        if receipt.get(key) != expected_value:
            raise ValueError(
                f"Source receipt field {key!r} differs from the Issue #28 "
                f"contract: {receipt.get(key)!r} != {expected_value!r}"
            )
    if receipt.get("git", {}).get("git.dirty") != "false":
        raise ValueError("Source model was trained from a dirty Git worktree.")
    if not source_model_path.is_file():
        raise FileNotFoundError(source_model_path)
    if file_sha256(source_model_path) != receipt["model_sha256"]:
        raise ValueError("Source model SHA-256 differs from its training receipt.")


def load_probe_frame(
    *,
    split: str,
    rows: int,
    raw_features: tuple[str, ...],
    categorical_features: tuple[str, ...],
    manifest_path: Path,
    contract_path: Path,
) -> pd.DataFrame:
    contract = load_feature_contract(contract_path)
    manifest = read_manifest(manifest_path)
    validate_manifest(manifest, contract)
    record = records_for_split(manifest, contract, split)[0]
    parquet_path = ROOT / record["relative_path"]
    if not parquet_path.is_file():
        raise FileNotFoundError(parquet_path)
    frame = pd.read_parquet(parquet_path, columns=list(raw_features)).head(rows)
    if len(frame) != rows:
        raise ValueError(f"Probe contains {len(frame)} rows; expected {rows}.")
    for column in categorical_features:
        frame[column] = frame[column].astype("string")
    return frame


def atomic_joblib_dump(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        joblib.dump(payload, temporary_path, compress=3, protocol=5)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package the fitted Phase 4 pipeline as one artifact."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--allow-dirty", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = read_config(config_path)
    source = config["source"]
    training_config_path = ROOT / source["training_config_path"]
    training_receipt_path = ROOT / source["training_receipt_path"]
    training_config = load_phase4_training_config(
        training_config_path,
        repository_root=ROOT,
    )
    training_receipt = read_json(training_receipt_path)
    source_model_path = ROOT / training_receipt["model_path"]
    validate_source_receipt(training_receipt, config, source_model_path)

    git_tags = git_metadata(ROOT)
    if (
        config["tracking"]["require_clean_git"]
        and git_tags["git.dirty"] != "false"
        and not args.allow_dirty
    ):
        raise RuntimeError(
            "Final Issue #28 evidence requires a clean Git worktree. "
            "Commit the implementation before packaging."
        )

    contract_path = ROOT / training_config.raw["data"]["contract_path"]
    manifest_path = ROOT / training_config.raw["data"]["manifest_path"]
    contract = load_feature_contract(contract_path)
    model_contract = modeling_contract(
        contract,
        training_config.raw["representation"]["drop_features"],
    )

    source_pipeline = validate_fitted_pipeline(joblib.load(source_model_path))
    metadata = {
        "artifact_created_at_utc": datetime.now(UTC).isoformat(),
        "model_name": training_receipt["model_name"],
        "contract_version": contract.version,
        "raw_features": list(model_contract.model_features),
        "numeric_features": list(model_contract.numeric_features),
        "categorical_features": list(model_contract.categorical_features),
        "source_model_sha256": training_receipt["model_sha256"],
        "source_training_run_id": training_receipt["phase4_run_id"],
        "source_training_commit": training_receipt["git"]["git.commit"],
        "training_config_fingerprint": training_receipt["config_fingerprint"],
        "package_versions": package_versions(),
        "test_accessed": False,
    }
    payload = {
        "format_version": ARTIFACT_FORMAT,
        "metadata": metadata,
        "pipeline": source_pipeline,
    }
    artifact_path = ROOT / config["outputs"]["artifact_path"]
    receipt_path = ROOT / config["outputs"]["receipt_path"]
    atomic_joblib_dump(payload, artifact_path)
    artifact_sha256 = file_sha256(artifact_path)
    loaded = load_unified_artifact(
        artifact_path,
        expected_sha256=artifact_sha256,
    )

    probe_config = config["probe"]
    probe = load_probe_frame(
        split=probe_config["split"],
        rows=int(probe_config["rows"]),
        raw_features=tuple(model_contract.model_features),
        categorical_features=tuple(model_contract.categorical_features),
        manifest_path=manifest_path,
        contract_path=contract_path,
    )
    source_probability = source_pipeline.predict_proba(probe)[:, 1]
    packaged_probability = loaded.predict_proba(probe)
    max_absolute_difference = float(
        np.max(np.abs(source_probability - packaged_probability))
    )
    tolerance = float(probe_config["absolute_tolerance"])
    if max_absolute_difference > tolerance:
        raise ValueError(
            "Packaged predictions differ from the source pipeline: "
            f"{max_absolute_difference} > {tolerance}"
        )

    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri,
        experiment_name=config["tracking"]["experiment_name"],
    )
    client.set_experiment_tag(experiment_id, "stage", "pipeline")
    client.set_experiment_tag(experiment_id, "issue", "28")
    tags = {
        "project": "purchase-propensity-ml",
        "phase": "phase-4",
        "issue": "28",
        "run_stage": "unified_artifact_packaging",
        "model_name": training_receipt["model_name"],
        "source_training_run_id": training_receipt["phase4_run_id"],
        "artifact_format": ARTIFACT_FORMAT,
        "test_accessed": "false",
        "evaluation_claim": "false",
        **git_tags,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with mlflow.start_run(
        run_name="phase4_unified_model_artifact",
        tags=tags,
    ) as run:
        receipt = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "issue": 28,
            "protocol_version": ARTIFACT_FORMAT,
            "artifact_run_id": run.info.run_id,
            "model_name": training_receipt["model_name"],
            "contract_version": contract.version,
            "source_training_run_id": training_receipt["phase4_run_id"],
            "source_model_path": training_receipt["model_path"],
            "source_model_sha256": training_receipt["model_sha256"],
            "artifact_path": artifact_path.relative_to(ROOT).as_posix(),
            "artifact_sha256": artifact_sha256,
            "raw_feature_count": len(model_contract.model_features),
            "transformed_feature_count": training_receipt["transformed_feature_count"],
            "pipeline_steps": list(source_pipeline.named_steps),
            "probe_split": probe_config["split"],
            "probe_rows": len(probe),
            "prediction_max_absolute_difference": max_absolute_difference,
            "package_versions": metadata["package_versions"],
            "git": git_tags,
            "test_accessed": False,
            "evaluation_claim": False,
        }
        receipt_path.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        mlflow.log_params(
            {
                "artifact_format": ARTIFACT_FORMAT,
                "raw_feature_count": len(model_contract.model_features),
                "transformed_feature_count": training_receipt[
                    "transformed_feature_count"
                ],
                "probe_split": probe_config["split"],
                "probe_rows": len(probe),
            }
        )
        mlflow.log_metric(
            "prediction_max_absolute_difference",
            max_absolute_difference,
        )
        mlflow.log_artifact(str(config_path), artifact_path="packaging")
        mlflow.log_artifact(str(receipt_path), artifact_path="packaging")
        mlflow.log_artifact(str(artifact_path), artifact_path="model")

    print("Issue #28 unified artifact packaging completed")
    print(f"MLflow run: {receipt['artifact_run_id']}")
    print(f"Source model SHA-256: {receipt['source_model_sha256']}")
    print(f"Artifact SHA-256: {receipt['artifact_sha256']}")
    print(f"Pipeline steps: {', '.join(receipt['pipeline_steps'])}")
    print(f"Features: {receipt['raw_feature_count']} raw")
    print(f"Probe rows: {receipt['probe_rows']}")
    print(
        "Prediction max absolute difference: "
        f"{receipt['prediction_max_absolute_difference']:.17g}"
    )
    print(f"Artifact: {artifact_path}")
    print(f"Receipt: {receipt_path}")
    print("Test accessed: false")
    print("Evaluation claim: false")


if __name__ == "__main__":
    main()
