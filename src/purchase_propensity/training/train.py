from __future__ import annotations

import argparse
import gc
import json
import tempfile
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import pandas as pd
from sklearn.pipeline import Pipeline

from purchase_propensity.data.local_snapshot import (
    load_local_split,
    read_manifest,
    records_for_split,
    validate_manifest,
)
from purchase_propensity.features.contract import FeatureContract, load_feature_contract
from purchase_propensity.features.preprocessing import (
    build_linear_preprocessor,
    split_model_inputs,
)
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import (
    configure_tracking,
    file_sha256,
    git_metadata,
)
from purchase_propensity.training.config import (
    Phase4TrainingConfig,
    load_phase4_training_config,
)

ROOT = project_root()
DEFAULT_CONFIG = ROOT / "configs" / "phase4_training.yaml"


def modeling_contract(
    contract: FeatureContract,
    drop_features: list[str],
) -> FeatureContract:
    dropped = set(drop_features)
    unknown = dropped - set(contract.model_features)
    if unknown:
        raise ValueError(f"Unknown dropped features: {sorted(unknown)}")
    result = replace(
        contract,
        numeric_features=tuple(
            value for value in contract.numeric_features if value not in dropped
        ),
        categorical_features=tuple(
            value for value in contract.categorical_features if value not in dropped
        ),
    )
    if not result.model_features:
        raise ValueError("The production modeling contract cannot be empty.")
    return result


def build_classifier(
    parameters: dict[str, Any],
    *,
    n_jobs: int,
    verbosity: int,
) -> lgb.LGBMClassifier:
    model_parameters = dict(parameters)
    family = model_parameters.pop("family")
    if family != "lightgbm":
        raise ValueError(f"Unsupported model family: {family}")
    return lgb.LGBMClassifier(
        **model_parameters,
        importance_type="gain",
        n_jobs=n_jobs,
        verbosity=verbosity,
    )


def validate_data_contract(
    config: Phase4TrainingConfig,
    contract: FeatureContract,
    *,
    manifest_path: Path,
) -> dict[str, int]:
    manifest = read_manifest(manifest_path)
    validate_manifest(manifest, contract)
    rows = 0
    positives = 0
    for split in config.fit_splits:
        records = records_for_split(manifest, contract, split)
        rows += sum(int(record["rows"]) for record in records)
        positives += sum(int(record["positives"]) for record in records)
    expected_rows = int(config.raw["data"]["expected_rows"])
    expected_positives = int(config.raw["data"]["expected_positives"])
    if rows != expected_rows or positives != expected_positives:
        raise ValueError(
            "Combined snapshot totals violate the Phase 4 contract: "
            f"rows={rows:,}/{expected_rows:,}; "
            f"positives={positives:,}/{expected_positives:,}"
        )
    return {"rows": rows, "positives": positives}


def load_fit_frame(
    config: Phase4TrainingConfig,
    contract: FeatureContract,
    *,
    manifest_path: Path,
) -> pd.DataFrame:
    frames = [
        load_local_split(
            split,
            contract,
            columns=contract.download_columns,
            manifest_path=manifest_path,
            root=ROOT,
        )
        for split in config.fit_splits
    ]
    result = pd.concat(frames, ignore_index=True)
    if len(result) != int(config.raw["data"]["expected_rows"]):
        raise ValueError("Loaded Phase 4 row count differs from the configuration.")
    if int(result[contract.target].sum()) != int(
        config.raw["data"]["expected_positives"]
    ):
        raise ValueError(
            "Loaded Phase 4 positive count differs from the configuration."
        )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the frozen Phase 4 deployment-style candidate."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--verbosity", type=int, default=-1)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_phase4_training_config(args.config, repository_root=ROOT)
    data_config = config.raw["data"]
    contract_path = config.resolve(ROOT, data_config["contract_path"])
    manifest_path = config.resolve(ROOT, data_config["manifest_path"])
    contract = load_feature_contract(contract_path)
    totals = validate_data_contract(
        config,
        contract,
        manifest_path=manifest_path,
    )
    model_contract = modeling_contract(
        contract,
        config.raw["representation"]["drop_features"],
    )
    if len(model_contract.model_features) != int(
        config.raw["representation"]["expected_raw_features"]
    ):
        raise ValueError("Raw feature count violates the Phase 4 configuration.")

    print("Phase 4 training configuration validated")
    print(f"Protocol: {config.raw['version']}")
    print(f"Model: {config.raw['source_selection']['model_name']}")
    print(f"Fit splits: {', '.join(config.fit_splits)}")
    print(f"Rows: {totals['rows']:,}")
    print(f"Positives: {totals['positives']:,}")
    print(f"Config fingerprint: {config.fingerprint}")
    print("Test accessed: false")
    print("Evaluation claim: false")
    if args.validate_only:
        print("Validation-only mode completed; no model was fitted.")
        return

    git_tags = git_metadata(ROOT)
    require_clean = bool(config.raw["tracking"]["require_clean_git"])
    if require_clean and git_tags["git.dirty"] != "false" and not args.allow_dirty:
        raise RuntimeError(
            "Final Issue #27 evidence requires a clean Git worktree. "
            "Commit the implementation, then rerun training."
        )

    print("Loading complete train + validation snapshot ...")
    frame = load_fit_frame(config, contract, manifest_path=manifest_path)
    inputs = split_model_inputs(
        frame.loc[:, list(model_contract.download_columns)],
        model_contract,
    )
    cutoff_dates = pd.to_datetime(inputs.metadata["cutoff_date"])
    split_values = sorted(inputs.metadata[contract.split_column].unique().tolist())
    del frame
    gc.collect()

    preprocessor = build_linear_preprocessor(
        model_contract,
        categorical_min_frequency=int(
            config.raw["representation"]["categorical_min_frequency"]
        ),
    )
    classifier = build_classifier(
        config.model_parameters,
        n_jobs=args.n_jobs,
        verbosity=args.verbosity,
    )
    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])
    print("Fitting frozen R4 on train + validation ...")
    started = time.perf_counter()
    pipeline.fit(inputs.X, inputs.y)
    fit_seconds = time.perf_counter() - started

    transformed_count = len(
        pipeline.named_steps["preprocessor"].get_feature_names_out()
    )
    model_path = config.resolve(ROOT, config.raw["outputs"]["model_path"])
    receipt_path = config.resolve(ROOT, config.raw["outputs"]["receipt_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    model_hash = file_sha256(model_path)

    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri,
        experiment_name=config.raw["tracking"]["experiment_name"],
    )
    client.set_experiment_tag(experiment_id, "stage", "pipeline")
    client.set_experiment_tag(experiment_id, "test_policy", "consumed_and_locked")
    client.set_experiment_tag(experiment_id, "issue", "27")
    tags = {
        "project": "purchase-propensity-ml",
        "phase": "phase-4",
        "issue": "27",
        "run_stage": "deployment_candidate_training",
        "model_name": config.raw["source_selection"]["model_name"],
        "source_run_id": config.raw["source_selection"]["source_run_id"],
        "data_contract_version": contract.version,
        "training_protocol": config.raw["version"],
        "config_fingerprint": config.fingerprint,
        "test_accessed": "false",
        "evaluation_claim": "false",
        **git_tags,
    }
    with mlflow.start_run(
        run_name="phase4_lgbm_r4_train_validation",
        tags=tags,
    ) as run:
        run_id = run.info.run_id
        mlflow.log_params(
            {
                "fit_splits": json.dumps(config.fit_splits),
                "fit_rows": len(inputs.y),
                "fit_positives": int(inputs.y.sum()),
                "raw_feature_count": len(model_contract.model_features),
                "transformed_feature_count": transformed_count,
                "reference_train_only_transformed_features": config.raw[
                    "representation"
                ]["reference_train_only_transformed_features"],
                "categorical_min_frequency": config.raw["representation"][
                    "categorical_min_frequency"
                ],
                "dropped_features": json.dumps(
                    config.raw["representation"]["drop_features"]
                ),
                **{
                    f"model__{key}": value
                    for key, value in config.model_parameters.items()
                },
            }
        )
        mlflow.log_metrics(
            {
                "fit_seconds": float(fit_seconds),
                "fit_rows": float(len(inputs.y)),
                "fit_positives": float(inputs.y.sum()),
                "fit_positive_rate": float(inputs.y.mean()),
            }
        )
        receipt = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "issue": 27,
            "protocol_version": config.raw["version"],
            "purpose": config.raw["purpose"],
            "model_name": config.raw["source_selection"]["model_name"],
            "source_run_id": config.raw["source_selection"]["source_run_id"],
            "phase4_run_id": run_id,
            "config_fingerprint": config.fingerprint,
            "contract_version": contract.version,
            "fit_splits": split_values,
            "fit_rows": len(inputs.y),
            "fit_positives": int(inputs.y.sum()),
            "fit_positive_rate": float(inputs.y.mean()),
            "first_cutoff": cutoff_dates.min().date().isoformat(),
            "last_cutoff": cutoff_dates.max().date().isoformat(),
            "raw_feature_count": len(model_contract.model_features),
            "transformed_feature_count": transformed_count,
            "model_path": model_path.relative_to(ROOT).as_posix(),
            "model_sha256": model_hash,
            "fit_seconds": float(fit_seconds),
            "git": git_tags,
            "test_accessed": False,
            "evaluation_claim": False,
        }
        receipt_path.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        mlflow.log_artifact(str(args.config), artifact_path="training")
        mlflow.log_artifact(str(contract_path), artifact_path="training")
        mlflow.log_artifact(str(receipt_path), artifact_path="training")
        with tempfile.TemporaryDirectory() as directory:
            staged_model = Path(directory) / model_path.name
            staged_model.write_bytes(model_path.read_bytes())
            mlflow.log_artifact(str(staged_model), artifact_path="model")

    print("Issue #27 configuration-driven training completed")
    print(f"MLflow run: {run_id}")
    print(f"Rows: {len(inputs.y):,}")
    print(f"Positives: {int(inputs.y.sum()):,}")
    print(f"Features: {len(model_contract.model_features)} -> {transformed_count}")
    print(f"Fit seconds: {fit_seconds:.2f}")
    print(f"Model: {model_path}")
    print(f"Receipt: {receipt_path}")
    print("Test accessed: false")
    print("Evaluation claim: false")


if __name__ == "__main__":
    main()
