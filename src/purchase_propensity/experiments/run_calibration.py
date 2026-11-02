from __future__ import annotations

import argparse
import gc
import hashlib
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import yaml

from purchase_propensity.data.local_snapshot import (
    DEFAULT_MANIFEST,
    load_local_split,
)
from purchase_propensity.evaluation.classification import evaluate_probability_scores
from purchase_propensity.evaluation.ranking import (
    DEFAULT_TOP_FRACTIONS,
    evaluate_ranking_scores,
)
from purchase_propensity.experiments.calibration import (
    IsotonicCalibrator,
    SigmoidCalibrator,
    calibration_diagnostics,
    lightgbm_margin,
    reliability_table,
    subset_inputs,
    temporal_calibration_split,
)
from purchase_propensity.experiments.run_regularized_lightgbm import (
    fit_full_train,
    modeling_contract,
    select_tree_count,
    temporal_inner_split,
)
from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.features.preprocessing import split_model_inputs
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    build_run_metrics,
    configure_tracking,
    git_metadata,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_CONFIG = ROOT / "configs" / "phase3_calibration.yaml"
DEFAULT_LGBM_CONFIG = ROOT / "configs" / "phase3_regularized_lightgbm.yaml"
DEFAULT_REGISTRY = ROOT / "reports" / "metrics" / "calibration_registry.json"


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_model_artifact(client: Any, run_id: str) -> Any:
    artifact_root = Path(client.download_artifacts(run_id, "model"))
    candidates = sorted(artifact_root.rglob("*.joblib"))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one joblib artifact for {run_id}; found {len(candidates)}."
        )
    return joblib.load(candidates[0])


def evaluate_scores(metadata: Any, y: Any, probability: np.ndarray) -> dict[str, Any]:
    return {
        "probability": evaluate_probability_scores(metadata, y, probability),
        "ranking": evaluate_ranking_scores(
            metadata,
            y,
            probability,
            top_fractions=DEFAULT_TOP_FRACTIONS,
        ),
        "scoring_seconds": 0.0,
    }


def lift_one_percent(result: dict[str, Any]) -> float:
    row = next(
        item
        for item in result["ranking"]["fractions"]
        if item["top_percent"] == 1.0
    )
    return float(row["micro"]["tie_aware_expected_lift"])


def fingerprint(
    config: dict[str, Any],
    base_name: str,
    base_run_id: str,
    method: str,
    source_spec: dict[str, Any],
    source_inner_validation: dict[str, Any],
) -> str:
    payload = {
        "protocol": config["version"],
        "base_name": base_name,
        "base_run_id": base_run_id,
        "method": method,
        "calibration_split": config["calibration_split"],
        "diagnostics": config["diagnostics"],
        "adoption_rule": config["adoption_rule"],
        "source_spec": source_spec,
        "source_inner_validation": source_inner_validation,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run train-tail probability calibration for R2 and R4."
    )
    parser.add_argument("--candidate", default="all")
    parser.add_argument("--method", default="all", choices=["all", "sigmoid", "isotonic"])
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--lgbm-config", type=Path, default=DEFAULT_LGBM_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--registry-output", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--verbosity", type=int, default=-1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    lgbm_config = load_yaml(args.lgbm_config)
    requested = list(config["base_candidates"])
    if args.candidate != "all":
        if args.candidate not in requested:
            raise ValueError(f"Candidate is not shortlisted: {args.candidate}")
        requested = [args.candidate]
    methods = list(config["methods"]) if args.method == "all" else [args.method]
    if config["adoption_rule"]["test_policy"] != "locked":
        raise ValueError("Issue #24 requires a locked test policy.")

    git = git_metadata()
    if git["git.dirty"] != "false":
        raise RuntimeError("Commit and clean the worktree before Issue #24 runs.")

    contract = load_feature_contract(args.contract)
    model_contract = modeling_contract(
        contract, config["representation"]["drop_features"]
    )
    print("Loading complete train and validation splits ...")
    train = load_local_split(
        "train", contract, columns=contract.download_columns, manifest_path=args.manifest
    )
    validation = load_local_split(
        "validation",
        contract,
        columns=contract.download_columns,
        manifest_path=args.manifest,
    )
    train_inputs = split_model_inputs(
        train.loc[:, list(model_contract.download_columns)],
        model_contract,
        expected_split="train",
    )
    validation_inputs = split_model_inputs(
        validation.loc[:, list(model_contract.download_columns)],
        model_contract,
        expected_split="validation",
    )
    del train, validation
    gc.collect()

    split_config = config["calibration_split"]
    temporal = temporal_calibration_split(
        train_inputs.metadata,
        calibration_cutoffs=int(split_config["calibration_cutoffs"]),
        purge_cutoffs=int(split_config["purge_cutoffs"]),
    )
    fit_inputs = subset_inputs(train_inputs, temporal.fit_indices)
    calibration_inputs = subset_inputs(train_inputs, temporal.calibration_indices)
    if int(calibration_inputs.y.sum()) < 100:
        raise ValueError("Calibration tail has too few positive examples.")

    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )
    specs = {row["name"]: row for row in lgbm_config["candidates"]}
    registry_rows: list[dict[str, Any]] = []

    for base_name in requested:
        source_runs = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=(
                "tags.issue = '50' AND tags.record_status = 'current' "
                f"AND tags.model_name = '{base_name}'"
            ),
            max_results=10,
        )
        if len(source_runs) != 1:
            raise ValueError(f"Expected one current source run for {base_name}.")
        source_run = source_runs[0]
        source_selected_trees = int(
            source_run.data.metrics["selected_tree_count"]
        )
        full_pipeline = load_model_artifact(client, source_run.info.run_id)

        print(f"Selecting leakage-safe calibration tree count for {base_name} ...")
        inner_config = lgbm_config["inner_validation"]
        calibration_inner = temporal_inner_split(
            fit_inputs.metadata,
            early_stopping_cutoffs=int(inner_config["early_stopping_cutoffs"]),
            purge_cutoffs=int(inner_config["purge_cutoffs"]),
        )
        calibration_selected_trees, calibration_stopping = select_tree_count(
            specs[base_name],
            fit_inputs,
            calibration_inner,
            model_contract,
            categorical_min_frequency=int(
                config["representation"]["categorical_min_frequency"]
            ),
            stopping_rounds=int(inner_config["stopping_rounds"]),
            min_delta=float(inner_config["min_delta"]),
            n_jobs=args.n_jobs,
            verbosity=args.verbosity,
        )
        print(f"Fitting temporal calibration source model for {base_name} ...")
        temporary_pipeline, _ = fit_full_train(
            specs[base_name],
            fit_inputs,
            model_contract,
            selected_tree_count=calibration_selected_trees,
            categorical_min_frequency=int(
                config["representation"]["categorical_min_frequency"]
            ),
            n_jobs=args.n_jobs,
            verbosity=args.verbosity,
        )
        calibration_probability = temporary_pipeline.predict_proba(
            calibration_inputs.X
        )[:, 1]
        calibration_margin = lightgbm_margin(
            temporary_pipeline, calibration_inputs.X
        )
        raw_validation_probability = full_pipeline.predict_proba(
            validation_inputs.X
        )[:, 1]
        raw_validation_margin = lightgbm_margin(
            full_pipeline, validation_inputs.X
        )
        raw_result = evaluate_scores(
            validation_inputs.metadata,
            validation_inputs.y,
            raw_validation_probability,
        )
        bins = int(config["diagnostics"]["reliability_bins"])
        raw_reliability = reliability_table(
            validation_inputs.y, raw_validation_probability, bins=bins
        )
        raw_calibration = calibration_diagnostics(raw_reliability)
        raw_metrics = build_run_metrics(raw_result)

        for method in methods:
            model_name = f"{base_name}_{method}_calibrated"
            key = fingerprint(
                config,
                base_name,
                source_run.info.run_id,
                method,
                specs[base_name],
                lgbm_config["inner_validation"],
            )
            matches = client.search_runs(
                experiment_ids=[experiment_id],
                filter_string=(
                    f"tags.experiment_fingerprint = '{key}' "
                    "AND tags.record_status = 'current'"
                ),
                max_results=20,
            )
            if len(matches) > 1:
                raise ValueError(f"Multiple current calibration runs: {model_name}")
            if matches and not args.force:
                print(f"Keeping existing {model_name}: {matches[0].info.run_id}")
                registry_rows.append(
                    {
                        "model_name": model_name,
                        "run_id": matches[0].info.run_id,
                        "status": "existing",
                    }
                )
                continue
            old_named = client.search_runs(
                experiment_ids=[experiment_id],
                filter_string=(
                    "tags.issue = '24' AND tags.record_status = 'current' "
                    f"AND tags.model_name = '{model_name}'"
                ),
                max_results=20,
            )
            for old in {run.info.run_id: run for run in [*matches, *old_named]}.values():
                client.set_tag(old.info.run_id, "record_status", "superseded")
                client.set_tag(old.info.run_id, "selection_eligible", "false")

            if method == "sigmoid":
                calibrator = SigmoidCalibrator().fit(
                    calibration_margin, calibration_inputs.y
                )
                calibrated = calibrator.predict(raw_validation_margin)
            else:
                calibrator = IsotonicCalibrator().fit(
                    calibration_probability, calibration_inputs.y
                )
                calibrated = calibrator.predict(raw_validation_probability)
            clip = float(config["diagnostics"]["probability_clip"])
            calibrated = np.clip(calibrated, clip, 1.0 - clip)
            result = evaluate_scores(
                validation_inputs.metadata, validation_inputs.y, calibrated
            )
            reliability = reliability_table(
                validation_inputs.y, calibrated, bins=bins
            )
            diagnostics = calibration_diagnostics(reliability)
            metrics = build_run_metrics(result)
            metrics.update(
                {
                    "raw_validation_log_loss": raw_metrics["validation_log_loss"],
                    "raw_validation_brier_score": raw_metrics[
                        "validation_brier_score"
                    ],
                    "raw_validation_average_precision": raw_metrics[
                        "validation_average_precision"
                    ],
                    "raw_validation_expected_lift_at_1pct": raw_metrics[
                        "validation_expected_lift_at_1pct"
                    ],
                    "raw_weekly_min_expected_lift_at_1pct": raw_metrics[
                        "weekly_min_expected_lift_at_1pct"
                    ],
                    "validation_mean_predicted_probability": float(
                        np.mean(calibrated)
                    ),
                    "raw_validation_mean_predicted_probability": float(
                        np.mean(raw_validation_probability)
                    ),
                    "validation_expected_calibration_error": diagnostics[
                        "expected_calibration_error"
                    ],
                    "validation_maximum_calibration_error": diagnostics[
                        "maximum_calibration_error"
                    ],
                    "raw_validation_expected_calibration_error": raw_calibration[
                        "expected_calibration_error"
                    ],
                    "raw_validation_maximum_calibration_error": raw_calibration[
                        "maximum_calibration_error"
                    ],
                    "log_loss_change_vs_raw": metrics["validation_log_loss"]
                    - raw_metrics["validation_log_loss"],
                    "brier_change_vs_raw": metrics["validation_brier_score"]
                    - raw_metrics["validation_brier_score"],
                    "ap_change_vs_raw": metrics["validation_average_precision"]
                    - raw_metrics["validation_average_precision"],
                    "lift_1pct_change_vs_raw": metrics[
                        "validation_expected_lift_at_1pct"
                    ]
                    - raw_metrics["validation_expected_lift_at_1pct"],
                    "weekly_min_lift_change_vs_raw": metrics[
                        "weekly_min_expected_lift_at_1pct"
                    ]
                    - raw_metrics["weekly_min_expected_lift_at_1pct"],
                    "calibration_rows": float(len(calibration_inputs.y)),
                    "calibration_positives": float(calibration_inputs.y.sum()),
                }
            )
            tags = {
                "project": "purchase-propensity-ml",
                "phase": "phase-3",
                "issue": "24",
                "model_name": model_name,
                "base_model_name": base_name,
                "model_family": "probability_calibration",
                "calibration_method": method,
                "run_stage": "calibration_experiment",
                "evaluation_split": "validation",
                "test_accessed": "false",
                "selection_eligible": "true",
                "record_status": "current",
                "experiment_fingerprint": key,
                "source_model_run_id": source_run.info.run_id,
                "data_contract_version": contract.version,
                **git,
            }
            params = {
                "base_model_name": base_name,
                "source_model_run_id": source_run.info.run_id,
                "calibration_method": method,
                "source_full_train_tree_count": source_selected_trees,
                "calibration_source_tree_count": calibration_selected_trees,
                "calibration_inner_fit_last_cutoff": calibration_inner.fit_cutoffs[-1],
                "calibration_inner_purge_cutoffs": json.dumps(
                    calibration_inner.purge_cutoffs
                ),
                "calibration_inner_early_stopping_cutoffs": json.dumps(
                    calibration_inner.early_stopping_cutoffs
                ),
                "calibration_fit_last_cutoff": temporal.fit_cutoffs[-1],
                "calibration_purge_cutoffs": json.dumps(temporal.purge_cutoffs),
                "calibration_cutoffs": json.dumps(temporal.calibration_cutoffs),
                "reliability_bins": bins,
                "reliability_strategy": "quantile",
            }
            with mlflow.start_run(run_name=model_name, tags=tags) as run:
                mlflow.log_params(params)
                mlflow.log_metrics(metrics)
                mlflow.log_dict(result["probability"], "evaluation/probability.json")
                mlflow.log_dict(result["ranking"], "evaluation/ranking.json")
                mlflow.log_dict(
                    calibration_stopping,
                    "calibration/source_model_early_stopping.json",
                )
                mlflow.log_artifact(str(args.config), artifact_path="calibration")
                mlflow.log_artifact(
                    str(args.lgbm_config), artifact_path="calibration"
                )
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    calibrator_path = root / f"{model_name}.joblib"
                    reliability_path = root / "reliability_quantile.csv"
                    raw_reliability_path = root / "raw_reliability_quantile.csv"
                    joblib.dump(calibrator, calibrator_path)
                    reliability.to_csv(reliability_path, index=False)
                    raw_reliability.to_csv(raw_reliability_path, index=False)
                    mlflow.log_artifact(str(calibrator_path), artifact_path="calibrator")
                    mlflow.log_artifact(str(reliability_path), artifact_path="diagnostics")
                    mlflow.log_artifact(
                        str(raw_reliability_path), artifact_path="diagnostics"
                    )
                run_id = run.info.run_id
            print(
                f"{model_name}: log_loss={metrics['validation_log_loss']:.8f} "
                f"({metrics['log_loss_change_vs_raw']:+.8f}), "
                f"Brier={metrics['validation_brier_score']:.8f}, "
                f"ECE={metrics['validation_expected_calibration_error']:.8f}, "
                f"AP={metrics['validation_average_precision']:.6f}, "
                f"Lift@1%={metrics['validation_expected_lift_at_1pct']:.3f}"
            )
            registry_rows.append(
                {
                    "model_name": model_name,
                    "base_model_name": base_name,
                    "method": method,
                    "run_id": run_id,
                    "status": "created",
                    "log_loss": metrics["validation_log_loss"],
                    "brier": metrics["validation_brier_score"],
                    "ece": metrics["validation_expected_calibration_error"],
                }
            )
        del temporary_pipeline, full_pipeline
        gc.collect()

    previous_rows: list[dict[str, Any]] = []
    if args.registry_output.exists():
        previous = json.loads(args.registry_output.read_text(encoding="utf-8"))
        previous_rows = list(previous.get("runs", []))
    replaced = {row["model_name"] for row in registry_rows}
    merged = [
        row for row in previous_rows if row.get("model_name") not in replaced
    ]
    merged.extend(registry_rows)
    output = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "issue": 24,
        "protocol_version": config["version"],
        "test_accessed": False,
        "runs": sorted(merged, key=lambda row: row["model_name"]),
    }
    args.registry_output.parent.mkdir(parents=True, exist_ok=True)
    args.registry_output.write_text(
        json.dumps(output, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"Registry: {args.registry_output}")


if __name__ == "__main__":
    main()
