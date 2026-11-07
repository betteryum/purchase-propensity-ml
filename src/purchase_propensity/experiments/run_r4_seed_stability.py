from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from purchase_propensity.data.local_snapshot import load_local_split
from purchase_propensity.evaluation.classification import (
    evaluate_probability_scores,
)
from purchase_propensity.evaluation.ranking import evaluate_ranking_scores
from purchase_propensity.experiments.run_regularized_lightgbm import (
    modeling_contract,
)
from purchase_propensity.features.contract import (
    FeatureContract,
    load_feature_contract,
)
from purchase_propensity.features.preprocessing import (
    build_linear_preprocessor,
    split_model_inputs,
)
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    configure_tracking,
    file_sha256,
    git_metadata,
)

ROOT = project_root()
DEFAULT_CONFIG = ROOT / "configs" / "phase3a_r4_seed_stability.yaml"
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_MANIFEST = (
    ROOT / "data" / "manifests" / "modeling_v1_train_validation_only.json"
)
DEFAULT_SCORECARD = ROOT / "reports" / "metrics" / "model_scorecard.json"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "phase3a"

LOCKED_SEEDS = (42, 628, 2026, 3407, 2027)
LOCKED_PARAMETERS = {
    "boosting_type": "gbdt",
    "objective": "binary",
    "metric": "average_precision",
    "learning_rate": 0.05,
    "num_leaves": 15,
    "max_depth": 5,
    "min_child_samples": 500,
    "min_child_weight": 1.0,
    "reg_alpha": 0.5,
    "reg_lambda": 5.0,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "scale_pos_weight": 1.0,
    "class_weight": None,
    "deterministic": True,
    "force_col_wise": True,
    "importance_type": "gain",
}

SCORE_METRICS = (
    "average_precision",
    "roc_auc",
    "log_loss",
    "brier_score",
    "precision_at_1pct",
    "recall_at_1pct",
    "lift_at_1pct",
    "weekly_min_lift_at_1pct",
    "weekly_max_lift_at_1pct",
)
HIGHER_IS_BETTER = {
    "average_precision",
    "roc_auc",
    "precision_at_1pct",
    "recall_at_1pct",
    "lift_at_1pct",
    "weekly_min_lift_at_1pct",
    "weekly_max_lift_at_1pct",
}
LOWER_IS_BETTER = {"log_loss", "brier_score"}
SUMMARY_METRICS = (
    *SCORE_METRICS,
    "fit_seconds",
    "transformed_feature_count",
)


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_protocol(config: dict[str, Any]) -> None:
    if config.get("version") != "phase3a-r4-seed-stability-v1":
        raise ValueError("Unexpected seed-stability protocol version.")
    if config.get("issue") != 57 or config.get("phase") != "phase-3a":
        raise ValueError("The protocol must remain bound to Phase 3A Issue #57.")
    if config.get("experiment_family") != "r4_seed_stability":
        raise ValueError("Unexpected experiment family.")
    governance = config.get("governance", {})
    if governance.get("test_accessed") is not False:
        raise ValueError("The protocol must declare test_accessed=false.")
    if governance.get("may_change_final_selection") is not False:
        raise ValueError("Seed stability cannot reopen final model selection.")
    if governance.get("selected_seed_remains") != 42:
        raise ValueError("The selected seed must remain 42.")
    data = config.get("data", {})
    if data.get("fit_split") != "train":
        raise ValueError("Seed stability must fit on the complete train split.")
    if data.get("evaluation_split") != "validation":
        raise ValueError("Seed stability must evaluate on validation.")
    if tuple(config.get("seeds", [])) != LOCKED_SEEDS:
        raise ValueError("Seed list or order differs from the predeclared protocol.")
    reference = config.get("reference", {})
    if reference.get("selected_seed") != 42:
        raise ValueError("Seed 42 must be the selected reference seed.")
    if reference.get("selected_source_run_id") != ("85a0150d05bf4961a892b1379bdc88b0"):
        raise ValueError("Selected R4 source-run identity drift detected.")
    if config.get("representation") != {
        "drop_features": ["distinct_device_categories_30d"],
        "categorical_min_frequency": 500,
        "expected_raw_features": 24,
        "expected_transformed_features": 182,
    }:
        raise ValueError("R4 representation drift detected.")
    model = config.get("model", {})
    if model.get("model_name") != "lgbm_r4_stochastic_regularized":
        raise ValueError("The frozen R4 model is required.")
    if model.get("selected_tree_count") != 168:
        raise ValueError("R4 must retain the frozen 168-tree count.")
    if model.get("parameters") != LOCKED_PARAMETERS:
        raise ValueError("R4 non-seed parameters differ from the frozen model.")
    evaluation = config.get("evaluation", {})
    if float(evaluation.get("top_fraction", -1)) != 0.01:
        raise ValueError("The frozen business capacity is top 1%.")
    if evaluation.get("logistic_comparison_is_descriptive_only") is not True:
        raise ValueError("Logistic comparisons must remain descriptive.")


def validate_train_validation_manifest(
    manifest: dict[str, Any], contract: FeatureContract
) -> None:
    if manifest.get("manifest_scope") != "train-validation-only-phase3a":
        raise ValueError("A dedicated train-validation Phase 3A manifest is required.")
    if manifest.get("downloaded_splits") != ["train", "validation"]:
        raise ValueError("The Phase 3A manifest must expose train and validation only.")
    if manifest.get("contract_version") != contract.version:
        raise ValueError("Manifest and feature-contract versions differ.")
    if manifest.get("source_table") != contract.full_table_name:
        raise ValueError("Manifest and feature-contract source tables differ.")
    records = manifest.get("files", [])
    if not records or {row.get("split") for row in records} != {
        "train",
        "validation",
    }:
        raise ValueError("The Phase 3A manifest contains an unapproved split record.")
    for split in ("train", "validation"):
        selected = [row for row in records if row["split"] == split]
        dates = [str(row["cutoff_date"]) for row in selected]
        if dates != sorted(dates) or len(dates) != len(set(dates)):
            raise ValueError(f"{split} manifest cutoffs are not unique and sorted.")
        rows = sum(int(row["rows"]) for row in selected)
        positives = sum(int(row["positives"]) for row in selected)
        if rows != contract.expected_split_rows[split]:
            raise ValueError(f"{split} manifest row total is incomplete.")
        if positives != contract.expected_split_positives[split]:
            raise ValueError(f"{split} manifest positive total is incomplete.")
        if any(f"split={split}" not in str(row["relative_path"]) for row in selected):
            raise ValueError(f"{split} manifest path is outside its split.")


def load_r4_source_spec(config: dict[str, Any]) -> dict[str, Any]:
    model = config["model"]
    path = ROOT / model["source_config"]
    if file_sha256(path) != model["source_config_sha256"]:
        raise ValueError("The Phase 3 R4 source configuration has changed.")
    source = load_yaml(path)
    matches = [
        row for row in source["candidates"] if row["name"] == model["model_name"]
    ]
    if len(matches) != 1:
        raise ValueError("Could not resolve exactly one frozen R4 specification.")
    spec = matches[0]
    for name, expected in LOCKED_PARAMETERS.items():
        if name in {
            "boosting_type",
            "objective",
            "metric",
            "class_weight",
            "deterministic",
            "force_col_wise",
            "importance_type",
        }:
            continue
        if spec.get(name) != expected:
            raise ValueError(f"R4 source parameter drift: {name}.")
    return spec


def build_r4_classifier(
    spec: dict[str, Any],
    *,
    seed: int,
    n_estimators: int,
    n_jobs: int,
    verbosity: int,
) -> LGBMClassifier:
    return LGBMClassifier(
        boosting_type="gbdt",
        objective="binary",
        metric="average_precision",
        n_estimators=n_estimators,
        learning_rate=float(spec["learning_rate"]),
        num_leaves=int(spec["num_leaves"]),
        max_depth=int(spec["max_depth"]),
        min_child_samples=int(spec["min_child_samples"]),
        min_child_weight=float(spec["min_child_weight"]),
        subsample=float(spec["subsample"]),
        subsample_freq=int(spec["subsample_freq"]),
        colsample_bytree=float(spec["colsample_bytree"]),
        reg_alpha=float(spec["reg_alpha"]),
        reg_lambda=float(spec["reg_lambda"]),
        scale_pos_weight=float(spec["scale_pos_weight"]),
        class_weight=None,
        random_state=seed,
        deterministic=True,
        force_col_wise=True,
        importance_type="gain",
        n_jobs=n_jobs,
        verbosity=verbosity,
    )


def resolved_model_parameters(classifier: LGBMClassifier) -> dict[str, Any]:
    actual = classifier.get_params(deep=False)
    names = [
        *LOCKED_PARAMETERS,
        "n_estimators",
        "random_state",
    ]
    return {name: actual[name] for name in names}


def nonseed_parameter_fingerprint(parameters: dict[str, Any]) -> str:
    return _canonical_sha256(
        {name: value for name, value in parameters.items() if name != "random_state"}
    )


def _one_percent_result(ranking: dict[str, Any]) -> dict[str, Any]:
    matches = [row for row in ranking["fractions"] if row["top_fraction"] == 0.01]
    if len(matches) != 1:
        raise ValueError("Expected exactly one top-1% ranking result.")
    return matches[0]


def metrics_from_evaluations(
    probability: dict[str, Any], ranking: dict[str, Any]
) -> dict[str, float]:
    at_one = _one_percent_result(ranking)
    micro = at_one["micro"]
    weekly = [float(row["tie_aware_expected_lift"]) for row in at_one["by_cutoff"]]
    return {
        "average_precision": float(probability["average_precision"]),
        "roc_auc": float(probability["roc_auc"]),
        "log_loss": float(probability["log_loss"]),
        "brier_score": float(probability["brier_score"]),
        "precision_at_1pct": float(micro["tie_aware_expected_precision"]),
        "recall_at_1pct": float(micro["tie_aware_expected_recall"]),
        "lift_at_1pct": float(micro["tie_aware_expected_lift"]),
        "weekly_min_lift_at_1pct": min(weekly),
        "weekly_max_lift_at_1pct": max(weekly),
    }


def _download_json(client: Any, run_id: str, artifact_path: str) -> dict[str, Any]:
    path = client.download_artifacts(run_id, artifact_path)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_seed_42_source_reference(
    client: Any, config: dict[str, Any]
) -> dict[str, Any]:
    run_id = config["reference"]["selected_source_run_id"]
    run = client.get_run(run_id)
    tags = run.data.tags
    if tags.get("model_name") != config["model"]["model_name"]:
        raise ValueError("Selected source run model-name mismatch.")
    if tags.get("test_accessed") != "false":
        raise ValueError("Selected source run reports test access.")
    if tags.get("git.dirty") != "false":
        raise ValueError("Selected source run was created from a dirty tree.")
    if int(run.data.params.get("selected_tree_count", -1)) != 168:
        raise ValueError("Selected source run tree-count mismatch.")
    probability = _download_json(client, run_id, "evaluation/probability.json")
    ranking = _download_json(client, run_id, "evaluation/ranking.json")
    return {
        "run_id": run_id,
        "git_commit": tags.get("git.commit"),
        "metrics": metrics_from_evaluations(probability, ranking),
        "probability": probability,
        "ranking": ranking,
    }


def load_logistic_reference(
    path: Path, config: dict[str, Any], contract: FeatureContract
) -> dict[str, Any]:
    expected_sha = config["reference"]["logistic_scorecard_sha256"]
    if file_sha256(path) != expected_sha:
        raise ValueError("Logistic scorecard identity has changed.")
    scorecard = json.loads(path.read_text(encoding="utf-8"))
    if scorecard.get("test_accessed") is not False:
        raise ValueError("Logistic scorecard reports test access.")
    if scorecard.get("contract_version") != contract.version:
        raise ValueError("Logistic scorecard contract mismatch.")
    result = scorecard["models"]["logistic_baseline"]
    return {
        "scorecard_sha256": expected_sha,
        "metrics": metrics_from_evaluations(result["probability"], result["ranking"]),
    }


def _row_identity_sha256(frame: pd.DataFrame, contract: FeatureContract) -> str:
    columns = [*contract.identifier_columns, contract.target]
    hashes = pd.util.hash_pandas_object(frame.loc[:, columns], index=False).to_numpy(
        dtype="uint64"
    )
    return hashlib.sha256(hashes.tobytes()).hexdigest()


def evaluate_seed(
    classifier: LGBMClassifier,
    transformed_validation: Any,
    validation_metadata: pd.DataFrame,
    validation_y: pd.Series,
) -> tuple[dict[str, Any], pd.DataFrame, float]:
    started = time.perf_counter()
    positive_index = int(np.flatnonzero(classifier.classes_ == 1)[0])
    scores = classifier.predict_proba(transformed_validation)[:, positive_index]
    scoring_seconds = time.perf_counter() - started
    probability = evaluate_probability_scores(validation_metadata, validation_y, scores)
    ranking = evaluate_ranking_scores(
        validation_metadata,
        validation_y,
        scores,
        top_fractions=(0.01,),
    )
    weekly = pd.DataFrame(_one_percent_result(ranking)["by_cutoff"])
    return (
        {
            "probability": probability,
            "ranking": ranking,
        },
        weekly,
        float(scoring_seconds),
    )


def experiment_fingerprint(
    *,
    config_sha256: str,
    contract_sha256: str,
    manifest_sha256: str,
    source_run_id: str,
    logistic_scorecard_sha256: str,
    seed: int,
) -> str:
    return _canonical_sha256(
        {
            "protocol": "phase3a-r4-seed-stability-v1",
            "config_sha256": config_sha256,
            "contract_sha256": contract_sha256,
            "manifest_sha256": manifest_sha256,
            "source_run_id": source_run_id,
            "logistic_scorecard_sha256": logistic_scorecard_sha256,
            "seed": seed,
        }
    )


def _mlflow_metrics(result: dict[str, Any]) -> dict[str, float]:
    names = [
        *SCORE_METRICS,
        "train_rows",
        "train_positives",
        "train_prevalence",
        "validation_rows",
        "validation_positives",
        "validation_prevalence",
        "raw_feature_count",
        "transformed_feature_count",
        "preprocessing_fit_transform_seconds",
        "validation_transform_seconds",
        "fit_seconds",
        "scoring_seconds",
    ]
    return {
        name: float(result[name])
        for name in names
        if math.isfinite(float(result[name]))
    }


def _existing_result(
    client: Any, experiment_id: str, fingerprint: str
) -> tuple[dict[str, Any], str] | None:
    matches = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.experiment_fingerprint = '{fingerprint}'",
        order_by=["attributes.start_time DESC"],
        max_results=20,
    )
    current = [
        run for run in matches if run.data.tags.get("record_status") == "current"
    ]
    if len(current) > 1:
        raise ValueError("Duplicate current MLflow evidence for one seed.")
    if not current:
        return None
    run = current[0]
    if run.data.tags.get("git.dirty") != "false":
        raise ValueError("Existing current seed evidence came from a dirty tree.")
    if run.data.tags.get("test_accessed") != "false":
        raise ValueError("Existing current seed evidence reports test access.")
    result = _download_json(client, run.info.run_id, "evidence/seed_result.json")
    if result.get("experiment_fingerprint") != fingerprint:
        raise ValueError("Downloaded seed result has a fingerprint mismatch.")
    return result, run.info.run_id


def _log_result(
    result: dict[str, Any],
    weekly: pd.DataFrame,
    pipeline: Pipeline,
    *,
    config_path: Path,
    contract_path: Path,
    manifest_path: Path,
    source_config_path: Path,
    scorecard_path: Path,
    config_sha256: str,
    contract_sha256: str,
    manifest_sha256: str,
    git: dict[str, str],
) -> str:
    tags = {
        "project": "purchase-propensity-ml",
        "phase": "phase-3a",
        "issue": "57",
        "run_stage": "robustness_audit",
        "experiment_family": "r4_seed_stability",
        "model_name": result["model_name"],
        "model_family": result["model_family"],
        "random_state": str(result["seed"]),
        "is_selected_reference_seed": str(result["seed"] == 42).lower(),
        "fit_split": "train",
        "evaluation_split": "validation",
        "test_accessed": "false",
        "selection_eligible": "false",
        "may_change_final_selection": "false",
        "record_status": "current",
        "protocol_version": result["protocol_version"],
        "data_contract_version": "modeling_v1",
        "data_manifest_sha256": manifest_sha256,
        "source_run_id": result["source_run_id"],
        "experiment_fingerprint": result["experiment_fingerprint"],
        **git,
    }
    parameters = {
        "random_state": result["seed"],
        "selected_tree_count": result["selected_tree_count"],
        "source_run_id": result["source_run_id"],
        "config_sha256": config_sha256,
        "contract_sha256": contract_sha256,
        "manifest_sha256": manifest_sha256,
        "nonseed_parameter_fingerprint": result["nonseed_parameter_fingerprint"],
        "model_parameters": json.dumps(result["model_parameters"], sort_keys=True),
        "representation": json.dumps(result["representation"], sort_keys=True),
    }
    with mlflow.start_run(
        run_name=f"r4_seed_stability_{result['seed']}", tags=tags
    ) as run:
        result["mlflow_run_id"] = run.info.run_id
        mlflow.log_params(parameters)
        mlflow.log_metrics(_mlflow_metrics(result))
        mlflow.log_dict(result, "evidence/seed_result.json")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weekly_path = root / "weekly_metrics.csv"
            model_path = root / f"r4_seed_{result['seed']}.joblib"
            weekly.to_csv(weekly_path, index=False)
            joblib.dump(pipeline, model_path)
            mlflow.log_artifact(str(weekly_path), artifact_path="evidence")
            mlflow.log_artifact(str(model_path), artifact_path="model")
        for path in [
            config_path,
            contract_path,
            manifest_path,
            source_config_path,
            scorecard_path,
        ]:
            mlflow.log_artifact(str(path), artifact_path="protocol")
        return run.info.run_id


def scorecard_row(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed": result["seed"],
        "is_selected_reference_seed": result["seed"] == 42,
        **{name: result[name] for name in SCORE_METRICS},
        "fit_seconds": result["fit_seconds"],
        "transformed_feature_count": result["transformed_feature_count"],
        "mlflow_run_id": result["mlflow_run_id"],
    }


def summary_rows(scorecard: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for metric in SUMMARY_METRICS:
        values = scorecard[metric].astype("float64")
        mean = float(values.mean())
        sample_sd = float(values.std(ddof=1))
        coefficient = None if mean == 0 else float(sample_sd / abs(mean))
        rows.append(
            {
                "metric": metric,
                "n_seeds": len(values),
                "mean": mean,
                "sample_sd": sample_sd,
                "coefficient_of_variation": coefficient,
                "min": float(values.min()),
                "max": float(values.max()),
            }
        )
    return rows


def logistic_comparison_rows(
    results: list[dict[str, Any]], logistic: dict[str, Any]
) -> list[dict[str, Any]]:
    rows = []
    for metric in SCORE_METRICS:
        if metric in HIGHER_IS_BETTER:
            favorable = "higher"
            count = sum(result[metric] > logistic[metric] for result in results)
        elif metric in LOWER_IS_BETTER:
            favorable = "lower"
            count = sum(result[metric] < logistic[metric] for result in results)
        else:
            raise ValueError(f"No comparison direction for metric: {metric}")
        rows.append(
            {
                "metric": metric,
                "favorable_direction": favorable,
                "logistic_reference": float(logistic[metric]),
                "r4_seeds_better": int(count),
                "total_seeds": len(results),
                "descriptive_only": True,
            }
        )
    return rows


def seed_42_reproduction(
    result: dict[str, Any], reference: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    if result["seed"] != 42:
        raise ValueError("Seed-42 reproduction requires the new seed-42 result.")
    tolerance = config["reference"]["reproduction_tolerance"]
    absolute = float(tolerance["absolute"])
    relative = float(tolerance["relative"])
    comparisons = []
    for metric in SCORE_METRICS:
        observed = float(result[metric])
        expected = float(reference["metrics"][metric])
        difference = observed - expected
        passed = math.isclose(
            observed,
            expected,
            rel_tol=relative,
            abs_tol=absolute,
        )
        comparisons.append(
            {
                "metric": metric,
                "source_value": expected,
                "new_seed_42_value": observed,
                "difference": difference,
                "absolute_difference": abs(difference),
                "within_tolerance": passed,
            }
        )
    return {
        "source_run_id": reference["run_id"],
        "new_seed_42_run_id": result["mlflow_run_id"],
        "absolute_tolerance": absolute,
        "relative_tolerance": relative,
        "all_metrics_within_tolerance": all(
            row["within_tolerance"] for row in comparisons
        ),
        "comparisons": comparisons,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen Phase 3A R4 five-seed stability audit."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--scorecard", type=Path, default=DEFAULT_SCORECARD)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--verbosity", type=int, default=-1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    validate_protocol(config)
    contract = load_feature_contract(args.contract)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    validate_train_validation_manifest(manifest, contract)
    if file_sha256(args.manifest) != config["data"]["manifest_sha256"]:
        raise ValueError("Train-validation manifest hash differs from protocol.")
    if file_sha256(args.contract) != config["data"]["feature_contract_sha256"]:
        raise ValueError("Feature-contract hash differs from protocol.")
    r4_spec = load_r4_source_spec(config)
    git = git_metadata()
    if git["git.dirty"] != "false" or git["git.commit"] == "unknown":
        raise RuntimeError(
            "Final Phase 3A evidence requires a committed, clean Git worktree."
        )

    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )
    source_reference = load_seed_42_source_reference(client, config)
    logistic_reference = load_logistic_reference(args.scorecard, config, contract)
    config_sha = file_sha256(args.config)
    contract_sha = file_sha256(args.contract)
    manifest_sha = file_sha256(args.manifest)

    print("Loading complete train and validation splits from the safe manifest ...")
    train = load_local_split(
        "train",
        contract,
        columns=contract.download_columns,
        manifest_path=args.manifest,
    )
    validation = load_local_split(
        "validation",
        contract,
        columns=contract.download_columns,
        manifest_path=args.manifest,
    )
    train_identity = _row_identity_sha256(train, contract)
    validation_identity = _row_identity_sha256(validation, contract)
    model_contract = modeling_contract(
        contract, config["representation"]["drop_features"]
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

    print("Fitting one shared deterministic preprocessor on train only ...")
    preprocessor = build_linear_preprocessor(
        model_contract,
        categorical_min_frequency=int(
            config["representation"]["categorical_min_frequency"]
        ),
    )
    started = time.perf_counter()
    transformed_train = preprocessor.fit_transform(train_inputs.X, train_inputs.y)
    preprocessing_seconds = time.perf_counter() - started
    started = time.perf_counter()
    transformed_validation = preprocessor.transform(validation_inputs.X)
    validation_transform_seconds = time.perf_counter() - started
    transformed_count = int(transformed_train.shape[1])
    if transformed_count != int(
        config["representation"]["expected_transformed_features"]
    ):
        raise ValueError(
            "Transformed feature count differs from the frozen representation: "
            f"{transformed_count}."
        )
    train_y = train_inputs.y
    validation_y = validation_inputs.y
    validation_metadata = validation_inputs.metadata
    del train_inputs, validation_inputs
    gc.collect()

    results: list[dict[str, Any]] = []
    weekly_frames: list[pd.DataFrame] = []
    registry_rows: list[dict[str, Any]] = []
    for seed in config["seeds"]:
        seed = int(seed)
        fingerprint = experiment_fingerprint(
            config_sha256=config_sha,
            contract_sha256=contract_sha,
            manifest_sha256=manifest_sha,
            source_run_id=source_reference["run_id"],
            logistic_scorecard_sha256=logistic_reference["scorecard_sha256"],
            seed=seed,
        )
        existing = _existing_result(client, experiment_id, fingerprint)
        if existing is not None:
            result, run_id = existing
            result["mlflow_run_id"] = run_id
            weekly = pd.DataFrame(
                _one_percent_result(result["ranking_evaluation"])["by_cutoff"]
            )
            weekly.insert(0, "seed", seed)
            status = "existing"
            print(f"Keeping existing seed {seed}: {run_id}")
        else:
            print(f"Fitting frozen R4 with random_state={seed} ...")
            classifier = build_r4_classifier(
                r4_spec,
                seed=seed,
                n_estimators=int(config["model"]["selected_tree_count"]),
                n_jobs=args.n_jobs,
                verbosity=args.verbosity,
            )
            parameters = resolved_model_parameters(classifier)
            started = time.perf_counter()
            classifier.fit(transformed_train, train_y)
            fit_seconds = time.perf_counter() - started
            evaluation, weekly, scoring_seconds = evaluate_seed(
                classifier,
                transformed_validation,
                validation_metadata,
                validation_y,
            )
            metrics = metrics_from_evaluations(
                evaluation["probability"], evaluation["ranking"]
            )
            result = {
                "protocol_version": config["version"],
                "issue": 57,
                "phase": "phase-3a",
                "experiment_family": "r4_seed_stability",
                "experiment_fingerprint": fingerprint,
                "seed": seed,
                "is_selected_reference_seed": seed == 42,
                "selected_seed_remains": 42,
                "model_name": config["model"]["model_name"],
                "model_family": config["model"]["model_family"],
                "source_run_id": source_reference["run_id"],
                "selected_tree_count": int(config["model"]["selected_tree_count"]),
                "test_accessed": False,
                "may_change_final_selection": False,
                "fit_split": "train",
                "evaluation_split": "validation",
                "train_rows": len(train_y),
                "train_positives": int(train_y.sum()),
                "train_prevalence": float(train_y.mean()),
                "validation_rows": len(validation_y),
                "validation_positives": int(validation_y.sum()),
                "validation_prevalence": float(validation_y.mean()),
                "train_identity_sha256": train_identity,
                "validation_identity_sha256": validation_identity,
                "raw_feature_count": len(model_contract.model_features),
                "transformed_feature_count": transformed_count,
                "preprocessing_fit_transform_seconds": float(preprocessing_seconds),
                "validation_transform_seconds": float(validation_transform_seconds),
                "fit_seconds": float(fit_seconds),
                "scoring_seconds": scoring_seconds,
                "model_parameters": parameters,
                "nonseed_parameter_fingerprint": (
                    nonseed_parameter_fingerprint(parameters)
                ),
                "representation": config["representation"],
                **metrics,
                "probability_evaluation": evaluation["probability"],
                "ranking_evaluation": evaluation["ranking"],
            }
            weekly.insert(0, "seed", seed)
            pipeline = Pipeline(
                [("preprocessor", preprocessor), ("classifier", classifier)]
            )
            run_id = _log_result(
                result,
                weekly,
                pipeline,
                config_path=args.config,
                contract_path=args.contract,
                manifest_path=args.manifest,
                source_config_path=ROOT / config["model"]["source_config"],
                scorecard_path=args.scorecard,
                config_sha256=config_sha,
                contract_sha256=contract_sha,
                manifest_sha256=manifest_sha,
                git=git,
            )
            result["mlflow_run_id"] = run_id
            status = "created"
            del classifier, pipeline
            gc.collect()
        results.append(result)
        weekly_frames.append(weekly)
        registry_rows.append(
            {
                "seed": seed,
                "run_id": run_id,
                "status": status,
                "experiment_fingerprint": fingerprint,
            }
        )

    seed_order = {seed: index for index, seed in enumerate(LOCKED_SEEDS)}
    results.sort(key=lambda row: seed_order[int(row["seed"])])
    scorecard = pd.DataFrame([scorecard_row(row) for row in results])
    summaries = summary_rows(scorecard)
    summary_frame = pd.DataFrame(summaries)
    logistic_comparisons = logistic_comparison_rows(
        results, logistic_reference["metrics"]
    )
    logistic_frame = pd.DataFrame(logistic_comparisons)
    seed_42_result = next(row for row in results if row["seed"] == 42)
    reproduction = seed_42_reproduction(seed_42_result, source_reference, config)
    weekly_frame = pd.concat(weekly_frames, ignore_index=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scorecard.to_csv(args.output_dir / "r4_seed_stability_scorecard.csv", index=False)
    summary_frame.to_csv(args.output_dir / "r4_seed_stability_summary.csv", index=False)
    logistic_frame.to_csv(
        args.output_dir / "r4_seed_stability_logistic_comparison.csv",
        index=False,
    )
    weekly_frame.to_csv(
        args.output_dir / "r4_seed_stability_weekly_metrics.csv", index=False
    )
    _write_json(
        args.output_dir / "r4_seed_stability_reference_comparison.json",
        reproduction,
    )
    registry = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "issue": 57,
        "phase": "phase-3a",
        "experiment": args.experiment,
        "experiment_family": "r4_seed_stability",
        "protocol_version": config["version"],
        "git": git,
        "source_run_id": source_reference["run_id"],
        "selected_seed_remains": 42,
        "test_accessed": False,
        "runs": registry_rows,
    }
    _write_json(args.output_dir / "r4_seed_stability_registry.json", registry)
    payload = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "issue": 57,
        "phase": "phase-3a",
        "experiment_family": "r4_seed_stability",
        "protocol_version": config["version"],
        "contract_version": contract.version,
        "config_sha256": config_sha,
        "contract_sha256": contract_sha,
        "manifest_sha256": manifest_sha,
        "source_table": contract.full_table_name,
        "git": git,
        "test_accessed": False,
        "may_change_final_selection": False,
        "selected_seed_remains": 42,
        "predeclared_seeds": list(LOCKED_SEEDS),
        "source_reference": {
            "run_id": source_reference["run_id"],
            "git_commit": source_reference["git_commit"],
            "metrics": source_reference["metrics"],
        },
        "logistic_reference": logistic_reference,
        "seed_42_reproduction": reproduction,
        "results": results,
        "summaries": summaries,
        "logistic_comparisons": logistic_comparisons,
    }
    _write_json(args.output_dir / "r4_seed_stability_results.json", payload)
    print("Issue #57 five-seed stability audit completed without seed selection.")
    print(f"Seed 42 reproduction: {reproduction['all_metrics_within_tolerance']}")
    print(f"Results: {args.output_dir / 'r4_seed_stability_results.json'}")
    print(f"Registry: {args.output_dir / 'r4_seed_stability_registry.json'}")


if __name__ == "__main__":
    main()
