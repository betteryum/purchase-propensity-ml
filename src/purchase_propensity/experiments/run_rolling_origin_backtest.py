from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import tempfile
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from purchase_propensity.data.local_snapshot import load_local_split
from purchase_propensity.evaluation.classification import (
    evaluate_probability_scores,
)
from purchase_propensity.evaluation.ranking import evaluate_ranking_scores
from purchase_propensity.experiments.run_regularized_lightgbm import (
    classifier_from_spec,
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
from purchase_propensity.models.train_logistic import build_logistic_pipeline
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    configure_tracking,
    file_sha256,
    git_metadata,
)

ROOT = project_root()
DEFAULT_CONFIG = ROOT / "configs" / "phase3a_rolling_origin.yaml"
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_MANIFEST = ROOT / "data" / "manifests" / "modeling_v1_train_only.json"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "phase3a"

LOCKED_FOLDS = (
    {
        "fold_id": 1,
        "last_training_cutoff": "2016-11-14",
        "purged_cutoffs": ["2016-11-21", "2016-11-28"],
        "evaluation_cutoffs": [
            "2016-12-05",
            "2016-12-12",
            "2016-12-19",
            "2016-12-26",
        ],
    },
    {
        "fold_id": 2,
        "last_training_cutoff": "2017-01-09",
        "purged_cutoffs": ["2017-01-16", "2017-01-23"],
        "evaluation_cutoffs": [
            "2017-01-30",
            "2017-02-06",
            "2017-02-13",
            "2017-02-20",
        ],
    },
    {
        "fold_id": 3,
        "last_training_cutoff": "2017-02-13",
        "purged_cutoffs": ["2017-02-20", "2017-02-27"],
        "evaluation_cutoffs": [
            "2017-03-06",
            "2017-03-13",
            "2017-03-20",
            "2017-03-27",
        ],
    },
    {
        "fold_id": 4,
        "last_training_cutoff": "2017-03-13",
        "purged_cutoffs": ["2017-03-20", "2017-03-27"],
        "evaluation_cutoffs": [
            "2017-04-03",
            "2017-04-10",
            "2017-04-17",
            "2017-04-24",
        ],
    },
)

LOCKED_LOGISTIC_PARAMETERS = {
    "solver": "newton-cholesky",
    "C": 1.0,
    "l1_ratio": 0.0,
    "class_weight": None,
    "fit_intercept": True,
    "tol": 0.0001,
    "max_iter": 100,
}

LOCKED_R4_PARAMETERS = {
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
    "deterministic": True,
    "force_col_wise": True,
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
    if config.get("version") != "phase3a-rolling-origin-v1":
        raise ValueError("Unexpected rolling-origin protocol version.")
    if config.get("issue") != 56 or config.get("phase") != "phase-3a":
        raise ValueError("The protocol must remain bound to Phase 3A Issue #56.")
    if config.get("experiment_family") != "rolling_origin_backtest":
        raise ValueError("Unexpected experiment family.")
    governance = config.get("governance", {})
    if governance.get("test_accessed") is not False:
        raise ValueError("The protocol must declare test_accessed=false.")
    if governance.get("may_change_final_selection") is not False:
        raise ValueError("This audit cannot change the final model selection.")
    if config.get("data", {}).get("split") != "train":
        raise ValueError("Rolling-origin evaluation is restricted to train.")
    if float(config.get("evaluation", {}).get("top_fraction", -1)) != 0.01:
        raise ValueError("The frozen business capacity is top 1%.")
    if config.get("folds") != list(LOCKED_FOLDS):
        raise ValueError("Fold definitions differ from the predeclared protocol.")

    models = config.get("models", {})
    logistic = models.get("logistic", {})
    r4 = models.get("r4", {})
    if logistic.get("model_name") != "logistic_baseline":
        raise ValueError("The approved Logistic baseline is required.")
    if logistic.get("parameters") != LOCKED_LOGISTIC_PARAMETERS:
        raise ValueError("Logistic parameters differ from the approved baseline.")
    if logistic.get("representation") != {
        "drop_features": [],
        "categorical_min_frequency": None,
    }:
        raise ValueError("Logistic representation drift detected.")
    if r4.get("model_name") != "lgbm_r4_stochastic_regularized":
        raise ValueError("The frozen R4 model is required.")
    if int(r4.get("selected_tree_count", -1)) != 168:
        raise ValueError("R4 must use the frozen 168-tree count.")
    if int(r4.get("random_state", -1)) != 42:
        raise ValueError("Issue #56 retains the selected R4 seed 42.")
    if r4.get("parameters") != LOCKED_R4_PARAMETERS:
        raise ValueError("R4 parameters differ from the frozen configuration.")
    if r4.get("representation") != {
        "drop_features": ["distinct_device_categories_30d"],
        "categorical_min_frequency": 500,
    }:
        raise ValueError("R4 representation drift detected.")


def validate_train_only_manifest(
    manifest: dict[str, Any], contract: FeatureContract
) -> None:
    if manifest.get("manifest_scope") != "train-only-phase3a":
        raise ValueError("A dedicated train-only Phase 3A manifest is required.")
    if manifest.get("downloaded_splits") != ["train"]:
        raise ValueError("The Phase 3A manifest must expose train only.")
    if manifest.get("contract_version") != contract.version:
        raise ValueError("Manifest and feature-contract versions differ.")
    if manifest.get("source_table") != contract.full_table_name:
        raise ValueError("Manifest and feature-contract source tables differ.")
    records = manifest.get("files", [])
    if not records or {row.get("split") for row in records} != {"train"}:
        raise ValueError("The Phase 3A manifest contains a non-train record.")
    dates = [str(row["cutoff_date"]) for row in records]
    if len(dates) != len(set(dates)) or dates != sorted(dates):
        raise ValueError("Train manifest cutoffs must be unique and sorted.")
    rows = sum(int(row["rows"]) for row in records)
    positives = sum(int(row["positives"]) for row in records)
    if rows != contract.expected_split_rows["train"]:
        raise ValueError("Train-only manifest row total is incomplete.")
    if positives != contract.expected_split_positives["train"]:
        raise ValueError("Train-only manifest positive total is incomplete.")
    for record in records:
        path = str(record.get("relative_path", ""))
        if "split=train" not in path:
            raise ValueError("Train manifest path is outside split=train.")


def build_fold_plans(
    config: dict[str, Any], manifest: dict[str, Any]
) -> list[dict[str, Any]]:
    records = {str(row["cutoff_date"]): row for row in manifest["files"]}
    all_cutoffs = tuple(sorted(records))
    plans: list[dict[str, Any]] = []
    for raw in config["folds"]:
        last = str(raw["last_training_cutoff"])
        purge = tuple(str(value) for value in raw["purged_cutoffs"])
        evaluation = tuple(str(value) for value in raw["evaluation_cutoffs"])
        referenced = {last, *purge, *evaluation}
        missing = referenced - set(all_cutoffs)
        if missing:
            raise ValueError(
                f"Fold {raw['fold_id']} references missing train cutoffs: "
                f"{sorted(missing)}"
            )
        position = all_cutoffs.index(last)
        if all_cutoffs[position + 1 : position + 3] != purge:
            raise ValueError(f"Fold {raw['fold_id']} does not purge two cutoffs.")
        if all_cutoffs[position + 3 : position + 7] != evaluation:
            raise ValueError(
                f"Fold {raw['fold_id']} evaluation cutoffs are not the next "
                "four weeks after the purge."
            )
        training = all_cutoffs[: position + 1]
        if set(training) & set(purge) or set(training) & set(evaluation):
            raise ValueError(f"Fold {raw['fold_id']} partitions overlap.")
        if set(purge) & set(evaluation):
            raise ValueError(f"Fold {raw['fold_id']} purge overlaps evaluation.")
        plans.append(
            {
                **raw,
                "training_cutoffs": list(training),
                "purged_cutoffs": list(purge),
                "evaluation_cutoffs": list(evaluation),
                "train_rows": sum(int(records[date]["rows"]) for date in training),
                "train_positives": sum(
                    int(records[date]["positives"]) for date in training
                ),
                "purged_rows": sum(int(records[date]["rows"]) for date in purge),
                "purged_positives": sum(
                    int(records[date]["positives"]) for date in purge
                ),
                "evaluation_rows": sum(
                    int(records[date]["rows"]) for date in evaluation
                ),
                "evaluation_positives": sum(
                    int(records[date]["positives"]) for date in evaluation
                ),
            }
        )
    return plans


def load_r4_spec(config: dict[str, Any]) -> dict[str, Any]:
    r4 = config["models"]["r4"]
    path = ROOT / r4["source_config"]
    if file_sha256(path) != r4["source_config_sha256"]:
        raise ValueError("The Phase 3 R4 source configuration has changed.")
    source = load_yaml(path)
    matches = [row for row in source["candidates"] if row["name"] == r4["model_name"]]
    if len(matches) != 1:
        raise ValueError("Could not resolve exactly one frozen R4 specification.")
    spec = matches[0]
    for name, expected in r4["parameters"].items():
        if name in {
            "boosting_type",
            "objective",
            "metric",
            "deterministic",
            "force_col_wise",
        }:
            continue
        if spec.get(name) != expected:
            raise ValueError(f"R4 source parameter drift: {name}.")
    return spec


def _row_identity_sha256(frame: pd.DataFrame, contract: FeatureContract) -> str:
    columns = [*contract.identifier_columns, contract.target]
    hashes = pd.util.hash_pandas_object(frame.loc[:, columns], index=False).to_numpy(
        dtype="uint64"
    )
    return hashlib.sha256(hashes.tobytes()).hexdigest()


def _build_pipeline(
    model_key: str,
    contract: FeatureContract,
    config: dict[str, Any],
    r4_spec: dict[str, Any],
    *,
    n_jobs: int,
    verbosity: int,
) -> tuple[Pipeline, FeatureContract]:
    if model_key == "logistic":
        model_contract = contract
        pipeline = build_logistic_pipeline(
            model_contract,
            max_iter=int(config["models"]["logistic"]["parameters"]["max_iter"]),
            verbose=max(0, verbosity),
        )
        actual = pipeline.named_steps["classifier"].get_params(deep=False)
        for name, expected in LOCKED_LOGISTIC_PARAMETERS.items():
            if actual[name] != expected:
                raise ValueError(f"Logistic builder drift: {name}.")
        return pipeline, model_contract

    if model_key != "r4":
        raise ValueError(f"Unknown model key: {model_key}")
    model_config = config["models"]["r4"]
    model_contract = modeling_contract(
        contract, model_config["representation"]["drop_features"]
    )
    preprocessor = build_linear_preprocessor(
        model_contract,
        categorical_min_frequency=int(
            model_config["representation"]["categorical_min_frequency"]
        ),
    )
    classifier = classifier_from_spec(
        r4_spec,
        n_estimators=int(model_config["selected_tree_count"]),
        scale_pos_weight=float(model_config["parameters"]["scale_pos_weight"]),
        n_jobs=n_jobs,
        verbosity=verbosity,
    )
    actual = classifier.get_params(deep=False)
    if actual["n_estimators"] != 168 or actual["random_state"] != 42:
        raise ValueError("R4 builder did not preserve trees and seed.")
    for name, expected in LOCKED_R4_PARAMETERS.items():
        if name in actual and actual[name] != expected:
            raise ValueError(f"R4 builder drift: {name}.")
    return Pipeline(
        [("preprocessor", preprocessor), ("classifier", classifier)]
    ), model_contract


def _one_percent_result(ranking: dict[str, Any]) -> dict[str, Any]:
    matches = [row for row in ranking["fractions"] if row["top_fraction"] == 0.01]
    if len(matches) != 1:
        raise ValueError("Expected exactly one top-1% ranking result.")
    return matches[0]


def run_model_fold(
    frame: pd.DataFrame,
    dates: pd.Series,
    contract: FeatureContract,
    config: dict[str, Any],
    r4_spec: dict[str, Any],
    plan: dict[str, Any],
    model_key: str,
    *,
    fingerprint: str,
    n_jobs: int,
    verbosity: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    pipeline, model_contract = _build_pipeline(
        model_key,
        contract,
        config,
        r4_spec,
        n_jobs=n_jobs,
        verbosity=verbosity,
    )
    training_mask = dates.isin(plan["training_cutoffs"])
    evaluation_mask = dates.isin(plan["evaluation_cutoffs"])
    purge_mask = dates.isin(plan["purged_cutoffs"])
    if (training_mask & evaluation_mask).any() or (purge_mask & evaluation_mask).any():
        raise ValueError("Fold masks overlap.")
    training_frame = frame.loc[training_mask, list(model_contract.download_columns)]
    evaluation_frame = frame.loc[evaluation_mask, list(model_contract.download_columns)]
    train_inputs = split_model_inputs(
        training_frame, model_contract, expected_split="train"
    )
    evaluation_inputs = split_model_inputs(
        evaluation_frame, model_contract, expected_split="train"
    )
    del training_frame, evaluation_frame
    gc.collect()
    if len(train_inputs.y) != int(plan["train_rows"]):
        raise ValueError("Fold training rows differ from the train-only manifest.")
    if len(evaluation_inputs.y) != int(plan["evaluation_rows"]):
        raise ValueError("Fold evaluation rows differ from the train-only manifest.")
    if int(train_inputs.y.sum()) != int(plan["train_positives"]):
        raise ValueError("Fold training positives differ from the manifest.")
    if int(evaluation_inputs.y.sum()) != int(plan["evaluation_positives"]):
        raise ValueError("Fold evaluation positives differ from the manifest.")

    fit_started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.fit(train_inputs.X, train_inputs.y)
    fit_seconds = time.perf_counter() - fit_started
    convergence = [
        str(item.message)
        for item in caught
        if issubclass(item.category, ConvergenceWarning)
    ]
    if convergence:
        raise RuntimeError(f"Logistic convergence failure: {convergence}")

    scoring_started = time.perf_counter()
    classifier = pipeline.named_steps["classifier"]
    positive_index = int(np.flatnonzero(classifier.classes_ == 1)[0])
    scores = pipeline.predict_proba(evaluation_inputs.X)[:, positive_index]
    scoring_seconds = time.perf_counter() - scoring_started
    probability = evaluate_probability_scores(
        evaluation_inputs.metadata, evaluation_inputs.y, scores
    )
    ranking = evaluate_ranking_scores(
        evaluation_inputs.metadata,
        evaluation_inputs.y,
        scores,
        top_fractions=(0.01,),
    )
    at_one = _one_percent_result(ranking)
    micro = at_one["micro"]
    weekly = pd.DataFrame(at_one["by_cutoff"])
    weekly_lifts = weekly["tie_aware_expected_lift"].astype("float64")
    model_config = config["models"][model_key]
    result = {
        "protocol_version": config["version"],
        "issue": 56,
        "phase": "phase-3a",
        "experiment_family": "rolling_origin_backtest",
        "experiment_fingerprint": fingerprint,
        "fold_id": int(plan["fold_id"]),
        "model_key": model_key,
        "model_name": model_config["model_name"],
        "model_family": model_config["model_family"],
        "approved_source_run_id": model_config["approved_source_run_id"],
        "selected_tree_count": (
            int(model_config["selected_tree_count"]) if model_key == "r4" else None
        ),
        "random_state": (
            int(model_config["random_state"]) if model_key == "r4" else None
        ),
        "test_accessed": False,
        "may_change_final_selection": False,
        "training_cutoffs": plan["training_cutoffs"],
        "last_training_cutoff": plan["last_training_cutoff"],
        "purged_cutoffs": plan["purged_cutoffs"],
        "evaluation_cutoffs": plan["evaluation_cutoffs"],
        "train_rows": len(train_inputs.y),
        "train_positives": int(train_inputs.y.sum()),
        "train_prevalence": float(train_inputs.y.mean()),
        "purged_rows": int(plan["purged_rows"]),
        "purged_positives": int(plan["purged_positives"]),
        "evaluation_rows": len(evaluation_inputs.y),
        "evaluation_positives": int(evaluation_inputs.y.sum()),
        "evaluation_prevalence": float(evaluation_inputs.y.mean()),
        "training_identity_sha256": _row_identity_sha256(
            frame.loc[training_mask], contract
        ),
        "evaluation_identity_sha256": _row_identity_sha256(
            frame.loc[evaluation_mask], contract
        ),
        "preprocessor_fit_rows": len(train_inputs.y),
        "preprocessor_fit_cutoffs": plan["training_cutoffs"],
        "raw_feature_count": len(model_contract.model_features),
        "transformed_feature_count": len(
            pipeline.named_steps["preprocessor"].get_feature_names_out()
        ),
        "fit_seconds": float(fit_seconds),
        "scoring_seconds": float(scoring_seconds),
        "model_parameters": model_config["parameters"],
        "representation": model_config["representation"],
        "average_precision": float(probability["average_precision"]),
        "roc_auc": float(probability["roc_auc"]),
        "log_loss": float(probability["log_loss"]),
        "brier_score": float(probability["brier_score"]),
        "precision_at_1pct": float(micro["tie_aware_expected_precision"]),
        "recall_at_1pct": float(micro["tie_aware_expected_recall"]),
        "lift_at_1pct": float(micro["tie_aware_expected_lift"]),
        "weekly_min_lift_at_1pct": float(weekly_lifts.min()),
        "weekly_max_lift_at_1pct": float(weekly_lifts.max()),
        "probability_evaluation": probability,
        "ranking_evaluation": ranking,
    }
    weekly.insert(0, "model_name", model_config["model_name"])
    weekly.insert(0, "model_key", model_key)
    weekly.insert(0, "fold_id", int(plan["fold_id"]))
    del pipeline, train_inputs, evaluation_inputs, scores
    gc.collect()
    return result, weekly


def experiment_fingerprint(
    *,
    config_sha256: str,
    contract_sha256: str,
    manifest_sha256: str,
    fold_id: int,
    model_key: str,
) -> str:
    return _canonical_sha256(
        {
            "protocol": "phase3a-rolling-origin-v1",
            "config_sha256": config_sha256,
            "contract_sha256": contract_sha256,
            "manifest_sha256": manifest_sha256,
            "fold_id": fold_id,
            "model_key": model_key,
        }
    )


def _mlflow_metrics(result: dict[str, Any]) -> dict[str, float]:
    names = [
        *SCORE_METRICS,
        "train_rows",
        "train_positives",
        "train_prevalence",
        "purged_rows",
        "purged_positives",
        "evaluation_rows",
        "evaluation_positives",
        "evaluation_prevalence",
        "raw_feature_count",
        "transformed_feature_count",
        "fit_seconds",
        "scoring_seconds",
    ]
    return {
        name: float(result[name])
        for name in names
        if math.isfinite(float(result[name]))
    }


def _existing_result(
    client: Any,
    experiment_id: str,
    fingerprint: str,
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
        raise ValueError("Duplicate current MLflow evidence for one fingerprint.")
    if not current:
        return None
    run = current[0]
    if run.data.tags.get("git.dirty") != "false":
        raise ValueError("Existing current evidence was created from a dirty tree.")
    if run.data.tags.get("test_accessed") != "false":
        raise ValueError("Existing current evidence reports test access.")
    path = client.download_artifacts(run.info.run_id, "evidence/model_fold_result.json")
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    if result.get("experiment_fingerprint") != fingerprint:
        raise ValueError("Downloaded MLflow result has a fingerprint mismatch.")
    return result, run.info.run_id


def _log_result(
    result: dict[str, Any],
    weekly: pd.DataFrame,
    *,
    config_path: Path,
    contract_path: Path,
    manifest_path: Path,
    config_sha256: str,
    contract_sha256: str,
    manifest_sha256: str,
    git: dict[str, str],
) -> str:
    tags = {
        "project": "purchase-propensity-ml",
        "phase": "phase-3a",
        "issue": "56",
        "run_stage": "robustness_audit",
        "experiment_family": "rolling_origin_backtest",
        "model_name": result["model_name"],
        "model_family": result["model_family"],
        "fold_id": str(result["fold_id"]),
        "evaluation_split": "train_backtest",
        "test_accessed": "false",
        "selection_eligible": "false",
        "may_change_final_selection": "false",
        "record_status": "current",
        "protocol_version": result["protocol_version"],
        "data_contract_version": "modeling_v1",
        "data_manifest_sha256": manifest_sha256,
        "experiment_fingerprint": result["experiment_fingerprint"],
        **git,
    }
    parameters = {
        "approved_source_run_id": result["approved_source_run_id"],
        "selected_tree_count": (
            result["selected_tree_count"]
            if result["selected_tree_count"] is not None
            else "not_applicable"
        ),
        "random_state": (
            result["random_state"]
            if result["random_state"] is not None
            else "not_applicable"
        ),
        "config_sha256": config_sha256,
        "contract_sha256": contract_sha256,
        "manifest_sha256": manifest_sha256,
        "last_training_cutoff": result["last_training_cutoff"],
        "purged_cutoffs": json.dumps(result["purged_cutoffs"]),
        "evaluation_cutoffs": json.dumps(result["evaluation_cutoffs"]),
        "model_parameters": json.dumps(result["model_parameters"], sort_keys=True),
        "representation": json.dumps(result["representation"], sort_keys=True),
    }
    with mlflow.start_run(
        run_name=f"rolling_origin_{result['model_key']}_fold_{result['fold_id']}",
        tags=tags,
    ) as run:
        result["mlflow_run_id"] = run.info.run_id
        mlflow.log_params(parameters)
        mlflow.log_metrics(_mlflow_metrics(result))
        mlflow.log_dict(result, "evidence/model_fold_result.json")
        with tempfile.TemporaryDirectory() as directory:
            weekly_path = Path(directory) / "weekly_metrics.csv"
            weekly.to_csv(weekly_path, index=False)
            mlflow.log_artifact(str(weekly_path), artifact_path="evidence")
        mlflow.log_artifact(str(config_path), artifact_path="protocol")
        mlflow.log_artifact(str(contract_path), artifact_path="protocol")
        mlflow.log_artifact(str(manifest_path), artifact_path="protocol")
        return run.info.run_id


def scorecard_row(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "fold_id": result["fold_id"],
        "model_key": result["model_key"],
        "model_name": result["model_name"],
        "train_rows": result["train_rows"],
        "train_positives": result["train_positives"],
        "evaluation_rows": result["evaluation_rows"],
        "evaluation_positives": result["evaluation_positives"],
        "evaluation_prevalence": result["evaluation_prevalence"],
        **{name: result[name] for name in SCORE_METRICS},
        "fit_seconds": result["fit_seconds"],
        "transformed_feature_count": result["transformed_feature_count"],
        "mlflow_run_id": result["mlflow_run_id"],
    }


def difference_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for fold_id in range(1, 5):
        by_model = {
            row["model_key"]: row for row in results if int(row["fold_id"]) == fold_id
        }
        if set(by_model) != {"logistic", "r4"}:
            raise ValueError(f"Fold {fold_id} does not contain both models.")
        logistic = by_model["logistic"]
        r4 = by_model["r4"]
        if logistic["evaluation_identity_sha256"] != r4["evaluation_identity_sha256"]:
            raise ValueError(f"Fold {fold_id} model evaluation rows differ.")
        rows.append(
            {
                "fold_id": fold_id,
                "direction": "r4_minus_logistic",
                **{name: float(r4[name] - logistic[name]) for name in SCORE_METRICS},
            }
        )
    return rows


def summary_rows(
    scorecard: pd.DataFrame, differences: pd.DataFrame
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    model_metrics = [
        "evaluation_rows",
        "evaluation_positives",
        "evaluation_prevalence",
        *SCORE_METRICS,
    ]
    for model_key, group in scorecard.groupby("model_key", sort=True):
        for metric in model_metrics:
            values = group[metric].astype("float64")
            rows.append(
                {
                    "subject_type": "model",
                    "subject": model_key,
                    "metric": metric,
                    "n_folds": len(values),
                    "mean": float(values.mean()),
                    "sample_sd": float(values.std(ddof=1)),
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
            )
    for metric in SCORE_METRICS:
        values = differences[metric].astype("float64")
        rows.append(
            {
                "subject_type": "difference",
                "subject": "r4_minus_logistic",
                "metric": metric,
                "n_folds": len(values),
                "mean": float(values.mean()),
                "sample_sd": float(values.std(ddof=1)),
                "min": float(values.min()),
                "max": float(values.max()),
            }
        )
    return rows


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen Phase 3A train-only rolling-origin audit."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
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
    validate_train_only_manifest(manifest, contract)

    config_sha = file_sha256(args.config)
    contract_sha = file_sha256(args.contract)
    manifest_sha = file_sha256(args.manifest)
    if config["data"]["feature_contract_sha256"] != contract_sha:
        raise ValueError("Feature-contract hash differs from the protocol.")
    if config["data"]["train_only_manifest_sha256"] != manifest_sha:
        raise ValueError("Train-only manifest hash differs from the protocol.")
    plans = build_fold_plans(config, manifest)
    r4_spec = load_r4_spec(config)
    git = git_metadata()
    if git["git.dirty"] != "false" or git["git.commit"] == "unknown":
        raise RuntimeError(
            "Final Phase 3A evidence requires a committed, clean Git worktree."
        )

    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )
    print("Loading the complete train split from the train-only manifest ...")
    frame = load_local_split(
        "train",
        contract,
        columns=contract.download_columns,
        manifest_path=args.manifest,
    )
    dates = pd.to_datetime(frame["cutoff_date"]).dt.date.astype("string")
    if set(dates.unique()) != {str(row["cutoff_date"]) for row in manifest["files"]}:
        raise ValueError("Loaded train cutoffs differ from the train-only manifest.")

    results: list[dict[str, Any]] = []
    weekly_frames: list[pd.DataFrame] = []
    registry_rows: list[dict[str, Any]] = []
    for plan in plans:
        for model_key in ("logistic", "r4"):
            fingerprint = experiment_fingerprint(
                config_sha256=config_sha,
                contract_sha256=contract_sha,
                manifest_sha256=manifest_sha,
                fold_id=int(plan["fold_id"]),
                model_key=model_key,
            )
            existing = _existing_result(client, experiment_id, fingerprint)
            if existing is not None:
                result, run_id = existing
                result["mlflow_run_id"] = run_id
                weekly = pd.DataFrame(
                    _one_percent_result(result["ranking_evaluation"])["by_cutoff"]
                )
                weekly.insert(0, "model_name", result["model_name"])
                weekly.insert(0, "model_key", model_key)
                weekly.insert(0, "fold_id", int(plan["fold_id"]))
                status = "existing"
                print(f"Keeping existing fold {plan['fold_id']} {model_key}: {run_id}")
            else:
                print(f"Running fold {plan['fold_id']} model={model_key} ...")
                result, weekly = run_model_fold(
                    frame,
                    dates,
                    contract,
                    config,
                    r4_spec,
                    plan,
                    model_key,
                    fingerprint=fingerprint,
                    n_jobs=args.n_jobs,
                    verbosity=args.verbosity,
                )
                run_id = _log_result(
                    result,
                    weekly,
                    config_path=args.config,
                    contract_path=args.contract,
                    manifest_path=args.manifest,
                    config_sha256=config_sha,
                    contract_sha256=contract_sha,
                    manifest_sha256=manifest_sha,
                    git=git,
                )
                result["mlflow_run_id"] = run_id
                status = "created"
            results.append(result)
            weekly_frames.append(weekly)
            registry_rows.append(
                {
                    "fold_id": int(plan["fold_id"]),
                    "model_key": model_key,
                    "model_name": result["model_name"],
                    "run_id": run_id,
                    "status": status,
                    "experiment_fingerprint": fingerprint,
                }
            )

    results.sort(key=lambda row: (int(row["fold_id"]), row["model_key"]))
    differences = difference_rows(results)
    scorecard = pd.DataFrame([scorecard_row(row) for row in results])
    difference_frame = pd.DataFrame(differences)
    summaries = summary_rows(scorecard, difference_frame)
    summary_frame = pd.DataFrame(summaries)
    weekly_frame = pd.concat(weekly_frames, ignore_index=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scorecard.to_csv(args.output_dir / "rolling_origin_fold_scorecard.csv", index=False)
    difference_frame.to_csv(
        args.output_dir / "rolling_origin_fold_differences.csv", index=False
    )
    summary_frame.to_csv(args.output_dir / "rolling_origin_summary.csv", index=False)
    weekly_frame.to_csv(
        args.output_dir / "rolling_origin_weekly_metrics.csv", index=False
    )
    registry = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "issue": 56,
        "phase": "phase-3a",
        "experiment": args.experiment,
        "experiment_family": "rolling_origin_backtest",
        "protocol_version": config["version"],
        "git": git,
        "test_accessed": False,
        "runs": registry_rows,
    }
    _write_json(args.output_dir / "rolling_origin_registry.json", registry)
    payload = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "issue": 56,
        "phase": "phase-3a",
        "experiment_family": "rolling_origin_backtest",
        "protocol_version": config["version"],
        "contract_version": contract.version,
        "config_sha256": config_sha,
        "contract_sha256": contract_sha,
        "train_only_manifest_sha256": manifest_sha,
        "source_table": contract.full_table_name,
        "git": git,
        "test_accessed": False,
        "may_change_final_selection": False,
        "difference_direction": "r4_minus_logistic",
        "results": results,
        "differences": differences,
        "summaries": summaries,
    }
    _write_json(args.output_dir / "rolling_origin_results.json", payload)
    print("Issue #56 rolling-origin audit completed without performance gating.")
    print(f"Results: {args.output_dir / 'rolling_origin_results.json'}")
    print(f"Registry: {args.output_dir / 'rolling_origin_registry.json'}")


if __name__ == "__main__":
    main()
