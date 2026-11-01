from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import tempfile
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from purchase_propensity.data.local_snapshot import DEFAULT_MANIFEST, load_local_split
from purchase_propensity.evaluation.classification import evaluate_probability_scores
from purchase_propensity.evaluation.ranking import (
    DEFAULT_TOP_FRACTIONS,
    evaluate_ranking_scores,
)
from purchase_propensity.features.contract import FeatureContract, load_feature_contract
from purchase_propensity.features.preprocessing import (
    ModelInputs,
    build_linear_preprocessor,
    split_model_inputs,
)
from purchase_propensity.models.train_lightgbm import feature_importance_table
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    build_run_metrics,
    configure_tracking,
    git_metadata,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_CONFIG = ROOT / "configs" / "phase3_regularized_lightgbm.yaml"
DEFAULT_SCORECARD = ROOT / "reports" / "metrics" / "model_scorecard.json"
DEFAULT_REGISTRY = (
    ROOT / "reports" / "metrics" / "regularized_lightgbm_registry.json"
)


@dataclass(frozen=True)
class TemporalInnerSplit:
    fit_indices: np.ndarray
    purge_indices: np.ndarray
    early_stopping_indices: np.ndarray
    fit_cutoffs: tuple[str, ...]
    purge_cutoffs: tuple[str, ...]
    early_stopping_cutoffs: tuple[str, ...]


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def modeling_contract(
    contract: FeatureContract, drop_features: list[str]
) -> FeatureContract:
    dropped = set(drop_features)
    unknown = dropped - set(contract.model_features)
    if unknown:
        raise ValueError(f"Unknown dropped features: {sorted(unknown)}")
    result = replace(
        contract,
        numeric_features=tuple(
            feature for feature in contract.numeric_features if feature not in dropped
        ),
        categorical_features=tuple(
            feature
            for feature in contract.categorical_features
            if feature not in dropped
        ),
    )
    if not result.model_features:
        raise ValueError("The modeling contract cannot be empty.")
    return result


def temporal_inner_split(
    metadata: pd.DataFrame,
    *,
    early_stopping_cutoffs: int,
    purge_cutoffs: int,
) -> TemporalInnerSplit:
    dates = pd.to_datetime(metadata["cutoff_date"]).dt.normalize()
    unique = tuple(sorted(pd.Timestamp(value) for value in dates.unique()))
    required = early_stopping_cutoffs + purge_cutoffs + 1
    if len(unique) < required:
        raise ValueError(
            f"Need at least {required} cutoffs for the temporal inner split."
        )
    stop_dates = unique[-early_stopping_cutoffs:]
    purge_dates = (
        unique[-(early_stopping_cutoffs + purge_cutoffs) : -early_stopping_cutoffs]
        if purge_cutoffs
        else ()
    )
    fit_dates = unique[: -(early_stopping_cutoffs + purge_cutoffs)]
    fit_mask = dates.isin(fit_dates).to_numpy()
    purge_mask = dates.isin(purge_dates).to_numpy()
    stop_mask = dates.isin(stop_dates).to_numpy()
    if (fit_mask & stop_mask).any() or (purge_mask & stop_mask).any():
        raise ValueError("Temporal inner split masks overlap.")
    if not fit_mask.any() or not stop_mask.any():
        raise ValueError("Temporal inner fit or early-stopping partition is empty.")
    def format_dates(values: tuple[pd.Timestamp, ...]) -> tuple[str, ...]:
        return tuple(value.date().isoformat() for value in values)
    return TemporalInnerSplit(
        fit_indices=np.flatnonzero(fit_mask),
        purge_indices=np.flatnonzero(purge_mask),
        early_stopping_indices=np.flatnonzero(stop_mask),
        fit_cutoffs=format_dates(fit_dates),
        purge_cutoffs=format_dates(purge_dates),
        early_stopping_cutoffs=format_dates(stop_dates),
    )


def resolve_scale_pos_weight(value: Any, y: pd.Series) -> float:
    if value == "sqrt_imbalance":
        positives = int(y.sum())
        negatives = int(len(y) - positives)
        if positives == 0:
            raise ValueError("Cannot calculate imbalance weight without positives.")
        return float(math.sqrt(negatives / positives))
    numeric = float(value)
    if numeric <= 0:
        raise ValueError("scale_pos_weight must be positive.")
    return numeric


def classifier_from_spec(
    spec: dict[str, Any],
    *,
    n_estimators: int,
    scale_pos_weight: float,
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
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        deterministic=True,
        force_col_wise=True,
        importance_type="gain",
        n_jobs=n_jobs,
        verbosity=verbosity,
    )


def select_tree_count(
    spec: dict[str, Any],
    train_inputs: ModelInputs,
    split: TemporalInnerSplit,
    contract: FeatureContract,
    *,
    categorical_min_frequency: int,
    stopping_rounds: int,
    min_delta: float,
    n_jobs: int,
    verbosity: int,
) -> tuple[int, dict[str, Any]]:
    if not bool(spec["use_early_stopping"]):
        trees = int(spec["max_estimators"])
        return trees, {
            "used": False,
            "selected_tree_count": trees,
            "evaluation_history": {},
        }

    fit_X = train_inputs.X.iloc[split.fit_indices]
    fit_y = train_inputs.y.iloc[split.fit_indices]
    stop_X = train_inputs.X.iloc[split.early_stopping_indices]
    stop_y = train_inputs.y.iloc[split.early_stopping_indices]
    preprocessor = build_linear_preprocessor(
        contract,
        categorical_min_frequency=categorical_min_frequency,
    )
    transformed_fit = preprocessor.fit_transform(fit_X, fit_y)
    transformed_stop = preprocessor.transform(stop_X)
    weight = resolve_scale_pos_weight(spec["scale_pos_weight"], fit_y)
    classifier = classifier_from_spec(
        spec,
        n_estimators=int(spec["max_estimators"]),
        scale_pos_weight=weight,
        n_jobs=n_jobs,
        verbosity=verbosity,
    )
    history: dict[str, Any] = {}
    classifier.fit(
        transformed_fit,
        fit_y,
        eval_set=[(transformed_stop, stop_y)],
        eval_names=["inner_early_stopping"],
        eval_metric="average_precision",
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=stopping_rounds,
                first_metric_only=True,
                verbose=verbosity > 0,
                min_delta=min_delta,
            ),
            lgb.record_evaluation(history),
        ],
    )
    best_iteration = int(classifier.best_iteration_)
    if not 1 <= best_iteration <= int(spec["max_estimators"]):
        raise ValueError(f"Invalid best iteration: {best_iteration}")
    del transformed_fit, transformed_stop, preprocessor, classifier
    gc.collect()
    return best_iteration, {
        "used": True,
        "selected_tree_count": best_iteration,
        "max_estimators": int(spec["max_estimators"]),
        "stopping_rounds": int(stopping_rounds),
        "min_delta": float(min_delta),
        "metric": "average_precision",
        "fit_cutoffs": split.fit_cutoffs,
        "purge_cutoffs": split.purge_cutoffs,
        "early_stopping_cutoffs": split.early_stopping_cutoffs,
        "fit_rows": int(len(split.fit_indices)),
        "purged_rows": int(len(split.purge_indices)),
        "early_stopping_rows": int(len(split.early_stopping_indices)),
        "fit_positives": int(fit_y.sum()),
        "early_stopping_positives": int(stop_y.sum()),
        "evaluation_history": history,
    }


def fit_full_train(
    spec: dict[str, Any],
    train_inputs: ModelInputs,
    contract: FeatureContract,
    *,
    selected_tree_count: int,
    categorical_min_frequency: int,
    n_jobs: int,
    verbosity: int,
) -> tuple[Pipeline, float]:
    preprocessor = build_linear_preprocessor(
        contract,
        categorical_min_frequency=categorical_min_frequency,
    )
    transformed = preprocessor.fit_transform(train_inputs.X, train_inputs.y)
    weight = resolve_scale_pos_weight(
        spec["scale_pos_weight"], train_inputs.y
    )
    classifier = classifier_from_spec(
        spec,
        n_estimators=selected_tree_count,
        scale_pos_weight=weight,
        n_jobs=n_jobs,
        verbosity=verbosity,
    )
    started = time.perf_counter()
    classifier.fit(transformed, train_inputs.y)
    fit_seconds = time.perf_counter() - started
    pipeline = Pipeline(
        [("preprocessor", preprocessor), ("classifier", classifier)]
    )
    del transformed
    gc.collect()
    return pipeline, float(fit_seconds)


def evaluate_pipeline(pipeline: Pipeline, validation_inputs: ModelInputs) -> dict[str, Any]:
    started = time.perf_counter()
    scores = pipeline.predict_proba(validation_inputs.X)[:, 1]
    scoring_seconds = time.perf_counter() - started
    return {
        "scoring_seconds": float(scoring_seconds),
        "probability": evaluate_probability_scores(
            validation_inputs.metadata, validation_inputs.y, scores
        ),
        "ranking": evaluate_ranking_scores(
            validation_inputs.metadata,
            validation_inputs.y,
            scores,
            top_fractions=DEFAULT_TOP_FRACTIONS,
        ),
    }


def lift_at_one_percent(result: dict[str, Any]) -> float:
    row = next(
        item
        for item in result["ranking"]["fractions"]
        if item["top_percent"] == 1.0
    )
    return float(row["micro"]["tie_aware_expected_lift"])


def candidate_fingerprint(
    spec: dict[str, Any], config: dict[str, Any], contract_version: str
) -> str:
    content = {
        "protocol": config["version"],
        "contract_version": contract_version,
        "representation": config["representation"],
        "inner_validation": config["inner_validation"],
        "candidate": spec,
    }
    return hashlib.sha256(
        json.dumps(content, sort_keys=True).encode("utf-8")
    ).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run controlled regularized LightGBM candidates."
    )
    parser.add_argument("--candidate", default="all")
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--scorecard", type=Path, default=DEFAULT_SCORECARD)
    parser.add_argument("--registry-output", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--verbosity", type=int, default=-1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = load_feature_contract(args.contract)
    config = load_config(args.config)
    model_contract = modeling_contract(
        contract, config["representation"]["drop_features"]
    )
    candidates = config["candidates"]
    names = [candidate["name"] for candidate in candidates]
    if len(names) != len(set(names)):
        raise ValueError("Candidate names must be unique.")
    if args.candidate != "all":
        candidates = [row for row in candidates if row["name"] == args.candidate]
        if not candidates:
            raise ValueError(f"Unknown candidate: {args.candidate}")

    scorecard = json.loads(args.scorecard.read_text(encoding="utf-8"))
    logistic = scorecard["models"]["logistic_baseline"]
    default_lgbm = scorecard["models"]["lightgbm_baseline"]
    logistic_ap = float(logistic["probability"]["average_precision"])
    logistic_lift = lift_at_one_percent(logistic)
    default_ap = float(default_lgbm["probability"]["average_precision"])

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

    inner = config["inner_validation"]
    split = temporal_inner_split(
        train_inputs.metadata,
        early_stopping_cutoffs=int(inner["early_stopping_cutoffs"]),
        purge_cutoffs=int(inner["purge_cutoffs"]),
    )
    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )
    git_tags = git_metadata()
    if git_tags["git.dirty"] != "false":
        print("WARNING: final evidence requires a clean Git worktree.")
    registry_rows: list[dict[str, Any]] = []

    for spec in candidates:
        key = candidate_fingerprint(spec, config, contract.version)
        matches = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=f"tags.experiment_fingerprint = '{key}'",
            order_by=["attributes.start_time DESC"],
            max_results=20,
        )
        current = [
            run for run in matches if run.data.tags.get("record_status") == "current"
        ]
        if current and not args.force:
            run_id = current[0].info.run_id
            print(f"Keeping existing run {spec['name']}: {run_id}")
            registry_rows.append(
                {"name": spec["name"], "run_id": run_id, "status": "existing"}
            )
            continue
        for old in matches:
            client.set_tag(old.info.run_id, "record_status", "superseded")
            client.set_tag(old.info.run_id, "selection_eligible", "false")

        print(f"Selecting tree count for {spec['name']} ...")
        selected_trees, stopping = select_tree_count(
            spec,
            train_inputs,
            split,
            model_contract,
            categorical_min_frequency=int(
                config["representation"]["categorical_min_frequency"]
            ),
            stopping_rounds=int(inner["stopping_rounds"]),
            min_delta=float(inner["min_delta"]),
            n_jobs=args.n_jobs,
            verbosity=args.verbosity,
        )
        print(
            f"Refitting {spec['name']} on full train with "
            f"{selected_trees} trees ..."
        )
        pipeline, fit_seconds = fit_full_train(
            spec,
            train_inputs,
            model_contract,
            selected_tree_count=selected_trees,
            categorical_min_frequency=int(
                config["representation"]["categorical_min_frequency"]
            ),
            n_jobs=args.n_jobs,
            verbosity=args.verbosity,
        )
        result = evaluate_pipeline(pipeline, validation_inputs)
        importance = feature_importance_table(pipeline)
        ap = float(result["probability"]["average_precision"])
        lift = lift_at_one_percent(result)
        transformed_count = len(
            pipeline.named_steps["preprocessor"].get_feature_names_out()
        )
        resolved_weight = float(
            pipeline.named_steps["classifier"].scale_pos_weight
        )
        tags = {
            "project": "purchase-propensity-ml",
            "phase": "phase-3",
            "run_stage": "model_candidate",
            "issue": "50",
            "model_name": spec["name"],
            "model_family": "gradient_boosted_tree",
            "candidate_family": "regularized_lightgbm",
            "evaluation_split": "validation",
            "test_accessed": "false",
            "selection_eligible": "true",
            "record_status": "current",
            "experiment_fingerprint": key,
            "data_contract_version": contract.version,
            "evaluation_protocol": "probability-topk-v1",
            **git_tags,
        }
        parameters = {
            **{
                key: value
                for key, value in spec.items()
                if key not in {"hypothesis", "name"}
            },
            "hypothesis": spec["hypothesis"],
            "selected_tree_count": selected_trees,
            "resolved_scale_pos_weight": resolved_weight,
            "raw_feature_count": len(model_contract.model_features),
            "transformed_feature_count": transformed_count,
            "categorical_min_frequency": config["representation"][
                "categorical_min_frequency"
            ],
            "dropped_features": json.dumps(
                config["representation"]["drop_features"]
            ),
            "inner_fit_last_cutoff": split.fit_cutoffs[-1],
            "inner_purge_cutoffs": json.dumps(split.purge_cutoffs),
            "inner_early_stopping_cutoffs": json.dumps(
                split.early_stopping_cutoffs
            ),
        }
        metrics = {
            **build_run_metrics(result),
            "fit_seconds": fit_seconds,
            "selected_tree_count": float(selected_trees),
            "ap_change_vs_logistic": ap - logistic_ap,
            "ap_change_vs_default_lightgbm": ap - default_ap,
            "lift_1pct_change_vs_logistic": lift - logistic_lift,
        }
        with mlflow.start_run(run_name=spec["name"], tags=tags) as run:
            mlflow.log_params(parameters)
            mlflow.log_metrics(metrics)
            mlflow.log_dict(result["probability"], "evaluation/probability.json")
            mlflow.log_dict(result["ranking"], "evaluation/ranking.json")
            mlflow.log_dict(stopping, "training/early_stopping.json")
            mlflow.log_dict(spec, "training/candidate_spec.json")
            mlflow.log_artifact(str(args.config), artifact_path="training")
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                model_path = root / f"{spec['name']}.joblib"
                importance_path = root / "feature_importance.csv"
                joblib.dump(pipeline, model_path)
                importance.to_csv(importance_path, index=False)
                mlflow.log_artifact(str(model_path), artifact_path="model")
                mlflow.log_artifact(
                    str(importance_path), artifact_path="diagnostics"
                )
            run_id = run.info.run_id
        print(
            f"{spec['name']}: trees={selected_trees}, AP={ap:.6f} "
            f"({ap-logistic_ap:+.6f} vs Logistic), "
            f"Lift@1%={lift:.3f} ({lift-logistic_lift:+.3f})"
        )
        registry_rows.append(
            {
                "name": spec["name"],
                "run_id": run_id,
                "status": "created",
                "selected_tree_count": selected_trees,
                "average_precision": ap,
                "expected_lift_at_1pct": lift,
                "ap_change_vs_logistic": ap - logistic_ap,
                "ap_change_vs_default_lightgbm": ap - default_ap,
                "lift_1pct_change_vs_logistic": lift - logistic_lift,
            }
        )
        del pipeline, importance
        gc.collect()

    previous_rows: list[dict[str, Any]] = []
    if args.registry_output.exists():
        previous = json.loads(args.registry_output.read_text(encoding="utf-8"))
        previous_rows = list(previous.get("runs", []))
    replaced = {row["name"] for row in registry_rows}
    merged = [row for row in previous_rows if row.get("name") not in replaced]
    merged.extend(registry_rows)
    output = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "experiment": args.experiment,
        "issue": 50,
        "protocol_version": config["version"],
        "contract_version": contract.version,
        "test_accessed": False,
        "logistic_benchmark_average_precision": logistic_ap,
        "logistic_benchmark_expected_lift_at_1pct": logistic_lift,
        "default_lightgbm_average_precision": default_ap,
        "runs": sorted(merged, key=lambda row: row["name"]),
    }
    args.registry_output.parent.mkdir(parents=True, exist_ok=True)
    args.registry_output.write_text(
        json.dumps(output, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"Registry: {args.registry_output}")


if __name__ == "__main__":
    main()
