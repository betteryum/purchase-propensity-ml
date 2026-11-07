from __future__ import annotations

import argparse
import gc
import hashlib
import json
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from purchase_propensity.data.local_snapshot import DEFAULT_MANIFEST, load_local_split
from purchase_propensity.evaluation.classification import evaluate_probability_scores
from purchase_propensity.evaluation.ranking import (
    DEFAULT_TOP_FRACTIONS,
    evaluate_ranking_scores,
)
from purchase_propensity.experiments.run_regularized_lightgbm import (
    modeling_contract,
    temporal_inner_split,
)
from purchase_propensity.features.contract import FeatureContract, load_feature_contract
from purchase_propensity.features.preprocessing import ModelInputs, split_model_inputs
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    build_run_metrics,
    configure_tracking,
    git_metadata,
)

ROOT = project_root()
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_CONFIG = ROOT / "configs" / "phase3_catboost.yaml"
DEFAULT_SCORECARD = ROOT / "reports" / "metrics" / "model_scorecard.json"
DEFAULT_REGISTRY = ROOT / "reports" / "metrics" / "catboost_registry.json"


class CatBoostInputAdapter(BaseEstimator, TransformerMixin):
    """Create a stable pandas input table for native CatBoost categories.

    Numeric medians are learned only in fit. Categorical values are never
    target encoded here: CatBoost receives named string columns directly.
    """

    def __init__(
        self,
        numeric_features: tuple[str, ...],
        categorical_features: tuple[str, ...],
        missing_token: str = "__MISSING__",
    ) -> None:
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.missing_token = missing_token

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.numeric_features + self.categorical_features

    def fit(self, X: pd.DataFrame, y: Any = None) -> CatBoostInputAdapter:
        self._validate_columns(X)
        medians = X.loc[:, list(self.numeric_features)].median(numeric_only=True)
        if medians.isna().any():
            missing = medians[medians.isna()].index.tolist()
            raise ValueError(f"All-missing numeric features: {missing}")
        self.numeric_medians_ = medians.astype("float64")
        self.n_features_in_ = len(self.feature_names)
        self.feature_names_in_ = np.asarray(self.feature_names, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "numeric_medians_"):
            raise RuntimeError("CatBoostInputAdapter must be fitted first.")
        self._validate_columns(X)
        output = X.loc[:, list(self.feature_names)].copy()
        numeric = output.loc[:, list(self.numeric_features)].apply(
            pd.to_numeric, errors="coerce"
        )
        output.loc[:, list(self.numeric_features)] = numeric.fillna(
            self.numeric_medians_
        ).astype("float64")
        for column in self.categorical_features:
            output[column] = (
                output[column].astype("string").fillna(self.missing_token).astype(str)
            )
        return output

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.feature_names, dtype=object)

    def _validate_columns(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CatBoost native-categorical input must be a DataFrame.")
        missing = set(self.feature_names) - set(X.columns)
        if missing:
            raise ValueError(f"Missing model features: {sorted(missing)}")


@dataclass(frozen=True)
class Benchmark:
    name: str
    average_precision: float
    expected_lift_at_1pct: float


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def sorted_inputs(inputs: ModelInputs) -> ModelInputs:
    """Sort by event time, then stable visitor identifier."""

    order = (
        inputs.metadata.assign(
            _cutoff=pd.to_datetime(inputs.metadata["cutoff_date"]),
            _visitor=inputs.metadata["visitor_id"].astype(str),
            _position=np.arange(len(inputs.metadata)),
        )
        .sort_values(["_cutoff", "_visitor", "_position"], kind="stable")["_position"]
        .to_numpy()
    )
    return ModelInputs(
        X=inputs.X.iloc[order].reset_index(drop=True),
        y=inputs.y.iloc[order].reset_index(drop=True),
        metadata=inputs.metadata.iloc[order].reset_index(drop=True),
    )


def classifier_from_spec(
    spec: dict[str, Any],
    *,
    iterations: int,
    categorical_features: tuple[str, ...],
    thread_count: int,
    verbose: int,
    use_best_model: bool,
) -> CatBoostClassifier:
    parameters: dict[str, Any] = {
        "loss_function": "Logloss",
        "eval_metric": "PRAUC:type=Classic",
        "custom_metric": ["AUC", "Logloss"],
        "iterations": iterations,
        "learning_rate": float(spec["learning_rate"]),
        "depth": int(spec["depth"]),
        "l2_leaf_reg": float(spec["l2_leaf_reg"]),
        "random_strength": float(spec["random_strength"]),
        "bootstrap_type": spec["bootstrap_type"],
        "max_ctr_complexity": int(spec["max_ctr_complexity"]),
        "one_hot_max_size": 2,
        "boosting_type": "Plain",
        "has_time": True,
        "cat_features": list(categorical_features),
        "random_seed": 42,
        "thread_count": thread_count,
        "verbose": verbose,
        "allow_writing_files": False,
        "task_type": "CPU",
        "use_best_model": use_best_model,
    }
    if spec["bootstrap_type"] == "Bayesian":
        parameters["bagging_temperature"] = float(spec["bagging_temperature"])
    elif spec["bootstrap_type"] == "Bernoulli":
        parameters["subsample"] = float(spec["subsample"])
    else:
        raise ValueError(f"Unsupported bootstrap type: {spec['bootstrap_type']}")
    return CatBoostClassifier(**parameters)


def select_iteration_count(
    spec: dict[str, Any],
    train_inputs: ModelInputs,
    split: Any,
    contract: FeatureContract,
    *,
    missing_token: str,
    stopping_rounds: int,
    thread_count: int,
    verbose: int,
) -> tuple[int, dict[str, Any]]:
    adapter = CatBoostInputAdapter(
        contract.numeric_features, contract.categorical_features, missing_token
    )
    fit_X = train_inputs.X.iloc[split.fit_indices]
    fit_y = train_inputs.y.iloc[split.fit_indices]
    stop_X = train_inputs.X.iloc[split.early_stopping_indices]
    stop_y = train_inputs.y.iloc[split.early_stopping_indices]
    transformed_fit = adapter.fit_transform(fit_X, fit_y)
    transformed_stop = adapter.transform(stop_X)
    classifier = classifier_from_spec(
        spec,
        iterations=int(spec["max_iterations"]),
        categorical_features=contract.categorical_features,
        thread_count=thread_count,
        verbose=verbose,
        use_best_model=True,
    )
    classifier.fit(
        transformed_fit,
        fit_y,
        eval_set=(transformed_stop, stop_y),
        early_stopping_rounds=stopping_rounds,
    )
    best_iteration = int(classifier.get_best_iteration()) + 1
    if not 1 <= best_iteration <= int(spec["max_iterations"]):
        raise ValueError(f"Invalid selected iteration count: {best_iteration}")
    result = {
        "used": True,
        "metric": "PRAUC:type=Classic",
        "selected_iteration_count": best_iteration,
        "max_iterations": int(spec["max_iterations"]),
        "stopping_rounds": stopping_rounds,
        "fit_cutoffs": split.fit_cutoffs,
        "purge_cutoffs": split.purge_cutoffs,
        "early_stopping_cutoffs": split.early_stopping_cutoffs,
        "fit_rows": len(split.fit_indices),
        "purged_rows": len(split.purge_indices),
        "early_stopping_rows": len(split.early_stopping_indices),
        "fit_positives": int(fit_y.sum()),
        "early_stopping_positives": int(stop_y.sum()),
        "best_score": classifier.get_best_score(),
    }
    del transformed_fit, transformed_stop, classifier, adapter
    gc.collect()
    return best_iteration, result


def fit_full_train(
    spec: dict[str, Any],
    train_inputs: ModelInputs,
    contract: FeatureContract,
    *,
    iterations: int,
    missing_token: str,
    thread_count: int,
    verbose: int,
) -> tuple[Pipeline, float]:
    adapter = CatBoostInputAdapter(
        contract.numeric_features, contract.categorical_features, missing_token
    )
    transformed = adapter.fit_transform(train_inputs.X, train_inputs.y)
    classifier = classifier_from_spec(
        spec,
        iterations=iterations,
        categorical_features=contract.categorical_features,
        thread_count=thread_count,
        verbose=verbose,
        use_best_model=False,
    )
    started = time.perf_counter()
    classifier.fit(transformed, train_inputs.y)
    elapsed = time.perf_counter() - started
    pipeline = Pipeline([("adapter", adapter), ("classifier", classifier)])
    del transformed
    gc.collect()
    return pipeline, float(elapsed)


def evaluate_pipeline(pipeline: Pipeline, inputs: ModelInputs) -> dict[str, Any]:
    started = time.perf_counter()
    scores = pipeline.predict_proba(inputs.X)[:, 1]
    scoring_seconds = time.perf_counter() - started
    return {
        "scoring_seconds": float(scoring_seconds),
        "probability": evaluate_probability_scores(inputs.metadata, inputs.y, scores),
        "ranking": evaluate_ranking_scores(
            inputs.metadata,
            inputs.y,
            scores,
            top_fractions=DEFAULT_TOP_FRACTIONS,
        ),
    }


def lift_at_one_percent(result: dict[str, Any]) -> float:
    fraction = next(
        row for row in result["ranking"]["fractions"] if row["top_percent"] == 1.0
    )
    return float(fraction["micro"]["tie_aware_expected_lift"])


def candidate_fingerprint(
    spec: dict[str, Any], config: dict[str, Any], contract_version: str
) -> str:
    stable = {
        "protocol": config["version"],
        "contract_version": contract_version,
        "representation": config["representation"],
        "ordering": config["ordering"],
        "inner_validation": config["inner_validation"],
        "candidate": spec,
    }
    return hashlib.sha256(
        json.dumps(stable, sort_keys=True).encode("utf-8")
    ).hexdigest()


def feature_importance_table(pipeline: Pipeline) -> pd.DataFrame:
    classifier = pipeline.named_steps["classifier"]
    names = pipeline.named_steps["adapter"].get_feature_names_out()
    values = np.asarray(classifier.get_feature_importance(), dtype=float)
    return (
        pd.DataFrame({"feature": names, "importance": values})
        .sort_values("importance", ascending=False, kind="stable")
        .reset_index(drop=True)
    )


def issue50_benchmarks(client: Any, experiment_id: str) -> dict[str, Benchmark]:
    expected = {"lgbm_r2_leaf_constrained", "lgbm_r4_stochastic_regularized"}
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="tags.issue = '50' AND tags.record_status = 'current'",
        order_by=["attributes.start_time DESC"],
        max_results=100,
    )
    found: dict[str, Benchmark] = {}
    for run in runs:
        name = run.data.tags.get("model_name")
        if name in expected and name not in found:
            found[name] = Benchmark(
                name=name,
                average_precision=float(
                    run.data.metrics["validation_average_precision"]
                ),
                expected_lift_at_1pct=float(
                    run.data.metrics["validation_expected_lift_at_1pct"]
                ),
            )
    missing = expected - set(found)
    if missing:
        raise ValueError(
            "Run and validate Issue #50 before Issue #51. Missing current "
            f"benchmarks: {sorted(missing)}"
        )
    return found


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run native-categorical CatBoost candidates."
    )
    parser.add_argument("--candidate", default="all")
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--scorecard", type=Path, default=DEFAULT_SCORECARD)
    parser.add_argument("--registry-output", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--thread-count", type=int, default=-1)
    parser.add_argument("--verbose", type=int, default=100)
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
    names = [row["name"] for row in candidates]
    if len(names) != len(set(names)):
        raise ValueError("Candidate names must be unique.")
    if args.candidate != "all":
        candidates = [row for row in candidates if row["name"] == args.candidate]
        if not candidates:
            raise ValueError(f"Unknown candidate: {args.candidate}")

    scorecard = json.loads(args.scorecard.read_text(encoding="utf-8"))
    logistic = scorecard["models"]["logistic_baseline"]
    logistic_benchmark = Benchmark(
        name="logistic_baseline",
        average_precision=float(logistic["probability"]["average_precision"]),
        expected_lift_at_1pct=lift_at_one_percent(logistic),
    )
    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )
    tree_benchmarks = issue50_benchmarks(client, experiment_id)
    leader = tree_benchmarks["lgbm_r4_stochastic_regularized"]

    print("Loading and time-ordering complete train and validation splits ...")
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
    train_inputs = sorted_inputs(
        split_model_inputs(
            train.loc[:, list(model_contract.download_columns)],
            model_contract,
            expected_split="train",
        )
    )
    validation_inputs = sorted_inputs(
        split_model_inputs(
            validation.loc[:, list(model_contract.download_columns)],
            model_contract,
            expected_split="validation",
        )
    )
    del train, validation
    gc.collect()

    inner = config["inner_validation"]
    split = temporal_inner_split(
        train_inputs.metadata,
        early_stopping_cutoffs=int(inner["early_stopping_cutoffs"]),
        purge_cutoffs=int(inner["purge_cutoffs"]),
    )
    git_tags = git_metadata()
    if git_tags["git.dirty"] != "false":
        print("WARNING: final evidence requires a clean Git worktree.")
    registry_rows: list[dict[str, Any]] = []

    for spec in candidates:
        fingerprint = candidate_fingerprint(spec, config, contract.version)
        matches = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=f"tags.experiment_fingerprint = '{fingerprint}'",
            order_by=["attributes.start_time DESC"],
            max_results=20,
        )
        current = [r for r in matches if r.data.tags.get("record_status") == "current"]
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

        print(f"Selecting iteration count for {spec['name']} ...")
        iterations, stopping = select_iteration_count(
            spec,
            train_inputs,
            split,
            model_contract,
            missing_token=config["representation"]["categorical_missing_token"],
            stopping_rounds=int(inner["stopping_rounds"]),
            thread_count=args.thread_count,
            verbose=args.verbose,
        )
        print(
            f"Refitting {spec['name']} on full train with {iterations} iterations ..."
        )
        pipeline, fit_seconds = fit_full_train(
            spec,
            train_inputs,
            model_contract,
            iterations=iterations,
            missing_token=config["representation"]["categorical_missing_token"],
            thread_count=args.thread_count,
            verbose=args.verbose,
        )
        result = evaluate_pipeline(pipeline, validation_inputs)
        importance = feature_importance_table(pipeline)
        ap = float(result["probability"]["average_precision"])
        lift = lift_at_one_percent(result)
        tags = {
            "project": "purchase-propensity-ml",
            "phase": "phase-3",
            "run_stage": "model_candidate",
            "issue": "51",
            "model_name": spec["name"],
            "model_family": "gradient_boosted_tree",
            "candidate_family": "catboost_native_categorical",
            "evaluation_split": "validation",
            "test_accessed": "false",
            "selection_eligible": "true",
            "record_status": "current",
            "experiment_fingerprint": fingerprint,
            "data_contract_version": contract.version,
            "evaluation_protocol": "probability-topk-v1",
            **git_tags,
        }
        parameters = {
            **{
                key: value
                for key, value in spec.items()
                if key not in {"name", "hypothesis"}
            },
            "hypothesis": spec["hypothesis"],
            "selected_iteration_count": iterations,
            "raw_feature_count": len(model_contract.model_features),
            "numeric_feature_count": len(model_contract.numeric_features),
            "categorical_feature_count": len(model_contract.categorical_features),
            "native_categorical": True,
            "has_time": True,
            "sort_columns": json.dumps(config["ordering"]["sort_columns"]),
            "dropped_features": json.dumps(config["representation"]["drop_features"]),
            "inner_fit_last_cutoff": split.fit_cutoffs[-1],
            "inner_purge_cutoffs": json.dumps(split.purge_cutoffs),
            "inner_early_stopping_cutoffs": json.dumps(split.early_stopping_cutoffs),
        }
        metrics = {
            **build_run_metrics(result),
            "fit_seconds": fit_seconds,
            "selected_iteration_count": float(iterations),
            "ap_change_vs_logistic": ap - logistic_benchmark.average_precision,
            "ap_change_vs_lgbm_r4": ap - leader.average_precision,
            "lift_1pct_change_vs_logistic": lift
            - logistic_benchmark.expected_lift_at_1pct,
            "lift_1pct_change_vs_lgbm_r4": lift - leader.expected_lift_at_1pct,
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
                mlflow.log_artifact(str(importance_path), artifact_path="diagnostics")
            run_id = run.info.run_id
        print(
            f"{spec['name']}: iterations={iterations}, AP={ap:.6f} "
            f"({ap - logistic_benchmark.average_precision:+.6f} vs Logistic, "
            f"{ap - leader.average_precision:+.6f} vs LGBM R4), "
            f"Lift@1%={lift:.3f}"
        )
        registry_rows.append(
            {
                "name": spec["name"],
                "run_id": run_id,
                "status": "created",
                "selected_iteration_count": iterations,
                "average_precision": ap,
                "expected_lift_at_1pct": lift,
                "ap_change_vs_logistic": ap - logistic_benchmark.average_precision,
                "ap_change_vs_lgbm_r4": ap - leader.average_precision,
            }
        )
        del pipeline, importance
        gc.collect()

    previous_rows: list[dict[str, Any]] = []
    if args.registry_output.exists():
        previous = json.loads(args.registry_output.read_text(encoding="utf-8"))
        previous_rows = list(previous.get("runs", []))
    replaced = {row["name"] for row in registry_rows}
    merged = [
        row for row in previous_rows if row.get("name") not in replaced
    ] + registry_rows
    output = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "experiment": args.experiment,
        "issue": 51,
        "protocol_version": config["version"],
        "contract_version": contract.version,
        "test_accessed": False,
        "benchmarks": {
            logistic_benchmark.name: logistic_benchmark.__dict__,
            **{name: benchmark.__dict__ for name, benchmark in tree_benchmarks.items()},
        },
        "runs": sorted(merged, key=lambda row: row["name"]),
    }
    args.registry_output.parent.mkdir(parents=True, exist_ok=True)
    args.registry_output.write_text(
        json.dumps(output, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"Registry: {args.registry_output}")


if __name__ == "__main__":
    main()
