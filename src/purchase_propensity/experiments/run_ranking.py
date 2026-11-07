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
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMRanker
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from purchase_propensity.data.local_snapshot import DEFAULT_MANIFEST, load_local_split
from purchase_propensity.evaluation.ranking import (
    DEFAULT_TOP_FRACTIONS,
    evaluate_ranking_scores,
)
from purchase_propensity.experiments.run_regularized_lightgbm import (
    modeling_contract,
    temporal_inner_split,
)
from purchase_propensity.features.contract import FeatureContract, load_feature_contract
from purchase_propensity.features.preprocessing import (
    ModelInputs,
    build_linear_preprocessor,
    split_model_inputs,
)
from purchase_propensity.models.train_lightgbm import feature_importance_table
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    configure_tracking,
    git_metadata,
)

ROOT = project_root()
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_CONFIG = ROOT / "configs" / "phase3_ranking.yaml"
DEFAULT_REGISTRY = ROOT / "reports" / "metrics" / "ranking_registry.json"


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def group_sizes(metadata: pd.DataFrame) -> np.ndarray:
    """Return the original contiguous cutoff sizes."""

    dates = pd.to_datetime(metadata["cutoff_date"]).reset_index(drop=True)
    if not dates.is_monotonic_increasing:
        raise ValueError("Ranking rows must be ordered by cutoff_date.")
    runs = dates.ne(dates.shift()).cumsum()
    counts = runs.groupby(runs, sort=False).size().to_numpy(dtype="int32")
    if int(counts.sum()) != len(metadata):
        raise ValueError("Ranking group sizes do not sum to row count.")
    return counts


def query_ordered_inputs(inputs: ModelInputs) -> ModelInputs:
    """Order by cutoff and a label-free stable hash before query chunking."""

    metadata = inputs.metadata.reset_index(drop=True)
    order = (
        metadata.assign(
            _cutoff=pd.to_datetime(metadata["cutoff_date"]),
            _visitor_hash=pd.util.hash_pandas_object(
                metadata["visitor_id"].astype("string"), index=False
            ).to_numpy(dtype="uint64"),
            _visitor=metadata["visitor_id"].astype(str),
            _position=np.arange(len(metadata)),
        )
        .sort_values(
            ["_cutoff", "_visitor_hash", "_visitor", "_position"],
            kind="stable",
        )["_position"]
        .to_numpy()
    )
    return ModelInputs(
        X=inputs.X.iloc[order].reset_index(drop=True),
        y=inputs.y.iloc[order].reset_index(drop=True),
        metadata=inputs.metadata.iloc[order].reset_index(drop=True),
    )


def query_group_sizes(metadata: pd.DataFrame, *, max_query_rows: int) -> np.ndarray:
    """Split each cutoff into deterministic contiguous queries of <= limit."""

    if max_query_rows < 1:
        raise ValueError("max_query_rows must be positive.")
    cutoff_sizes = group_sizes(metadata)
    query_sizes: list[int] = []
    for cutoff_size in cutoff_sizes:
        remaining = int(cutoff_size)
        while remaining:
            size = min(remaining, max_query_rows)
            query_sizes.append(size)
            remaining -= size
    result = np.asarray(query_sizes, dtype="int32")
    if int(result.sum()) != len(metadata) or int(result.max()) > max_query_rows:
        raise ValueError("Invalid LightGBM ranking query construction.")
    return result


def ndcg_at_fraction(
    y_true: np.ndarray,
    y_score: np.ndarray,
    groups: np.ndarray,
    *,
    top_fraction: float,
) -> float:
    """Macro-average binary NDCG at a capacity fraction across queries."""

    labels = np.asarray(y_true, dtype="int8")
    scores = np.asarray(y_score, dtype="float64")
    sizes = np.asarray(groups, dtype="int64")
    if labels.size != scores.size or int(sizes.sum()) != labels.size:
        raise ValueError("Labels, scores, and ranking groups are misaligned.")
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be inside (0, 1].")
    values: list[float] = []
    start = 0
    for size in sizes:
        stop = start + int(size)
        group_y = labels[start:stop]
        group_scores = scores[start:stop]
        k = max(1, math.ceil(int(size) * top_fraction))
        order = np.argsort(-group_scores, kind="stable")[:k]
        discounts = 1.0 / np.log2(np.arange(k, dtype=float) + 2.0)
        dcg = float(np.sum(group_y[order] * discounts))
        ideal_positive_count = min(int(group_y.sum()), k)
        if ideal_positive_count == 0:
            raise ValueError("A ranking cutoff contains no positive examples.")
        idcg = float(np.sum(discounts[:ideal_positive_count]))
        values.append(dcg / idcg)
        start = stop
    return float(np.mean(values))


def mean_weekly_ndcg_at_1pct(
    y_true: np.ndarray,
    y_score: np.ndarray,
    weight: np.ndarray | None,
    group: np.ndarray,
) -> tuple[str, float, bool]:
    """LightGBM custom metric aligned to weekly one-percent capacity."""

    del weight
    return (
        "mean_weekly_ndcg_at_1pct",
        ndcg_at_fraction(y_true, y_score, group, top_fraction=0.01),
        True,
    )


def make_weekly_ndcg_metric(
    weekly_cutoff_sizes: np.ndarray,
) -> Any:
    """Bind original weekly boundaries while LightGBM trains on query chunks."""

    sizes = np.asarray(weekly_cutoff_sizes, dtype="int32")

    def metric(
        y_true: np.ndarray,
        y_score: np.ndarray,
        weight: np.ndarray | None,
        group: np.ndarray,
    ) -> tuple[str, float, bool]:
        del weight
        if int(np.asarray(group).sum()) != int(sizes.sum()):
            raise ValueError("LightGBM query chunks and weekly cutoffs are misaligned.")
        return (
            "mean_weekly_ndcg_at_1pct",
            ndcg_at_fraction(y_true, y_score, sizes, top_fraction=0.01),
            True,
        )

    return metric


def ranker_from_spec(
    spec: dict[str, Any],
    *,
    n_estimators: int,
    n_jobs: int,
    verbosity: int,
) -> LGBMRanker:
    parameters: dict[str, Any] = {
        "objective": spec["objective"],
        "metric": "None",
        "n_estimators": n_estimators,
        "learning_rate": float(spec["learning_rate"]),
        "num_leaves": int(spec["num_leaves"]),
        "max_depth": int(spec["max_depth"]),
        "min_child_samples": int(spec["min_child_samples"]),
        "min_child_weight": float(spec["min_child_weight"]),
        "subsample": float(spec["subsample"]),
        "subsample_freq": int(spec["subsample_freq"]),
        "colsample_bytree": float(spec["colsample_bytree"]),
        "reg_alpha": float(spec["reg_alpha"]),
        "reg_lambda": float(spec["reg_lambda"]),
        "random_state": 42,
        "deterministic": True,
        "force_col_wise": True,
        "importance_type": "gain",
        "n_jobs": n_jobs,
        "verbosity": verbosity,
    }
    if spec["objective"] == "lambdarank":
        parameters["label_gain"] = [0, 1]
        parameters["lambdarank_truncation_level"] = int(
            spec["lambdarank_truncation_level"]
        )
        parameters["lambdarank_norm"] = True
    return LGBMRanker(**parameters)


def select_tree_count(
    spec: dict[str, Any],
    train_inputs: ModelInputs,
    split: Any,
    contract: FeatureContract,
    *,
    categorical_min_frequency: int,
    max_query_rows: int,
    stopping_rounds: int,
    min_delta: float,
    n_jobs: int,
    verbosity: int,
) -> tuple[int, dict[str, Any]]:
    fit_X = train_inputs.X.iloc[split.fit_indices]
    fit_y = train_inputs.y.iloc[split.fit_indices]
    fit_metadata = train_inputs.metadata.iloc[split.fit_indices]
    stop_X = train_inputs.X.iloc[split.early_stopping_indices]
    stop_y = train_inputs.y.iloc[split.early_stopping_indices]
    stop_metadata = train_inputs.metadata.iloc[split.early_stopping_indices]
    fit_groups = query_group_sizes(fit_metadata, max_query_rows=max_query_rows)
    stop_groups = query_group_sizes(stop_metadata, max_query_rows=max_query_rows)
    stop_weekly_cutoff_sizes = group_sizes(stop_metadata)
    preprocessor = build_linear_preprocessor(
        contract, categorical_min_frequency=categorical_min_frequency
    )
    transformed_fit = preprocessor.fit_transform(fit_X, fit_y)
    transformed_stop = preprocessor.transform(stop_X)
    ranker = ranker_from_spec(
        spec,
        n_estimators=int(spec["max_estimators"]),
        n_jobs=n_jobs,
        verbosity=verbosity,
    )
    history: dict[str, Any] = {}
    ranker.fit(
        transformed_fit,
        fit_y,
        group=fit_groups,
        eval_X=transformed_stop,
        eval_y=stop_y,
        eval_group=[stop_groups],
        eval_names=["inner_early_stopping"],
        eval_metric=make_weekly_ndcg_metric(stop_weekly_cutoff_sizes),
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
    best_iteration = int(ranker.best_iteration_)
    if not 1 <= best_iteration <= int(spec["max_estimators"]):
        raise ValueError(f"Invalid best iteration: {best_iteration}")
    evidence = {
        "used": True,
        "metric": "mean_weekly_ndcg_at_1pct",
        "selected_tree_count": best_iteration,
        "max_estimators": int(spec["max_estimators"]),
        "stopping_rounds": stopping_rounds,
        "min_delta": min_delta,
        "fit_cutoffs": split.fit_cutoffs,
        "purge_cutoffs": split.purge_cutoffs,
        "early_stopping_cutoffs": split.early_stopping_cutoffs,
        "fit_groups": len(fit_groups),
        "early_stopping_groups": len(stop_groups),
        "max_query_rows": int(max_query_rows),
        "early_stopping_weekly_cutoffs": len(stop_weekly_cutoff_sizes),
        "fit_rows": len(fit_y),
        "early_stopping_rows": len(stop_y),
        "fit_positives": int(fit_y.sum()),
        "early_stopping_positives": int(stop_y.sum()),
        "evaluation_history": history,
    }
    del transformed_fit, transformed_stop, preprocessor, ranker
    gc.collect()
    return best_iteration, evidence


def fit_full_train(
    spec: dict[str, Any],
    train_inputs: ModelInputs,
    contract: FeatureContract,
    *,
    tree_count: int,
    categorical_min_frequency: int,
    max_query_rows: int,
    n_jobs: int,
    verbosity: int,
) -> tuple[Pipeline, float]:
    preprocessor = build_linear_preprocessor(
        contract, categorical_min_frequency=categorical_min_frequency
    )
    transformed = preprocessor.fit_transform(train_inputs.X, train_inputs.y)
    ranker = ranker_from_spec(
        spec, n_estimators=tree_count, n_jobs=n_jobs, verbosity=verbosity
    )
    groups = query_group_sizes(train_inputs.metadata, max_query_rows=max_query_rows)
    started = time.perf_counter()
    ranker.fit(transformed, train_inputs.y, group=groups)
    elapsed = time.perf_counter() - started
    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", ranker)])
    del transformed
    gc.collect()
    return pipeline, float(elapsed)


def evaluate_ordering_scores(
    metadata: pd.DataFrame,
    y_true: pd.Series,
    scores: np.ndarray,
) -> dict[str, Any]:
    """Evaluate arbitrary ranking margins without treating them as probabilities."""

    target = pd.Series(y_true, copy=False).astype("int8").reset_index(drop=True)
    values = np.asarray(scores, dtype="float64")
    aligned = metadata.reset_index(drop=True)
    if len(target) != len(values) or len(target) != len(aligned):
        raise ValueError("Ranking scores, labels, and metadata are misaligned.")
    if not np.isfinite(values).all():
        raise ValueError("Ranking margins contain NaN or infinity.")
    frame = pd.DataFrame(
        {
            "cutoff_date": pd.to_datetime(aligned["cutoff_date"]),
            "target": target,
            "score": values,
        }
    )
    by_cutoff = []
    for cutoff, group in frame.groupby("cutoff_date", sort=True):
        by_cutoff.append(
            {
                "cutoff_date": pd.Timestamp(cutoff).date().isoformat(),
                "rows": len(group),
                "positives": int(group["target"].sum()),
                "average_precision": float(
                    average_precision_score(group["target"], group["score"])
                ),
                "roc_auc": float(roc_auc_score(group["target"], group["score"])),
            }
        )
    quantile_levels = [0.0, 0.5, 0.9, 0.99, 0.999, 1.0]
    quantiles = np.quantile(values, quantile_levels)
    macro_weekly_ap = float(np.mean([row["average_precision"] for row in by_cutoff]))
    macro_weekly_roc_auc = float(np.mean([row["roc_auc"] for row in by_cutoff]))
    return {
        "score_semantics": "ranking_margin_not_probability",
        "probability_metrics_available": False,
        "validation_rows": len(target),
        "validation_positives": int(target.sum()),
        "validation_positive_rate": float(target.mean()),
        "unique_score_count": int(np.unique(values).size),
        "average_precision": float(average_precision_score(target, values)),
        "roc_auc": float(roc_auc_score(target, values)),
        "macro_weekly_average_precision": macro_weekly_ap,
        "macro_weekly_roc_auc": macro_weekly_roc_auc,
        "score_quantiles": {
            str(level): float(value)
            for level, value in zip(quantile_levels, quantiles, strict=True)
        },
        "by_cutoff": by_cutoff,
    }


def evaluate_pipeline(pipeline: Pipeline, inputs: ModelInputs) -> dict[str, Any]:
    started = time.perf_counter()
    scores = pipeline.predict(inputs.X)
    elapsed = time.perf_counter() - started
    return {
        "scoring_seconds": float(elapsed),
        "ordering": evaluate_ordering_scores(inputs.metadata, inputs.y, scores),
        "ranking": evaluate_ranking_scores(
            inputs.metadata,
            inputs.y,
            scores,
            top_fractions=DEFAULT_TOP_FRACTIONS,
        ),
    }


def fraction_result(result: dict[str, Any], top_percent: float) -> dict[str, Any]:
    return next(
        row
        for row in result["ranking"]["fractions"]
        if row["top_percent"] == top_percent
    )


def ranking_run_metrics(result: dict[str, Any]) -> dict[str, float]:
    ordering = result["ordering"]
    metrics: dict[str, float] = {
        "validation_average_precision": ordering["average_precision"],
        "validation_roc_auc": ordering["roc_auc"],
        "validation_macro_weekly_average_precision": ordering[
            "macro_weekly_average_precision"
        ],
        "validation_macro_weekly_roc_auc": ordering["macro_weekly_roc_auc"],
        "validation_positive_rate": ordering["validation_positive_rate"],
        "validation_rows": ordering["validation_rows"],
        "validation_positives": ordering["validation_positives"],
        "validation_unique_score_count": ordering["unique_score_count"],
        "scoring_seconds": result["scoring_seconds"],
    }
    for row in result["ranking"]["fractions"]:
        label = f"{row['top_percent']:g}".replace(".", "_") + "pct"
        micro, macro = row["micro"], row["macro"]
        metrics.update(
            {
                f"validation_expected_precision_at_{label}": micro[
                    "tie_aware_expected_precision"
                ],
                f"validation_expected_recall_at_{label}": micro[
                    "tie_aware_expected_recall"
                ],
                f"validation_expected_lift_at_{label}": micro[
                    "tie_aware_expected_lift"
                ],
                f"macro_expected_lift_at_{label}": macro["tie_aware_expected_lift"],
                f"weekly_min_expected_lift_at_{label}": min(
                    item["tie_aware_expected_lift"] for item in row["by_cutoff"]
                ),
                f"weekly_max_expected_lift_at_{label}": max(
                    item["tie_aware_expected_lift"] for item in row["by_cutoff"]
                ),
            }
        )
    return metrics


def current_benchmarks(client: Any, experiment_id: str) -> dict[str, dict[str, float]]:
    expected = {
        "lgbm_r2_leaf_constrained": "50",
        "lgbm_r4_stochastic_regularized": "50",
        "catboost_c2_bernoulli_stochastic": "51",
    }
    found: dict[str, dict[str, float]] = {}
    for name, issue in expected.items():
        runs = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=(
                f"tags.issue = '{issue}' AND tags.model_name = '{name}' "
                "AND tags.record_status = 'current'"
            ),
            order_by=["attributes.start_time DESC"],
            max_results=10,
        )
        if len(runs) != 1:
            raise ValueError(
                f"Expected one current benchmark run for {name}; found {len(runs)}"
            )
        metrics = runs[0].data.metrics
        found[name] = {
            "average_precision": float(metrics["validation_average_precision"]),
            "expected_lift_at_1pct": float(metrics["validation_expected_lift_at_1pct"]),
            "weekly_min_lift_at_1pct": float(
                metrics["weekly_min_expected_lift_at_1pct"]
            ),
        }
    return found


def candidate_fingerprint(
    spec: dict[str, Any], config: dict[str, Any], contract_version: str
) -> str:
    stable = {
        "protocol": config["version"],
        "contract_version": contract_version,
        "representation": config["representation"],
        "business_target": config["business_target"],
        "query_construction": config["query_construction"],
        "inner_validation": config["inner_validation"],
        "candidate": spec,
    }
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run cutoff-group ranking candidates.")
    parser.add_argument("--candidate", default="all")
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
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
    if args.candidate != "all":
        candidates = [row for row in candidates if row["name"] == args.candidate]
        if not candidates:
            raise ValueError(f"Unknown candidate: {args.candidate}")
    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )
    benchmarks = current_benchmarks(client, experiment_id)
    leader = benchmarks["lgbm_r4_stochastic_regularized"]

    print("Loading, ordering, and grouping complete train and validation splits ...")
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
    train_inputs = query_ordered_inputs(
        split_model_inputs(
            train.loc[:, list(model_contract.download_columns)],
            model_contract,
            expected_split="train",
        )
    )
    validation_inputs = query_ordered_inputs(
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
        trees, stopping = select_tree_count(
            spec,
            train_inputs,
            split,
            model_contract,
            categorical_min_frequency=int(
                config["representation"]["categorical_min_frequency"]
            ),
            max_query_rows=int(config["query_construction"]["max_query_rows"]),
            stopping_rounds=int(inner["stopping_rounds"]),
            min_delta=float(inner["min_delta"]),
            n_jobs=args.n_jobs,
            verbosity=args.verbosity,
        )
        print(f"Refitting {spec['name']} on full train with {trees} trees ...")
        pipeline, fit_seconds = fit_full_train(
            spec,
            train_inputs,
            model_contract,
            tree_count=trees,
            categorical_min_frequency=int(
                config["representation"]["categorical_min_frequency"]
            ),
            max_query_rows=int(config["query_construction"]["max_query_rows"]),
            n_jobs=args.n_jobs,
            verbosity=args.verbosity,
        )
        result = evaluate_pipeline(pipeline, validation_inputs)
        importance = feature_importance_table(pipeline)
        metrics = ranking_run_metrics(result)
        ap = float(metrics["validation_average_precision"])
        lift = float(metrics["validation_expected_lift_at_1pct"])
        weekly_min = float(metrics["weekly_min_expected_lift_at_1pct"])
        tags = {
            "project": "purchase-propensity-ml",
            "phase": "phase-3",
            "run_stage": "model_candidate",
            "issue": "52",
            "model_name": spec["name"],
            "model_family": "learning_to_rank",
            "candidate_family": "cutoff_group_ranker",
            "evaluation_split": "validation",
            "test_accessed": "false",
            "selection_eligible": "true",
            "record_status": "current",
            "experiment_fingerprint": fingerprint,
            "data_contract_version": contract.version,
            "evaluation_protocol": "weekly-topk-ranking-v1",
            "score_semantics": "ranking_margin_not_probability",
            "probability_metrics_available": "false",
            **git_tags,
        }
        parameters = {
            **{
                key: value
                for key, value in spec.items()
                if key not in {"name", "hypothesis"}
            },
            "hypothesis": spec["hypothesis"],
            "selected_tree_count": trees,
            "raw_feature_count": len(model_contract.model_features),
            "transformed_feature_count": len(
                pipeline.named_steps["preprocessor"].get_feature_names_out()
            ),
            "group_column": config["business_target"]["group_column"],
            "top_fraction": config["business_target"]["top_fraction"],
            "original_train_cutoff_count": len(group_sizes(train_inputs.metadata)),
            "original_validation_cutoff_count": len(
                group_sizes(validation_inputs.metadata)
            ),
            "train_group_count": len(
                query_group_sizes(
                    train_inputs.metadata,
                    max_query_rows=int(config["query_construction"]["max_query_rows"]),
                )
            ),
            "validation_group_count": len(
                query_group_sizes(
                    validation_inputs.metadata,
                    max_query_rows=int(config["query_construction"]["max_query_rows"]),
                )
            ),
            "max_query_rows": int(config["query_construction"]["max_query_rows"]),
            "query_strategy": config["query_construction"]["strategy"],
            "query_uses_target": config["query_construction"]["uses_target"],
            "inner_purge_cutoffs": json.dumps(split.purge_cutoffs),
            "inner_early_stopping_cutoffs": json.dumps(split.early_stopping_cutoffs),
        }
        metrics.update(
            {
                "fit_seconds": fit_seconds,
                "selected_tree_count": float(trees),
                "ap_change_vs_lgbm_r4": ap - leader["average_precision"],
                "lift_1pct_change_vs_lgbm_r4": lift - leader["expected_lift_at_1pct"],
                "weekly_min_lift_change_vs_lgbm_r4": weekly_min
                - leader["weekly_min_lift_at_1pct"],
            }
        )
        with mlflow.start_run(run_name=spec["name"], tags=tags) as run:
            mlflow.log_params(parameters)
            mlflow.log_metrics(metrics)
            mlflow.log_dict(result["ordering"], "evaluation/ordering.json")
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
            f"{spec['name']}: trees={trees}, AP={ap:.6f}, Lift@1%={lift:.3f}, weekly_min={weekly_min:.3f}, delta_Lift_vs_R4={lift - leader['expected_lift_at_1pct']:+.3f}"
        )
        registry_rows.append(
            {
                "name": spec["name"],
                "run_id": run_id,
                "status": "created",
                "selected_tree_count": trees,
                "average_precision": ap,
                "expected_lift_at_1pct": lift,
                "weekly_min_lift_at_1pct": weekly_min,
            }
        )
        del pipeline, importance
        gc.collect()

    previous_rows: list[dict[str, Any]] = []
    if args.registry_output.exists():
        previous_rows = json.loads(args.registry_output.read_text())["runs"]
    replaced = {row["name"] for row in registry_rows}
    merged = [
        row for row in previous_rows if row.get("name") not in replaced
    ] + registry_rows
    output = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "experiment": args.experiment,
        "issue": 52,
        "protocol_version": config["version"],
        "contract_version": contract.version,
        "test_accessed": False,
        "score_semantics": "ranking_margin_not_probability",
        "benchmarks": benchmarks,
        "runs": sorted(merged, key=lambda row: row["name"]),
    }
    args.registry_output.parent.mkdir(parents=True, exist_ok=True)
    args.registry_output.write_text(
        json.dumps(output, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"Registry: {args.registry_output}")


if __name__ == "__main__":
    main()
