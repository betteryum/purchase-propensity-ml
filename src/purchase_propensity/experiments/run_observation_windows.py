from __future__ import annotations

import argparse
import gc
import hashlib
import json
import tempfile
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow

from purchase_propensity.data.observation_windows import (
    DEFAULT_CONFIG,
    DEFAULT_MANIFEST,
    load_window_config,
    load_window_split,
    sessions_table,
    source_table,
)
from purchase_propensity.features.contract import FeatureContract, load_feature_contract
from purchase_propensity.features.preprocessing import split_model_inputs
from purchase_propensity.models.train_lightgbm import feature_importance_table
from purchase_propensity.experiments.run_regularized_lightgbm import (
    evaluate_pipeline,
    fit_full_train,
    lift_at_one_percent,
    select_tree_count,
    temporal_inner_split,
)
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    build_run_metrics,
    configure_tracking,
    git_metadata,
)


ROOT = Path(__file__).resolve().parents[3]
BASE_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_REGISTRY = ROOT / "reports" / "metrics" / "observation_window_registry.json"


def window_contract(
    base: FeatureContract, config: dict[str, Any], window_days: int
) -> FeatureContract:
    features = tuple(config["numeric_features"]) + tuple(config["categorical_features"])
    forbidden = (
        *config["identifier_columns"],
        config["split_column"],
        config["target"],
    )
    source = dict(config["source"])
    source["expected_columns"] = 4 + len(features)
    result = replace(
        base,
        version=f"{config['version']}-w{window_days}",
        source=source,
        target=config["target"],
        split_column=config["split_column"],
        identifier_columns=tuple(config["identifier_columns"]),
        numeric_features=tuple(config["numeric_features"]),
        categorical_features=tuple(config["categorical_features"]),
        audit_columns=(),
        forbidden_model_columns=tuple(forbidden),
        allowed_download_splits=tuple(config["allowed_download_splits"]),
        locked_splits=tuple(config["locked_splits"]),
        expected_split_rows=config["expected_split_rows_per_window"],
        expected_split_positives=config["expected_split_positives_per_window"],
    )
    result.validate()
    return result


def fingerprint(
    config: dict[str, Any], manifest: dict[str, Any], window_days: int
) -> str:
    content = {
        "protocol": config["version"],
        "source_table": source_table(config),
        "sessions_table": sessions_table(config),
        "source_modified": manifest["source_modified"],
        "window_days": window_days,
        "numeric_features": config["numeric_features"],
        "categorical_features": config["categorical_features"],
        "preprocessing": config["preprocessing"],
        "inner_validation": config["inner_validation"],
        "model": config["r4_model"],
    }
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run symmetric 7/14/30-day R4 observation-window experiments."
    )
    parser.add_argument("--window", default="all", choices=["all", "7", "14", "30"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--base-contract", type=Path, default=BASE_CONTRACT)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--registry-output", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--verbosity", type=int, default=-1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_window_config(args.config)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    base = load_feature_contract(args.base_contract)
    windows = (
        list(config["windows_days"])
        if args.window == "all"
        else [int(args.window)]
    )
    git = git_metadata()
    if git["git.dirty"] != "false":
        raise RuntimeError("Commit and clean the worktree before Issue #23 runs.")

    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )
    benchmark_runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            "tags.issue = '50' AND tags.record_status = 'current' "
            "AND tags.model_name = 'lgbm_r4_stochastic_regularized'"
        ),
        max_results=10,
    )
    if len(benchmark_runs) != 1:
        raise ValueError("Expected one current LightGBM R4 benchmark run.")
    benchmark = benchmark_runs[0].data.metrics
    r4_ap = float(benchmark["validation_average_precision"])
    r4_lift = float(benchmark["validation_expected_lift_at_1pct"])
    r4_weekly = float(benchmark["weekly_min_expected_lift_at_1pct"])
    registry_rows = []

    for window_days in windows:
        model_name = f"lgbm_r4_window_{window_days}d"
        key = fingerprint(config, manifest, window_days)
        current = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=f"tags.experiment_fingerprint = '{key}'",
            max_results=20,
        )
        eligible = [
            run for run in current if run.data.tags.get("record_status") == "current"
        ]
        if len(eligible) > 1:
            raise ValueError(f"Multiple current runs share fingerprint for {model_name}.")
        if eligible and not args.force:
            run_id = eligible[0].info.run_id
            print(f"Keeping existing {model_name}: {run_id}")
            registry_rows.append(
                {"window_days": window_days, "run_id": run_id, "status": "existing"}
            )
            continue
        same_name = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=(
                f"tags.issue = '23' AND tags.model_name = '{model_name}' "
                "AND tags.record_status = 'current'"
            ),
            max_results=20,
        )
        old_runs = {run.info.run_id: run for run in [*current, *same_name]}
        for old in old_runs.values():
            client.set_tag(old.info.run_id, "record_status", "superseded")
            client.set_tag(old.info.run_id, "selection_eligible", "false")

        print(f"Loading {window_days}-day train and validation data ...")
        contract = window_contract(base, config, window_days)
        train = load_window_split(
            "train",
            window_days,
            config_path=args.config,
            manifest_path=args.manifest,
        )
        validation = load_window_split(
            "validation",
            window_days,
            config_path=args.config,
            manifest_path=args.manifest,
        )
        train = train.loc[:, list(contract.download_columns)]
        validation = validation.loc[:, list(contract.download_columns)]
        train_inputs = split_model_inputs(train, contract, expected_split="train")
        validation_inputs = split_model_inputs(
            validation, contract, expected_split="validation"
        )
        train_history_coverage = float(train["has_history"].mean())
        validation_history_coverage = float(validation["has_history"].mean())
        del train, validation
        gc.collect()

        inner_config = config["inner_validation"]
        temporal = temporal_inner_split(
            train_inputs.metadata,
            early_stopping_cutoffs=int(inner_config["early_stopping_cutoffs"]),
            purge_cutoffs=int(inner_config["purge_cutoffs"]),
        )
        spec = dict(config["r4_model"])
        spec["name"] = model_name
        spec["hypothesis"] = (
            f"use a symmetric {window_days}-day history while holding the "
            "R4 learner and temporal protocol fixed"
        )
        print(f"Selecting tree count for {model_name} ...")
        selected_trees, stopping = select_tree_count(
            spec,
            train_inputs,
            temporal,
            contract,
            categorical_min_frequency=int(
                config["preprocessing"]["categorical_min_frequency"]
            ),
            stopping_rounds=int(inner_config["stopping_rounds"]),
            min_delta=float(inner_config["min_delta"]),
            n_jobs=args.n_jobs,
            verbosity=args.verbosity,
        )
        print(f"Refitting {model_name} with {selected_trees} trees ...")
        pipeline, fit_seconds = fit_full_train(
            spec,
            train_inputs,
            contract,
            selected_tree_count=selected_trees,
            categorical_min_frequency=int(
                config["preprocessing"]["categorical_min_frequency"]
            ),
            n_jobs=args.n_jobs,
            verbosity=args.verbosity,
        )
        result = evaluate_pipeline(pipeline, validation_inputs)
        importance = feature_importance_table(pipeline)
        metrics = build_run_metrics(result)
        metrics.update(
            {
                "fit_seconds": fit_seconds,
                "selected_tree_count": float(selected_trees),
                "ap_change_vs_mixed_r4": (
                    metrics["validation_average_precision"] - r4_ap
                ),
                "lift_1pct_change_vs_mixed_r4": (
                    metrics["validation_expected_lift_at_1pct"] - r4_lift
                ),
                "weekly_min_lift_change_vs_mixed_r4": (
                    metrics["weekly_min_expected_lift_at_1pct"] - r4_weekly
                ),
                "train_history_coverage": train_history_coverage,
                "validation_history_coverage": validation_history_coverage,
            }
        )
        tags = {
            "project": "purchase-propensity-ml",
            "phase": "phase-3",
            "issue": "23",
            "model_name": model_name,
            "model_family": "gradient_boosted_tree",
            "candidate_family": "observation_window",
            "run_stage": "window_experiment",
            "evaluation_split": "validation",
            "test_accessed": "false",
            "selection_eligible": "true",
            "record_status": "current",
            "experiment_fingerprint": key,
            "data_contract_version": config["version"],
            "source_table": source_table(config),
            "sessions_table": sessions_table(config),
            "evaluation_protocol": "probability-topk-v1",
            **git,
        }
        parameters = {
            "observation_window_days": window_days,
            "label_horizon_days": 14,
            "selected_tree_count": selected_trees,
            "raw_feature_count": len(contract.model_features),
            "numeric_feature_count": len(contract.numeric_features),
            "categorical_feature_count": len(contract.categorical_features),
            "transformed_feature_count": len(
                pipeline.named_steps["preprocessor"].get_feature_names_out()
            ),
            "categorical_min_frequency": config["preprocessing"][
                "categorical_min_frequency"
            ],
            "source_modified": manifest["source_modified"],
            **{
                key: value
                for key, value in spec.items()
                if key not in {"name", "hypothesis"}
            },
        }
        with mlflow.start_run(run_name=model_name, tags=tags) as run:
            mlflow.log_params(parameters)
            mlflow.log_metrics(metrics)
            mlflow.log_dict(result["probability"], "evaluation/probability.json")
            mlflow.log_dict(result["ranking"], "evaluation/ranking.json")
            mlflow.log_dict(stopping, "training/early_stopping.json")
            mlflow.log_artifact(str(args.config), artifact_path="training")
            with tempfile.TemporaryDirectory() as directory:
                temp = Path(directory)
                model_path = temp / f"{model_name}.joblib"
                importance_path = temp / "feature_importance.csv"
                joblib.dump(pipeline, model_path)
                importance.to_csv(importance_path, index=False)
                mlflow.log_artifact(str(model_path), artifact_path="model")
                mlflow.log_artifact(
                    str(importance_path), artifact_path="diagnostics"
                )
            run_id = run.info.run_id
        print(
            f"{model_name}: trees={selected_trees}, "
            f"AP={metrics['validation_average_precision']:.6f}, "
            f"Lift@1%={metrics['validation_expected_lift_at_1pct']:.3f}, "
            f"weekly-min={metrics['weekly_min_expected_lift_at_1pct']:.3f}"
        )
        registry_rows.append(
            {
                "window_days": window_days,
                "model_name": model_name,
                "run_id": run_id,
                "status": "created",
                "selected_tree_count": selected_trees,
                "average_precision": metrics["validation_average_precision"],
                "expected_lift_at_1pct": metrics[
                    "validation_expected_lift_at_1pct"
                ],
                "weekly_min_expected_lift_at_1pct": metrics[
                    "weekly_min_expected_lift_at_1pct"
                ],
            }
        )
        del pipeline, importance, train_inputs, validation_inputs
        gc.collect()

    previous_rows = []
    if args.registry_output.exists():
        previous_rows = json.loads(args.registry_output.read_text()).get("runs", [])
    replaced = {row["window_days"] for row in registry_rows}
    merged = [row for row in previous_rows if row.get("window_days") not in replaced]
    merged.extend(registry_rows)
    output = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "issue": 23,
        "protocol_version": config["version"],
        "source_table": source_table(config),
        "test_accessed": False,
        "mixed_window_r4_run_id": benchmark_runs[0].info.run_id,
        "runs": sorted(merged, key=lambda row: row["window_days"]),
    }
    args.registry_output.parent.mkdir(parents=True, exist_ok=True)
    args.registry_output.write_text(
        json.dumps(output, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"Registry: {args.registry_output}")


if __name__ == "__main__":
    main()

