from __future__ import annotations

import argparse
import gc
import hashlib
import json
import tempfile
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

import joblib
import mlflow
import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from purchase_propensity.data.local_snapshot import DEFAULT_MANIFEST, load_local_split
from purchase_propensity.evaluation.classification import evaluate_probability_scores
from purchase_propensity.evaluation.ranking import (
    DEFAULT_TOP_FRACTIONS,
    evaluate_ranking_scores,
)
from purchase_propensity.features.contract import FeatureContract, load_feature_contract
from purchase_propensity.features.preprocessing import (
    build_linear_preprocessor,
    split_model_inputs,
)
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    build_run_metrics,
    configure_tracking,
    git_metadata,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_EXPERIMENT_CONFIG = ROOT / "configs" / "phase3_feature_experiments.yaml"
DEFAULT_SCORECARD = ROOT / "reports" / "metrics" / "model_scorecard.json"
DEFAULT_REGISTRY = ROOT / "reports" / "metrics" / "feature_experiment_registry.json"


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    family: str
    dropped_features: tuple[str, ...] = ()
    categorical_min_frequency: int | None = None


def load_experiment_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def validate_feature_groups(
    contract: FeatureContract, groups: dict[str, list[str]]
) -> None:
    expected = set(contract.model_features)
    flattened = [feature for values in groups.values() for feature in values]
    duplicates = sorted(
        {feature for feature in flattened if flattened.count(feature) > 1}
    )
    missing = expected - set(flattened)
    unexpected = set(flattened) - expected
    if duplicates or missing or unexpected:
        raise ValueError(
            "Feature groups must partition the model features exactly. "
            f"duplicates={duplicates}, missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}"
        )


def find_zero_variance_features(
    frame: Any, contract: FeatureContract
) -> tuple[str, ...]:
    return tuple(
        feature
        for feature in contract.model_features
        if frame[feature].dropna().nunique() <= 1
    )


def experiment_specs(
    *,
    stage: str,
    zero_variance: Iterable[str],
    config: dict[str, Any],
) -> list[ExperimentSpec]:
    zero = tuple(sorted(set(zero_variance)))
    specs: list[ExperimentSpec] = []
    if stage in {"all", "zero-variance"}:
        specs.append(
            ExperimentSpec(
                name="logistic_drop_zero_variance",
                family="zero_variance",
                dropped_features=zero,
            )
        )
    if stage in {"all", "time-on-site"}:
        specs.append(
            ExperimentSpec(
                name="logistic_without_time_on_site",
                family="time_on_site",
                dropped_features=tuple(
                    sorted({*zero, "time_on_site_seconds_30d"})
                ),
            )
        )
    if stage in {"all", "rare-category"}:
        specs.append(
            ExperimentSpec(
                name="logistic_rare_categories",
                family="rare_category",
                dropped_features=zero,
                categorical_min_frequency=int(
                    config["rare_category_min_frequency"]
                ),
            )
        )
    if stage in {"all", "feature-ablation"}:
        for group, features in config["feature_groups"].items():
            specs.append(
                ExperimentSpec(
                    name=f"logistic_ablate_{group}",
                    family="feature_group_ablation",
                    dropped_features=tuple(sorted({*zero, *features})),
                )
            )
    return specs


def contract_without(
    contract: FeatureContract, dropped_features: Iterable[str]
) -> FeatureContract:
    dropped = set(dropped_features)
    if unknown := dropped - set(contract.model_features):
        raise ValueError(f"Cannot drop unknown model features: {sorted(unknown)}")
    variant = replace(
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
    if not variant.model_features:
        raise ValueError("An experiment cannot remove every model feature.")
    return variant


def build_pipeline(
    contract: FeatureContract,
    *,
    categorical_min_frequency: int | None,
    max_iter: int,
) -> Pipeline:
    return Pipeline(
        [
            (
                "preprocessor",
                build_linear_preprocessor(
                    contract,
                    categorical_min_frequency=categorical_min_frequency,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    solver="newton-cholesky",
                    C=1.0,
                    l1_ratio=0.0,
                    class_weight=None,
                    fit_intercept=True,
                    tol=1e-4,
                    max_iter=max_iter,
                ),
            ),
        ]
    )


def positive_scores(pipeline: Pipeline, X: Any) -> np.ndarray:
    classifier = pipeline.named_steps["classifier"]
    positive_index = int(np.flatnonzero(classifier.classes_ == 1)[0])
    return pipeline.predict_proba(X)[:, positive_index]


def evaluate(
    pipeline: Pipeline, validation_inputs: Any
) -> dict[str, Any]:
    started = time.perf_counter()
    scores = positive_scores(pipeline, validation_inputs.X)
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


def fingerprint(spec: ExperimentSpec, contract_version: str) -> str:
    payload = {
        "protocol": "feature-experiments-v1",
        "contract_version": contract_version,
        "spec": {
            "name": spec.name,
            "family": spec.family,
            "dropped_features": spec.dropped_features,
            "categorical_min_frequency": spec.categorical_min_frequency,
        },
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run controlled Phase 3 feature experiments."
    )
    parser.add_argument(
        "--stage",
        choices=[
            "all",
            "zero-variance",
            "time-on-site",
            "rare-category",
            "feature-ablation",
        ],
        default="all",
    )
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--config", type=Path, default=DEFAULT_EXPERIMENT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--scorecard", type=Path, default=DEFAULT_SCORECARD)
    parser.add_argument("--registry-output", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = load_feature_contract(args.contract)
    config = load_experiment_config(args.config)
    validate_feature_groups(contract, config["feature_groups"])
    baseline = json.loads(args.scorecard.read_text(encoding="utf-8"))["models"][
        "logistic_baseline"
    ]
    baseline_ap = float(baseline["probability"]["average_precision"])
    baseline_lift = lift_at_one_percent(baseline)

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
    zero_variance = find_zero_variance_features(train, contract)
    expected = set(config["known_zero_variance_candidates"])
    if not expected <= set(zero_variance):
        raise ValueError(
            "Expected zero-variance candidates were not constant in train: "
            f"{sorted(expected - set(zero_variance))}"
        )
    specs = experiment_specs(
        stage=args.stage, zero_variance=zero_variance, config=config
    )
    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )
    git_tags = git_metadata()
    registry: list[dict[str, Any]] = []

    for spec in specs:
        key = fingerprint(spec, contract.version)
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
            print(f"Keeping existing run {spec.name}: {run_id}")
            registry.append({"name": spec.name, "run_id": run_id, "status": "existing"})
            continue
        for old in matches:
            client.set_tag(old.info.run_id, "record_status", "superseded")
            client.set_tag(old.info.run_id, "selection_eligible", "false")

        variant_contract = contract_without(contract, spec.dropped_features)
        train_inputs = split_model_inputs(
            train.loc[:, list(variant_contract.download_columns)],
            variant_contract,
            expected_split="train",
        )
        validation_inputs = split_model_inputs(
            validation.loc[:, list(variant_contract.download_columns)],
            variant_contract,
            expected_split="validation",
        )
        pipeline = build_pipeline(
            variant_contract,
            categorical_min_frequency=spec.categorical_min_frequency,
            max_iter=args.max_iter,
        )
        print(f"Fitting {spec.name} ...")
        started = time.perf_counter()
        pipeline.fit(train_inputs.X, train_inputs.y)
        fit_seconds = time.perf_counter() - started
        classifier = pipeline.named_steps["classifier"]
        transformed_feature_count = len(
            pipeline.named_steps["preprocessor"].get_feature_names_out()
        )
        if int(classifier.n_iter_[0]) >= args.max_iter:
            raise RuntimeError(f"{spec.name} did not converge.")
        result = evaluate(pipeline, validation_inputs)
        ap = float(result["probability"]["average_precision"])
        lift = lift_at_one_percent(result)
        tags = {
            "project": "purchase-propensity-ml",
            "phase": "phase-3",
            "run_stage": "feature_experiment",
            "experiment_family": spec.family,
            "model_name": spec.name,
            "model_family": "linear",
            "evaluation_split": "validation",
            "test_accessed": "false",
            "data_contract_version": contract.version,
            "evaluation_protocol": "probability-topk-v1",
            "experiment_fingerprint": key,
            "record_status": "current",
            "selection_eligible": "true",
            **git_tags,
        }
        parameters = {
            "fit_split": "train",
            "evaluation_split": "validation",
            "train_rows": len(train_inputs.y),
            "train_positives": int(train_inputs.y.sum()),
            "raw_feature_count": len(variant_contract.model_features),
            "transformed_feature_count": transformed_feature_count,
            "dropped_features": json.dumps(spec.dropped_features),
            "categorical_min_frequency": (
                "none"
                if spec.categorical_min_frequency is None
                else spec.categorical_min_frequency
            ),
            "max_iter": args.max_iter,
            "solver": "newton-cholesky",
            "C": 1.0,
        }
        metrics = {
            **build_run_metrics(result),
            "fit_seconds": float(fit_seconds),
            "actual_iterations": int(classifier.n_iter_[0]),
            "ap_change_vs_logistic_baseline": ap - baseline_ap,
            "lift_1pct_change_vs_logistic_baseline": lift - baseline_lift,
        }
        with mlflow.start_run(run_name=spec.name, tags=tags) as run:
            mlflow.log_params(parameters)
            mlflow.log_metrics(metrics)
            mlflow.log_dict(result["probability"], "evaluation/probability.json")
            mlflow.log_dict(result["ranking"], "evaluation/ranking.json")
            mlflow.log_dict(
                {
                    "spec": spec.__dict__,
                    "baseline_average_precision": baseline_ap,
                    "baseline_expected_lift_at_1pct": baseline_lift,
                },
                "experiment/spec.json",
            )
            mlflow.log_artifact(str(args.config), artifact_path="experiment")
            with tempfile.TemporaryDirectory() as directory:
                model_path = Path(directory) / f"{spec.name}.joblib"
                joblib.dump(pipeline, model_path)
                mlflow.log_artifact(str(model_path), artifact_path="model")
            run_id = run.info.run_id
        print(
            f"{spec.name}: AP={ap:.6f} ({ap-baseline_ap:+.6f}), "
            f"Lift@1%={lift:.3f} ({lift-baseline_lift:+.3f})"
        )
        registry.append(
            {
                "name": spec.name,
                "run_id": run_id,
                "status": "created",
                "average_precision": ap,
                "expected_lift_at_1pct": lift,
                "ap_change_vs_logistic_baseline": ap - baseline_ap,
                "lift_change_vs_logistic_baseline": lift - baseline_lift,
            }
        )
        del pipeline, train_inputs, validation_inputs
        gc.collect()

    previous_runs: list[dict[str, Any]] = []
    previous_stages: list[str] = []
    if args.registry_output.exists():
        previous = json.loads(args.registry_output.read_text(encoding="utf-8"))
        previous_runs = list(previous.get("runs", []))
        previous_stages = list(previous.get("stages_run", []))
    replaced_names = {row["name"] for row in registry}
    merged_runs = [
        row for row in previous_runs if row.get("name") not in replaced_names
    ] + registry
    output = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "stages_run": sorted({*previous_stages, args.stage}),
        "experiment": args.experiment,
        "contract_version": contract.version,
        "test_accessed": False,
        "zero_variance_features": list(zero_variance),
        "logistic_baseline_average_precision": baseline_ap,
        "logistic_baseline_expected_lift_at_1pct": baseline_lift,
        "runs": sorted(merged_runs, key=lambda row: row["name"]),
    }
    args.registry_output.parent.mkdir(parents=True, exist_ok=True)
    args.registry_output.write_text(
        json.dumps(output, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"Registry: {args.registry_output}")


if __name__ == "__main__":
    main()
