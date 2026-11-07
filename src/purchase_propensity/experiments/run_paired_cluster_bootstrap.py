from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import mlflow
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from purchase_propensity.data.local_snapshot import load_local_split
from purchase_propensity.experiments.cluster_bootstrap import (
    DELTA_COLUMNS,
    METRIC_NAMES,
    bootstrap_distribution,
    build_bootstrap_plans,
    metrics_from_row_weights,
    summarize_distribution,
)
from purchase_propensity.experiments.run_r4_seed_stability import (
    validate_train_validation_manifest,
)
from purchase_propensity.features.contract import (
    load_feature_contract,
)
from purchase_propensity.features.preprocessing import split_model_inputs
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    configure_tracking,
    file_sha256,
    git_metadata,
)

ROOT = project_root()
DEFAULT_CONFIG = ROOT / "configs" / "phase3a_paired_cluster_bootstrap.yaml"
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_MANIFEST = (
    ROOT / "data" / "manifests" / "modeling_v1_train_validation_only.json"
)
DEFAULT_SCORECARD = ROOT / "reports" / "metrics" / "model_scorecard.json"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "phase3a"

OUTPUT_NAMES = (
    "paired_cluster_bootstrap_distribution.csv",
    "paired_cluster_bootstrap_summary.json",
    "paired_cluster_bootstrap_observed.json",
    "paired_cluster_bootstrap_plot.png",
    "paired_cluster_bootstrap_registry.json",
)
PREDICTION_ARTIFACT = "paired_cluster_bootstrap_predictions.parquet"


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
    if config.get("version") != "phase3a-paired-cluster-bootstrap-v1":
        raise ValueError("Unexpected cluster-bootstrap protocol version.")
    if config.get("issue") != 58 or config.get("phase") != "phase-3a":
        raise ValueError("Protocol must remain bound to Phase 3A Issue #58.")
    if config.get("experiment_family") != "paired_cluster_bootstrap":
        raise ValueError("Unexpected experiment family.")
    governance = config.get("governance", {})
    expected_governance = {
        "may_change_final_selection": False,
        "selected_model_remains": "lgbm_r4_stochastic_regularized",
        "selected_seed_remains": 42,
        "test_accessed": False,
        "record_status": "current",
    }
    for name, expected in expected_governance.items():
        if governance.get(name) != expected:
            raise ValueError(f"Governance drift: {name}.")
    data = config.get("data", {})
    if data.get("evaluation_split") != "validation":
        raise ValueError("Only validation may enter Issue #58.")
    if data.get("resampling_unit") != "visitor_id":
        raise ValueError("Bootstrap resampling unit must be visitor_id.")
    if (
        int(data.get("expected_rows", -1)) != 205112
        or int(data.get("expected_positives", -1)) != 403
        or int(data.get("expected_cutoffs", -1)) != 4
    ):
        raise ValueError("Frozen validation counts changed.")
    models = config.get("models", {})
    if models.get("r4") != {
        "model_name": "lgbm_r4_stochastic_regularized",
        "source_run_id": "85a0150d05bf4961a892b1379bdc88b0",
        "selected_seed": 42,
    }:
        raise ValueError("Frozen R4 source identity changed.")
    if models.get("logistic") != {
        "model_name": "logistic_baseline",
        "source_run_id": "44c516593d2c49d398f796a8115d5c1c",
    }:
        raise ValueError("Approved Logistic source identity changed.")
    bootstrap = config.get("bootstrap", {})
    checks = {
        "n_resamples": 2000,
        "seed": 2026,
        "cluster_draws": "original_unique_visitor_count",
        "sampling": "clusters_with_replacement",
        "paired_models": True,
        "retain_all_rows_per_selected_cluster": True,
        "duplicate_cluster_policy": (
            "integer_multiplicity_equivalent_to_unique_occurrences"
        ),
    }
    for name, expected in checks.items():
        if bootstrap.get(name) != expected:
            raise ValueError(f"Bootstrap protocol drift: {name}.")
    interval = bootstrap.get("interval", {})
    if interval != {
        "method": "percentile",
        "confidence_level": 0.95,
        "lower_quantile": 0.025,
        "median_quantile": 0.5,
        "upper_quantile": 0.975,
    }:
        raise ValueError("Frozen percentile interval changed.")
    evaluation = config.get("evaluation", {})
    if evaluation.get("delta_definition") != "r4_minus_logistic":
        raise ValueError("Delta must remain R4 minus Logistic.")
    if float(evaluation.get("top_fraction", -1)) != 0.01:
        raise ValueError("Business capacity must remain top 1%.")
    if evaluation.get("performance_gate") != "none":
        raise ValueError("Issue #58 cannot impose a performance gate.")


def _download_json(client: Any, run_id: str, path: str) -> dict[str, Any]:
    local = client.download_artifacts(run_id, path)
    return json.loads(Path(local).read_text(encoding="utf-8"))


def _download_model(client: Any, run_id: str) -> tuple[Any, str]:
    files = client.list_artifacts(run_id, path="model")
    candidates = [item for item in files if not item.is_dir]
    if len(candidates) != 1:
        raise ValueError(
            f"Run {run_id} must expose exactly one model file; found {len(candidates)}."
        )
    local = Path(client.download_artifacts(run_id, candidates[0].path))
    return joblib.load(local), candidates[0].path


def _top_one(ranking: dict[str, Any]) -> dict[str, Any]:
    rows = [row for row in ranking["fractions"] if float(row["top_fraction"]) == 0.01]
    if len(rows) != 1:
        raise ValueError("Expected exactly one source Top-1% result.")
    return rows[0]


def source_metrics(
    probability: dict[str, Any], ranking: dict[str, Any]
) -> dict[str, float]:
    at_one = _top_one(ranking)
    weekly = [float(row["tie_aware_expected_lift"]) for row in at_one["by_cutoff"]]
    return {
        "average_precision": float(probability["average_precision"]),
        "lift_at_1pct": float(at_one["micro"]["tie_aware_expected_lift"]),
        "log_loss": float(probability["log_loss"]),
        "brier_score": float(probability["brier_score"]),
        "weekly_min_lift_at_1pct": min(weekly),
    }


def load_source(
    client: Any,
    spec: dict[str, Any],
) -> dict[str, Any]:
    run_id = spec["source_run_id"]
    run = client.get_run(run_id)
    tags = run.data.tags
    if tags.get("model_name") != spec["model_name"]:
        raise ValueError(f"Source model-name mismatch for {run_id}.")
    if tags.get("test_accessed") != "false":
        raise ValueError(f"Source run reports test access: {run_id}.")
    if tags.get("git.dirty") != "false":
        raise ValueError(f"Source run came from a dirty tree: {run_id}.")
    model, artifact_path = _download_model(client, run_id)
    probability = _download_json(client, run_id, "evaluation/probability.json")
    ranking = _download_json(client, run_id, "evaluation/ranking.json")
    return {
        "run_id": run_id,
        "model_name": spec["model_name"],
        "git_commit": tags.get("git.commit"),
        "artifact_path": artifact_path,
        "model": model,
        "metrics": source_metrics(probability, ranking),
    }


def positive_scores(model: Any, features: pd.DataFrame) -> np.ndarray:
    classifier = (
        model.named_steps["classifier"] if hasattr(model, "named_steps") else model
    )
    positive = int(np.flatnonzero(classifier.classes_ == 1)[0])
    scores = np.asarray(model.predict_proba(features)[:, positive], dtype="float64")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Frozen model produced invalid probabilities.")
    return scores


def row_identity_sha256(frame: pd.DataFrame) -> str:
    stable = frame[["visitor_id", "cutoff_date", "target"]].copy()
    stable["visitor_id"] = stable["visitor_id"].astype("string")
    stable["cutoff_date"] = pd.to_datetime(stable["cutoff_date"]).astype("int64")
    stable["target"] = stable["target"].astype("int8")
    hashes = pd.util.hash_pandas_object(
        stable,
        index=False,
    ).to_numpy(dtype="uint64")
    return hashlib.sha256(hashes.tobytes()).hexdigest()


def prediction_identity_sha256(frame: pd.DataFrame) -> str:
    stable = frame[
        ["visitor_id", "cutoff_date", "target", "r4_score", "logistic_score"]
    ].copy()
    stable["visitor_id"] = stable["visitor_id"].astype("string")
    stable["cutoff_date"] = pd.to_datetime(stable["cutoff_date"]).astype("int64")
    stable["target"] = stable["target"].astype("int8")
    stable["r4_score"] = stable["r4_score"].astype("float64")
    stable["logistic_score"] = stable["logistic_score"].astype("float64")
    hashes = pd.util.hash_pandas_object(stable, index=False).to_numpy(dtype="uint64")
    return hashlib.sha256(hashes.tobytes()).hexdigest()


def compare_to_source(
    observed: dict[str, dict[str, float]],
    sources: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    tolerance = config["models"]["reproduction_tolerance"]
    absolute = float(tolerance["absolute"])
    relative = float(tolerance["relative"])
    rows = []
    for role in ("r4", "logistic"):
        for metric in METRIC_NAMES:
            actual = float(observed[role][metric])
            expected = float(sources[role]["metrics"][metric])
            difference = actual - expected
            rows.append(
                {
                    "model_role": role,
                    "metric": metric,
                    "source_value": expected,
                    "recomputed_value": actual,
                    "difference": difference,
                    "absolute_difference": abs(difference),
                    "within_tolerance": math.isclose(
                        actual,
                        expected,
                        rel_tol=relative,
                        abs_tol=absolute,
                    ),
                }
            )
    if not all(row["within_tolerance"] for row in rows):
        failed = [row for row in rows if not row["within_tolerance"]]
        raise ValueError(f"Frozen predictions do not reproduce sources: {failed}")
    return rows


def experiment_fingerprint(
    *,
    config_sha256: str,
    contract_sha256: str,
    manifest_sha256: str,
    scorecard_sha256: str,
    r4_run_id: str,
    logistic_run_id: str,
) -> str:
    return _canonical_sha256(
        {
            "protocol": "phase3a-paired-cluster-bootstrap-v1",
            "config_sha256": config_sha256,
            "contract_sha256": contract_sha256,
            "manifest_sha256": manifest_sha256,
            "scorecard_sha256": scorecard_sha256,
            "r4_run_id": r4_run_id,
            "logistic_run_id": logistic_run_id,
            "n_resamples": 2000,
            "bootstrap_seed": 2026,
        }
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def create_plot(
    distribution: pd.DataFrame, summary: list[dict[str, Any]], path: Path
) -> None:
    labels = {
        "average_precision": "Δ Average precision",
        "lift_at_1pct": "Δ Lift@1%",
        "log_loss": "Δ Log loss",
        "brier_score": "Δ Brier score",
        "weekly_min_lift_at_1pct": "Δ Weekly-min Lift@1% (exploratory)",
    }
    fig, axes = plt.subplots(3, 2, figsize=(12, 12), constrained_layout=True)
    for axis, row in zip(axes.flat, summary, strict=False):
        name = row["metric"]
        values = distribution[DELTA_COLUMNS[name]].to_numpy(dtype="float64")
        axis.hist(values, bins=45, color="#3264a8", alpha=0.85)
        axis.axvline(0, color="black", linewidth=1.2, linestyle="--")
        axis.axvline(row["observed_delta"], color="#c43c39", linewidth=1.8)
        axis.axvline(row["percentile_2_5"], color="#555555", linewidth=1)
        axis.axvline(row["percentile_97_5"], color="#555555", linewidth=1)
        axis.set_title(labels[name])
        axis.set_xlabel("R4 − Logistic")
        axis.set_ylabel("Bootstrap replicates")
    axes.flat[-1].axis("off")
    fig.suptitle(
        "Paired visitor-cluster bootstrap — 2,000 validation resamples",
        fontsize=14,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _existing_run(client: Any, experiment_id: str, fingerprint: str) -> Any | None:
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            f"tags.experiment_fingerprint = '{fingerprint}' "
            "AND tags.record_status = 'current'"
        ),
        max_results=20,
    )
    if len(runs) > 1:
        raise ValueError("Duplicate current cluster-bootstrap runs.")
    if not runs:
        return None
    run = runs[0]
    if run.info.status != "FINISHED":
        client.set_tag(run.info.run_id, "record_status", "superseded")
        client.set_tag(run.info.run_id, "selection_eligible", "false")
        return None
    if run.data.tags.get("git.dirty") != "false":
        raise ValueError("Existing bootstrap evidence came from a dirty tree.")
    if run.data.tags.get("test_accessed") != "false":
        raise ValueError("Existing bootstrap evidence reports test access.")
    return run


def _copy_existing_outputs(client: Any, run_id: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_NAMES:
        source = Path(client.download_artifacts(run_id, f"evidence/{name}"))
        shutil.copy2(source, output_dir / name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen Issue #58 paired visitor-cluster bootstrap."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--scorecard", type=Path, default=DEFAULT_SCORECARD)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    validate_protocol(config)
    contract = load_feature_contract(args.contract)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    validate_train_validation_manifest(manifest, contract)
    identities = {
        "config_sha256": file_sha256(args.config),
        "contract_sha256": file_sha256(args.contract),
        "manifest_sha256": file_sha256(args.manifest),
        "scorecard_sha256": file_sha256(args.scorecard),
    }
    expected = {
        "contract_sha256": config["data"]["feature_contract_sha256"],
        "manifest_sha256": config["data"]["manifest_sha256"],
        "scorecard_sha256": config["models"]["source_scorecard_sha256"],
    }
    for name, value in expected.items():
        if identities[name] != value:
            raise ValueError(f"Protocol file identity mismatch: {name}.")
    git = git_metadata()
    if git["git.dirty"] != "false" or git["git.commit"] == "unknown":
        raise RuntimeError(
            "Final Issue #58 evidence requires a committed, clean worktree."
        )

    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
    )
    sources = {
        role: load_source(client, config["models"][role]) for role in ("r4", "logistic")
    }
    fingerprint = experiment_fingerprint(
        **identities,
        r4_run_id=sources["r4"]["run_id"],
        logistic_run_id=sources["logistic"]["run_id"],
    )
    existing = _existing_run(client, experiment_id, fingerprint)
    if existing is not None:
        _copy_existing_outputs(client, existing.info.run_id, args.output_dir)
        print(f"Keeping existing Issue #58 run: {existing.info.run_id}")
        print("test_accessed=false")
        return

    print("Loading complete validation split from the safe manifest ...")
    validation = load_local_split(
        "validation",
        contract,
        columns=contract.download_columns,
        manifest_path=args.manifest,
    )
    inputs = split_model_inputs(
        validation,
        contract,
        expected_split="validation",
    )
    del validation
    gc.collect()
    print("Scoring frozen R4 and Logistic artifacts; no fitting is performed ...")
    started = time.perf_counter()
    r4_score = positive_scores(sources["r4"]["model"], inputs.X)
    logistic_score = positive_scores(sources["logistic"]["model"], inputs.X)
    scoring_seconds = time.perf_counter() - started
    predictions = inputs.metadata[["visitor_id", "cutoff_date"]].copy()
    predictions["target"] = inputs.y.to_numpy(dtype="int8")
    predictions["r4_score"] = r4_score
    predictions["logistic_score"] = logistic_score
    del inputs, r4_score, logistic_score
    gc.collect()

    if len(predictions) != int(config["data"]["expected_rows"]):
        raise ValueError("Validation row count changed.")
    if int(predictions["target"].sum()) != int(config["data"]["expected_positives"]):
        raise ValueError("Validation positive count changed.")
    if predictions["cutoff_date"].nunique() != int(config["data"]["expected_cutoffs"]):
        raise ValueError("Validation cutoff count changed.")

    plans = build_bootstrap_plans(predictions)
    observed = metrics_from_row_weights(
        plans,
        np.ones(len(predictions), dtype="int64"),
    )
    source_comparison = compare_to_source(observed, sources, config)
    visitor_counts = predictions.groupby("visitor_id", sort=False).size()
    observed_payload = {
        "protocol_version": config["version"],
        "issue": 58,
        "evaluation_split": "validation",
        "test_accessed": False,
        "rows": len(predictions),
        "positives": int(predictions["target"].sum()),
        "cutoffs": int(predictions["cutoff_date"].nunique()),
        "unique_visitors": len(visitor_counts),
        "visitors_with_repeated_cutoffs": int((visitor_counts > 1).sum()),
        "maximum_rows_per_visitor": int(visitor_counts.max()),
        "row_identity_sha256": row_identity_sha256(predictions),
        "prediction_identity_sha256": prediction_identity_sha256(predictions),
        "source_runs": {
            role: {key: value for key, value in source.items() if key != "model"}
            for role, source in sources.items()
        },
        "metrics": observed,
        "source_reproduction": source_comparison,
        "all_source_metrics_within_tolerance": all(
            row["within_tolerance"] for row in source_comparison
        ),
        "scoring_seconds": float(scoring_seconds),
    }

    print(
        f"Running {config['bootstrap']['n_resamples']:,} paired "
        "visitor-cluster resamples ..."
    )

    def progress(done: int, total: int) -> None:
        if done == 1 or done % 100 == 0 or done == total:
            print(f"Bootstrap progress: {done:,}/{total:,}")

    bootstrap_started = time.perf_counter()
    distribution = bootstrap_distribution(
        plans,
        n_resamples=int(config["bootstrap"]["n_resamples"]),
        seed=int(config["bootstrap"]["seed"]),
        progress=progress,
    )
    bootstrap_seconds = time.perf_counter() - bootstrap_started
    summary_rows = summarize_distribution(distribution, observed)
    summary_payload = {
        "protocol_version": config["version"],
        "issue": 58,
        "phase": "phase-3a",
        "experiment_family": "paired_cluster_bootstrap",
        "delta_definition": "r4_minus_logistic",
        "resampling_unit": "visitor_id",
        "n_resamples": len(distribution),
        "bootstrap_seed": int(config["bootstrap"]["seed"]),
        "interval_method": "percentile",
        "confidence_level": 0.95,
        "test_accessed": False,
        "may_change_final_selection": False,
        "bootstrap_seconds": float(bootstrap_seconds),
        "metrics": summary_rows,
    }

    with tempfile.TemporaryDirectory() as directory:
        temporary = Path(directory)
        distribution_path = temporary / OUTPUT_NAMES[0]
        summary_path = temporary / OUTPUT_NAMES[1]
        observed_path = temporary / OUTPUT_NAMES[2]
        plot_path = temporary / OUTPUT_NAMES[3]
        registry_path = temporary / OUTPUT_NAMES[4]
        predictions_path = temporary / PREDICTION_ARTIFACT
        distribution.to_csv(distribution_path, index=False)
        _write_json(summary_path, summary_payload)
        _write_json(observed_path, observed_payload)
        create_plot(distribution, summary_rows, plot_path)
        predictions.to_parquet(predictions_path, index=False, compression="zstd")

        tags = {
            "project": "purchase-propensity-ml",
            "phase": "phase-3a",
            "issue": "58",
            "run_stage": "robustness_audit",
            "experiment_family": "paired_cluster_bootstrap",
            "model_name": "r4_vs_logistic_paired_cluster_bootstrap",
            "protocol_version": config["version"],
            "evaluation_split": "validation",
            "resampling_unit": "visitor_id",
            "test_accessed": "false",
            "selection_eligible": "false",
            "may_change_final_selection": "false",
            "record_status": "current",
            "r4_source_run_id": sources["r4"]["run_id"],
            "logistic_source_run_id": sources["logistic"]["run_id"],
            "experiment_fingerprint": fingerprint,
            "data_manifest_sha256": identities["manifest_sha256"],
            **git,
        }
        parameters = {
            "n_resamples": int(config["bootstrap"]["n_resamples"]),
            "bootstrap_seed": int(config["bootstrap"]["seed"]),
            "interval_method": "percentile",
            "confidence_level": 0.95,
            "delta_definition": "r4_minus_logistic",
            "top_fraction": 0.01,
            "config_sha256": identities["config_sha256"],
            "contract_sha256": identities["contract_sha256"],
            "manifest_sha256": identities["manifest_sha256"],
            "scorecard_sha256": identities["scorecard_sha256"],
            "prediction_identity_sha256": observed_payload[
                "prediction_identity_sha256"
            ],
        }
        run_metrics = {
            "validation_rows": float(len(predictions)),
            "validation_positives": float(predictions["target"].sum()),
            "unique_visitors": float(len(visitor_counts)),
            "n_resamples": float(len(distribution)),
            "bootstrap_seconds": float(bootstrap_seconds),
        }
        for row in summary_rows:
            label = row["metric"]
            run_metrics[f"observed_delta_{label}"] = row["observed_delta"]
            run_metrics[f"percentile_2_5_{label}"] = row["percentile_2_5"]
            run_metrics[f"median_{label}"] = row["median"]
            run_metrics[f"percentile_97_5_{label}"] = row["percentile_97_5"]
            run_metrics[f"fraction_delta_gt_zero_{label}"] = row[
                "fraction_delta_gt_zero"
            ]

        with mlflow.start_run(
            run_name="paired_visitor_cluster_bootstrap", tags=tags
        ) as run:
            mlflow.log_params(parameters)
            mlflow.log_metrics(run_metrics)
            for path in [
                distribution_path,
                summary_path,
                observed_path,
                plot_path,
                predictions_path,
            ]:
                mlflow.log_artifact(str(path), artifact_path="evidence")
            for path in [
                args.config,
                args.contract,
                args.manifest,
                args.scorecard,
            ]:
                mlflow.log_artifact(str(path), artifact_path="protocol")
            registry = {
                "created_at_utc": datetime.now(UTC).isoformat(),
                "issue": 58,
                "phase": "phase-3a",
                "experiment": args.experiment,
                "experiment_family": "paired_cluster_bootstrap",
                "protocol_version": config["version"],
                "run_id": run.info.run_id,
                "experiment_fingerprint": fingerprint,
                "git": git,
                "r4_source_run_id": sources["r4"]["run_id"],
                "logistic_source_run_id": sources["logistic"]["run_id"],
                "prediction_identity_sha256": observed_payload[
                    "prediction_identity_sha256"
                ],
                "test_accessed": False,
                "record_status": "current",
            }
            _write_json(registry_path, registry)
            mlflow.log_artifact(str(registry_path), artifact_path="evidence")
            run_id = run.info.run_id

        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name in OUTPUT_NAMES:
            shutil.copy2(temporary / name, args.output_dir / name)

    print("Issue #58 paired visitor-cluster bootstrap completed.")
    print(f"MLflow run: {run_id}")
    print(f"Results: {args.output_dir / OUTPUT_NAMES[1]}")
    print("No model was fit or selected.")
    print("test_accessed=false")


if __name__ == "__main__":
    main()
