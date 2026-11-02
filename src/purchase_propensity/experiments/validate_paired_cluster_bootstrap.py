from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from purchase_propensity.experiments.cluster_bootstrap import (
    DELTA_COLUMNS,
    METRIC_NAMES,
    build_bootstrap_plans,
    cluster_multiplicities,
    metrics_from_row_weights,
    multiplicity_sha256,
    summarize_distribution,
)
from purchase_propensity.experiments.run_paired_cluster_bootstrap import (
    DEFAULT_CONFIG,
    DEFAULT_CONTRACT,
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SCORECARD,
    OUTPUT_NAMES,
    PREDICTION_ARTIFACT,
    compare_to_source,
    experiment_fingerprint,
    load_source,
    load_yaml,
    prediction_identity_sha256,
    row_identity_sha256,
    validate_protocol,
)
from purchase_propensity.experiments.run_r4_seed_stability import (
    validate_train_validation_manifest,
)
from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    configure_tracking,
    file_sha256,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _close(actual: float, expected: float, message: str) -> None:
    require(
        math.isclose(
            float(actual),
            float(expected),
            rel_tol=1e-11,
            abs_tol=1e-13,
        ),
        message,
    )


def validate_distribution(
    distribution: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    n_resamples: int,
    seed: int,
) -> None:
    require(len(distribution) == n_resamples, "Distribution row count mismatch.")
    require(
        distribution["replicate"].tolist() == list(range(n_resamples)),
        "Replicate IDs are not complete and ordered.",
    )
    require(
        not distribution.duplicated("replicate").any(),
        "Duplicate bootstrap replicate.",
    )
    for name in METRIC_NAMES:
        for column in (
            f"r4_{name}",
            f"logistic_{name}",
            DELTA_COLUMNS[name],
        ):
            require(column in distribution, f"Missing distribution column: {column}.")
            require(
                np.isfinite(distribution[column].to_numpy(dtype="float64")).all(),
                f"Non-finite values in {column}.",
            )
        expected_delta = distribution[f"r4_{name}"] - distribution[f"logistic_{name}"]
        require(
            np.allclose(
                distribution[DELTA_COLUMNS[name]],
                expected_delta,
                rtol=1e-12,
                atol=1e-14,
            ),
            f"Unpaired or incorrect delta: {name}.",
        )

    plans = build_bootstrap_plans(predictions)
    cluster_count = len(plans.visitor_ids)
    require(
        distribution["sampled_cluster_draws"].eq(cluster_count).all(),
        "A replicate did not draw the original number of visitor clusters.",
    )
    require(
        distribution["represented_cutoffs"].eq(len(plans.cutoffs)).all(),
        "A replicate lost a validation cutoff.",
    )
    rng = np.random.default_rng(seed)
    for row in distribution.itertuples(index=False):
        multiplicities = cluster_multiplicities(rng, cluster_count)
        require(
            row.sample_sha256 == multiplicity_sha256(multiplicities),
            f"Cluster sample replay hash mismatch at replicate {row.replicate}.",
        )
        require(
            int(row.unique_clusters_selected) == int(np.count_nonzero(multiplicities)),
            f"Unique-cluster count mismatch at replicate {row.replicate}.",
        )
        require(
            int(row.expanded_rows)
            == int(np.dot(multiplicities, plans.cluster_row_counts)),
            f"Expanded-row count mismatch at replicate {row.replicate}.",
        )
        require(
            int(row.expanded_positives)
            == int(np.dot(multiplicities, plans.cluster_positive_counts)),
            f"Expanded-positive count mismatch at replicate {row.replicate}.",
        )


def validate_summary(
    payload: dict[str, Any],
    distribution: pd.DataFrame,
    observed: dict[str, dict[str, float]],
) -> None:
    require(payload["n_resamples"] == 2000, "Summary resample count mismatch.")
    require(payload["bootstrap_seed"] == 2026, "Summary seed mismatch.")
    require(payload["interval_method"] == "percentile", "Wrong interval method.")
    require(payload["confidence_level"] == 0.95, "Wrong confidence level.")
    require(payload["test_accessed"] is False, "Summary reports test access.")
    require(
        payload["may_change_final_selection"] is False,
        "Summary reopens model selection.",
    )
    expected = summarize_distribution(distribution, observed)
    actual = {row["metric"]: row for row in payload["metrics"]}
    require(set(actual) == set(METRIC_NAMES), "Summary metric set mismatch.")
    for expected_row in expected:
        row = actual[expected_row["metric"]]
        require(row.keys() == expected_row.keys(), "Summary schema mismatch.")
        for name, value in expected_row.items():
            if isinstance(value, float):
                _close(row[name], value, f"Summary mismatch: {row['metric']} {name}.")
            else:
                require(
                    row[name] == value,
                    f"Summary mismatch: {row['metric']} {name}.",
                )


def validate_mlflow(
    client: Any,
    experiment_id: str,
    registry: dict[str, Any],
    config: dict[str, Any],
    identities: dict[str, str],
    output_dir: Path,
) -> pd.DataFrame:
    run_id = registry["run_id"]
    run = client.get_run(run_id)
    require(run.info.status == "FINISHED", "Bootstrap MLflow run is not FINISHED.")
    expected_tags = {
        "phase": "phase-3a",
        "issue": "58",
        "experiment_family": "paired_cluster_bootstrap",
        "model_name": "r4_vs_logistic_paired_cluster_bootstrap",
        "protocol_version": config["version"],
        "evaluation_split": "validation",
        "resampling_unit": "visitor_id",
        "test_accessed": "false",
        "selection_eligible": "false",
        "may_change_final_selection": "false",
        "record_status": "current",
        "git.dirty": "false",
        "r4_source_run_id": config["models"]["r4"]["source_run_id"],
        "logistic_source_run_id": config["models"]["logistic"]["source_run_id"],
        "experiment_fingerprint": registry["experiment_fingerprint"],
        "data_manifest_sha256": identities["manifest_sha256"],
    }
    for name, expected in expected_tags.items():
        require(run.data.tags.get(name) == expected, f"MLflow tag mismatch: {name}.")
    require(bool(run.data.tags.get("git.commit")), "MLflow Git commit missing.")
    require(
        run.data.params.get("n_resamples") == "2000",
        "MLflow resample count mismatch.",
    )
    require(
        run.data.params.get("bootstrap_seed") == "2026",
        "MLflow bootstrap seed mismatch.",
    )
    require(
        run.data.params.get("delta_definition") == "r4_minus_logistic",
        "MLflow delta definition mismatch.",
    )
    current = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            f"tags.experiment_fingerprint = '{registry['experiment_fingerprint']}' "
            "AND tags.record_status = 'current'"
        ),
        max_results=20,
    )
    require(len(current) == 1, "Exactly one current bootstrap run is required.")
    require(current[0].info.run_id == run_id, "Current run ID mismatch.")

    artifacts = {item.path for item in client.list_artifacts(run_id, "evidence")}
    required = {f"evidence/{name}" for name in OUTPUT_NAMES} | {
        f"evidence/{PREDICTION_ARTIFACT}"
    }
    require(required <= artifacts, "MLflow evidence artifacts are incomplete.")
    for name in OUTPUT_NAMES:
        downloaded = Path(client.download_artifacts(run_id, f"evidence/{name}"))
        require(
            file_sha256(downloaded) == file_sha256(output_dir / name),
            f"Local and MLflow evidence differ: {name}.",
        )
    prediction_path = Path(
        client.download_artifacts(run_id, f"evidence/{PREDICTION_ARTIFACT}")
    )
    predictions = pd.read_parquet(prediction_path)
    require(
        registry["prediction_identity_sha256"]
        == prediction_identity_sha256(predictions),
        "MLflow prediction-snapshot identity mismatch.",
    )
    return predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate Phase 3A Issue #58 cluster-bootstrap evidence."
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
    manifest = _read_json(args.manifest)
    validate_train_validation_manifest(manifest, contract)
    identities = {
        "config_sha256": file_sha256(args.config),
        "contract_sha256": file_sha256(args.contract),
        "manifest_sha256": file_sha256(args.manifest),
        "scorecard_sha256": file_sha256(args.scorecard),
    }
    require(
        identities["contract_sha256"] == config["data"]["feature_contract_sha256"],
        "Feature-contract identity mismatch.",
    )
    require(
        identities["manifest_sha256"] == config["data"]["manifest_sha256"],
        "Manifest identity mismatch.",
    )
    require(
        identities["scorecard_sha256"] == config["models"]["source_scorecard_sha256"],
        "Source-scorecard identity mismatch.",
    )

    registry = _read_json(args.output_dir / OUTPUT_NAMES[4])
    require(registry["issue"] == 58, "Registry issue mismatch.")
    require(registry["test_accessed"] is False, "Registry reports test access.")
    require(registry["record_status"] == "current", "Registry is not current.")
    require(registry["git"]["git.dirty"] == "false", "Dirty evidence registry.")
    expected_fingerprint = experiment_fingerprint(
        **identities,
        r4_run_id=config["models"]["r4"]["source_run_id"],
        logistic_run_id=config["models"]["logistic"]["source_run_id"],
    )
    require(
        registry["experiment_fingerprint"] == expected_fingerprint,
        "Experiment fingerprint mismatch.",
    )

    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
    )
    predictions = validate_mlflow(
        client,
        experiment_id,
        registry,
        config,
        identities,
        args.output_dir,
    )
    require(len(predictions) == 205112, "Prediction row count mismatch.")
    require(int(predictions["target"].sum()) == 403, "Positive count mismatch.")
    require(
        predictions["cutoff_date"].nunique() == 4,
        "Prediction cutoff count mismatch.",
    )
    require(
        not predictions.duplicated(["visitor_id", "cutoff_date"]).any(),
        "Prediction keys are not unique.",
    )

    observed_payload = _read_json(args.output_dir / OUTPUT_NAMES[2])
    require(
        observed_payload["test_accessed"] is False,
        "Observed evidence reports test access.",
    )
    require(
        observed_payload["row_identity_sha256"] == row_identity_sha256(predictions),
        "Observed row identity mismatch.",
    )
    require(
        observed_payload["prediction_identity_sha256"]
        == prediction_identity_sha256(predictions),
        "Observed prediction identity mismatch.",
    )
    plans = build_bootstrap_plans(predictions)
    observed = metrics_from_row_weights(
        plans,
        np.ones(len(predictions), dtype="int64"),
    )
    for role in ("r4", "logistic", "delta"):
        for metric in METRIC_NAMES:
            _close(
                observed_payload["metrics"][role][metric],
                observed[role][metric],
                f"Observed metric mismatch: {role} {metric}.",
            )
    sources = {
        role: load_source(client, config["models"][role]) for role in ("r4", "logistic")
    }
    expected_comparison = compare_to_source(observed, sources, config)
    require(
        observed_payload["source_reproduction"] == expected_comparison,
        "Source-reproduction evidence mismatch.",
    )
    require(
        observed_payload["all_source_metrics_within_tolerance"] is True,
        "Frozen predictions did not reproduce source metrics.",
    )

    distribution = pd.read_csv(args.output_dir / OUTPUT_NAMES[0])
    validate_distribution(
        distribution,
        predictions,
        n_resamples=2000,
        seed=2026,
    )
    summary = _read_json(args.output_dir / OUTPUT_NAMES[1])
    validate_summary(summary, distribution, observed)
    require(
        (args.output_dir / OUTPUT_NAMES[3]).stat().st_size > 0,
        "Bootstrap plot is empty.",
    )
    require("winner" not in summary, "Bootstrap selected a winner.")
    require("best_model" not in summary, "Bootstrap selected a model.")

    print("Issue #58 process acceptance passed.")
    print("Exactly 2,000 paired visitor-cluster replicates were retained.")
    print("Cluster draws and sample hashes reproduced from bootstrap seed 2026.")
    print("R4 and Logistic used the same row multiplicities in every replicate.")
    print("No confidence-interval direction was required for acceptance.")
    print("No model was fit or selected.")
    print("test_accessed=false")


if __name__ == "__main__":
    main()
