from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from purchase_propensity.experiments.run_paired_cluster_bootstrap import (
    prediction_identity_sha256,
)
from purchase_propensity.experiments.run_r4_seed_stability import (
    validate_train_validation_manifest,
)
from purchase_propensity.experiments.run_validation_slice_audit import (
    ASSIGNMENT_ARTIFACT,
    DEFAULT_CONFIG,
    DEFAULT_CONTRACT,
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SOURCE_OBSERVED,
    DEFAULT_SOURCE_REGISTRY,
    OUTPUT_NAMES,
    experiment_fingerprint,
    identity_files,
    load_frozen_predictions,
    load_yaml,
    pooled_source_reproduction,
    validate_identities,
    validate_protocol,
)
from purchase_propensity.experiments.validation_slices import (
    FAMILY_ORDER,
    METRIC_NAMES,
    SLICE_ORDER,
    assign_predefined_slices,
    assignment_identity_sha256,
    build_slice_differences,
    build_slice_scorecard,
    validate_slice_partitions,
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


def _assert_frames_equal(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    label: str,
) -> None:
    actual = actual.copy()
    expected = expected.copy()
    # CSV has no distinct representation for an empty string versus a missing
    # field. pandas therefore reads the empty cutoff list for a zero-row slice
    # as NaN. Normalize only this display column before comparing the complete
    # recomputed scorecard; metric nulls and undefined reasons remain untouched.
    if "cutoff_dates" in actual and "cutoff_dates" in expected:
        actual["cutoff_dates"] = actual["cutoff_dates"].fillna("")
        expected["cutoff_dates"] = expected["cutoff_dates"].fillna("")
    try:
        pd.testing.assert_frame_equal(
            actual.reset_index(drop=True),
            expected.reset_index(drop=True),
            check_dtype=False,
            check_exact=False,
            rtol=1e-11,
            atol=1e-13,
        )
    except AssertionError as error:
        raise ValueError(
            f"{label} does not recompute from assignments: {error}"
        ) from error


def validate_scorecard(
    scorecard: pd.DataFrame,
    differences: pd.DataFrame,
    assignments: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    expected_scorecard = build_slice_scorecard(
        assignments,
        model_specs=config["source_predictions"]["models"],
        minimum_positives=30,
        top_fraction=0.01,
    )
    expected_differences = build_slice_differences(expected_scorecard)
    require(len(scorecard) == 18, "Scorecard must contain 18 model-slice rows.")
    require(len(differences) == 9, "Differences must contain nine slice rows.")
    _assert_frames_equal(scorecard, expected_scorecard, label="Scorecard")
    _assert_frames_equal(differences, expected_differences, label="Differences")

    for row in scorecard.itertuples(index=False):
        expected_support = (
            "insufficient_positive_support"
            if int(row.positives) < 30
            else "sufficient_positive_support"
        )
        require(
            row.support_status == expected_support,
            "Positive-support flag mismatch.",
        )
        require(
            bool(row.strong_conclusion_permitted) == (int(row.positives) >= 30),
            "Strong-conclusion flag mismatch.",
        )
        for metric in METRIC_NAMES:
            value = getattr(row, metric)
            reason = getattr(row, f"{metric}_undefined_reason")
            if pd.isna(value):
                require(
                    isinstance(reason, str) and bool(reason),
                    f"Undefined {metric} lacks a reason.",
                )
            else:
                require(pd.isna(reason), f"Defined {metric} has an undefined reason.")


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
    require(run.info.status == "FINISHED", "Slice-audit MLflow run is not FINISHED.")
    expected_tags = {
        "phase": "phase-3a",
        "issue": "59",
        "experiment_family": "validation_slice_audit",
        "model_name": "frozen_r4_vs_logistic_validation_slices",
        "protocol_version": config["version"],
        "evaluation_split": "validation",
        "ranking_scope": "within_slice_within_cutoff",
        "test_accessed": "false",
        "selection_eligible": "false",
        "may_change_final_selection": "false",
        "record_status": "current",
        "git.dirty": "false",
        "source_prediction_run_id": config["source_predictions"]["run_id"],
        "r4_source_run_id": config["source_predictions"]["models"]["r4"][
            "source_run_id"
        ],
        "logistic_source_run_id": config["source_predictions"]["models"]["logistic"][
            "source_run_id"
        ],
        "experiment_fingerprint": registry["experiment_fingerprint"],
        "data_manifest_sha256": identities["manifest_sha256"],
    }
    for name, expected in expected_tags.items():
        require(run.data.tags.get(name) == expected, f"MLflow tag mismatch: {name}.")
    require(bool(run.data.tags.get("git.commit")), "MLflow Git commit missing.")

    expected_params = {
        "slice_family_count": "3",
        "slice_count": "9",
        "minimum_positives": "30",
        "top_fraction": "0.01",
        "ranking_scope": "within_slice_within_cutoff",
        "delta_definition": "r4_minus_logistic",
        "config_sha256": identities["config_sha256"],
        "contract_sha256": identities["contract_sha256"],
        "manifest_sha256": identities["manifest_sha256"],
        "source_registry_sha256": identities["source_registry_sha256"],
        "source_observed_sha256": identities["source_observed_sha256"],
        "source_prediction_identity_sha256": config["source_predictions"][
            "prediction_identity_sha256"
        ],
        "assignment_identity_sha256": registry["assignment_identity_sha256"],
    }
    for name, expected in expected_params.items():
        require(
            run.data.params.get(name) == expected, f"MLflow param mismatch: {name}."
        )

    current = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            f"tags.experiment_fingerprint = '{registry['experiment_fingerprint']}' "
            "AND tags.record_status = 'current'"
        ),
        max_results=20,
    )
    require(len(current) == 1, "Exactly one current slice-audit run is required.")
    require(current[0].info.run_id == run_id, "Current slice-audit run ID mismatch.")

    artifacts = {item.path for item in client.list_artifacts(run_id, "evidence")}
    required_artifacts = {f"evidence/{name}" for name in OUTPUT_NAMES} | {
        f"evidence/{ASSIGNMENT_ARTIFACT}"
    }
    require(
        required_artifacts <= artifacts, "MLflow evidence artifacts are incomplete."
    )
    for name in OUTPUT_NAMES:
        downloaded = Path(client.download_artifacts(run_id, f"evidence/{name}"))
        require(
            file_sha256(downloaded) == file_sha256(output_dir / name),
            f"Local and MLflow evidence differ: {name}.",
        )
    assignment_path = Path(
        client.download_artifacts(run_id, f"evidence/{ASSIGNMENT_ARTIFACT}")
    )
    return pd.read_parquet(assignment_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate Phase 3A Issue #59 validation-slice evidence."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--source-registry", type=Path, default=DEFAULT_SOURCE_REGISTRY)
    parser.add_argument("--source-observed", type=Path, default=DEFAULT_SOURCE_OBSERVED)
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
    identities = identity_files(
        config=args.config,
        contract=args.contract,
        manifest=args.manifest,
        source_registry=args.source_registry,
        source_observed=args.source_observed,
    )
    validate_identities(config, identities)

    registry = _read_json(args.output_dir / OUTPUT_NAMES[5])
    require(registry["issue"] == 59, "Registry issue mismatch.")
    require(registry["test_accessed"] is False, "Registry reports test access.")
    require(registry["record_status"] == "current", "Registry is not current.")
    require(registry["git"]["git.dirty"] == "false", "Dirty evidence registry.")
    expected_fingerprint = experiment_fingerprint(
        identities,
        prediction_run_id=config["source_predictions"]["run_id"],
        prediction_identity=config["source_predictions"]["prediction_identity_sha256"],
    )
    require(
        registry["experiment_fingerprint"] == expected_fingerprint,
        "Experiment fingerprint mismatch.",
    )

    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
    )
    assignments = validate_mlflow(
        client,
        experiment_id,
        registry,
        config,
        identities,
        args.output_dir,
    )
    require(len(assignments) == 205112, "Assignment row count mismatch.")
    require(
        int(assignments["target"].sum()) == 403, "Assignment positive count mismatch."
    )
    require(
        assignments["cutoff_date"].nunique() == 4, "Assignment cutoff count mismatch."
    )
    require(
        not assignments.duplicated(["visitor_id", "cutoff_date"]).any(),
        "Assignment keys are not unique.",
    )
    require(
        registry["assignment_identity_sha256"]
        == assignment_identity_sha256(assignments),
        "Assignment identity mismatch.",
    )
    require(
        prediction_identity_sha256(
            assignments[
                [
                    "visitor_id",
                    "cutoff_date",
                    "target",
                    "r4_score",
                    "logistic_score",
                ]
            ]
        )
        == config["source_predictions"]["prediction_identity_sha256"],
        "Assignments do not contain the frozen prediction snapshot.",
    )

    recomputed_assignments = assign_predefined_slices(assignments)
    validate_slice_partitions(recomputed_assignments, expected_rows=len(assignments))
    for family in FAMILY_ORDER:
        require(
            assignments[family]
            .astype("string")
            .equals(recomputed_assignments[family].astype("string")),
            f"Stored slice assignment drift: {family}.",
        )
        require(
            set(assignments[family].unique()) <= set(SLICE_ORDER[family]),
            f"An undeclared group appears in {family}.",
        )

    scorecard = pd.read_csv(args.output_dir / OUTPUT_NAMES[0])
    differences = pd.read_csv(args.output_dir / OUTPUT_NAMES[2])
    validate_scorecard(scorecard, differences, assignments, config)

    scorecard_json = _read_json(args.output_dir / OUTPUT_NAMES[1])
    require(
        scorecard_json["protocol_version"] == config["version"],
        "Scorecard JSON protocol mismatch.",
    )
    require(len(scorecard_json["records"]) == 18, "Scorecard JSON row count mismatch.")

    summary = _read_json(args.output_dir / OUTPUT_NAMES[3])
    require(summary["test_accessed"] is False, "Summary reports test access.")
    require(
        summary["may_change_final_selection"] is False, "Summary reopens selection."
    )
    require(summary["performance_gate"] == "none", "Summary adds a performance gate.")
    require(summary["rows"] == 205112, "Summary row count mismatch.")
    require(summary["positives"] == 403, "Summary positive count mismatch.")
    require(summary["slice_family_count"] == 3, "Summary family count mismatch.")
    require(summary["slice_count"] == 9, "Summary slice count mismatch.")
    require(summary["model_slice_rows"] == 18, "Summary scorecard count mismatch.")
    require(
        summary["assignment_identity_sha256"] == registry["assignment_identity_sha256"],
        "Summary assignment identity mismatch.",
    )
    for coverage in summary["coverage"]:
        require(coverage["rows_accounted"] == 205112, "A family lost validation rows.")
        require(coverage["positives_accounted"] == 403, "A family lost positives.")
        require(coverage["all_rows_accounted_once"] is True, "Family partition failed.")

    source_observed = _read_json(args.source_observed)
    reproduction = pooled_source_reproduction(assignments, config, source_observed)
    require(
        all(row["within_tolerance"] for row in reproduction),
        "Frozen pooled metrics do not reproduce.",
    )
    require(
        summary["all_source_metrics_within_tolerance"] is True,
        "Summary reports failed source reproduction.",
    )
    frozen_predictions = load_frozen_predictions(client, config)
    require(
        prediction_identity_sha256(frozen_predictions)
        == config["source_predictions"]["prediction_identity_sha256"],
        "Prediction-source replay identity mismatch.",
    )

    plot_path = args.output_dir / OUTPUT_NAMES[4]
    require(plot_path.stat().st_size > 0, "Slice plot is empty.")
    require(
        plot_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", "Slice plot is not PNG."
    )

    runner_source = Path(__file__).with_name("run_validation_slice_audit.py")
    require(
        ".fit(" not in runner_source.read_text(encoding="utf-8"),
        "Runner contains a fit call.",
    )

    low_support_count = int(
        differences["support_status"].eq("insufficient_positive_support").sum()
    )
    require(
        summary["insufficient_positive_support_count"] == low_support_count,
        "Low-support summary count mismatch.",
    )

    print("Issue #59 process acceptance passed.")
    print("All 205,112 validation rows belong to exactly one group per family.")
    print("All nine predefined slices and all 18 model-slice rows were retained.")
    print("R4 and Logistic used identical rows within every slice.")
    print("Undefined metrics retain explicit reasons; low-support slices are flagged.")
    print("No performance-direction or cross-slice-equality gate was applied.")
    print("No model was fit, tuned, calibrated, or selected.")
    print("test_accessed=false")


if __name__ == "__main__":
    main()
