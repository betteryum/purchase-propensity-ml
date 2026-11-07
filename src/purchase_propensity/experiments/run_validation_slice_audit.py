from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import mlflow
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from purchase_propensity.data.local_snapshot import load_local_split
from purchase_propensity.experiments.run_paired_cluster_bootstrap import (
    prediction_identity_sha256,
)
from purchase_propensity.experiments.run_r4_seed_stability import (
    validate_train_validation_manifest,
)
from purchase_propensity.experiments.validation_slices import (
    FAMILY_ORDER,
    METRIC_NAMES,
    SLICE_ORDER,
    SLICE_SOURCE_COLUMNS,
    assign_predefined_slices,
    assignment_identity_sha256,
    build_slice_differences,
    build_slice_scorecard,
    canonical_sha256,
    evaluate_slice_model,
    validate_slice_partitions,
)
from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    configure_tracking,
    file_sha256,
    git_metadata,
)

ROOT = project_root()
DEFAULT_CONFIG = ROOT / "configs" / "phase3a_validation_slices.yaml"
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_MANIFEST = (
    ROOT / "data" / "manifests" / "modeling_v1_train_validation_only.json"
)
DEFAULT_SOURCE_REGISTRY = (
    ROOT / "reports" / "phase3a" / "paired_cluster_bootstrap_registry.json"
)
DEFAULT_SOURCE_OBSERVED = (
    ROOT / "reports" / "phase3a" / "paired_cluster_bootstrap_observed.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "phase3a"

OUTPUT_NAMES = (
    "validation_slice_scorecard.csv",
    "validation_slice_scorecard.json",
    "validation_slice_differences.csv",
    "validation_slice_summary.json",
    "validation_slice_plot.png",
    "validation_slice_registry.json",
)
ASSIGNMENT_ARTIFACT = "validation_slice_assignments.parquet"


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(
            _json_ready(payload),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def validate_protocol(config: dict[str, Any]) -> None:
    if config.get("version") != "phase3a-validation-slices-v1":
        raise ValueError("Unexpected validation-slice protocol version.")
    if config.get("issue") != 59 or config.get("phase") != "phase-3a":
        raise ValueError("Protocol must remain bound to Phase 3A Issue #59.")
    if config.get("experiment_family") != "validation_slice_audit":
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
        raise ValueError("Only validation may enter Issue #59.")
    if data.get("join_keys") != ["visitor_id", "cutoff_date"]:
        raise ValueError("Frozen prediction join keys changed.")
    if tuple(data.get("slice_features", ())) != SLICE_SOURCE_COLUMNS:
        raise ValueError("Frozen slice-feature set changed.")
    expected_data_identities = {
        "manifest": "data/manifests/modeling_v1_train_validation_only.json",
        "manifest_sha256": (
            "6639175eb5830a057abbf2cda566d81234d61288a844bbe731073306e665fc57"
        ),
        "feature_contract": "configs/feature_contract.yaml",
        "feature_contract_sha256": (
            "38d89fb1f12e7a3cc9e178913ff870bb157707c4633ebda1ccf403ce3dcf8783"
        ),
    }
    for name, expected in expected_data_identities.items():
        if data.get(name) != expected:
            raise ValueError(f"Frozen data identity changed: {name}.")
    counts = (
        int(data.get("expected_rows", -1)),
        int(data.get("expected_positives", -1)),
        int(data.get("expected_cutoffs", -1)),
    )
    if counts != (205112, 403, 4):
        raise ValueError("Frozen validation counts changed.")

    source = config.get("source_predictions", {})
    expected_source = {
        "run_id": "709af8f5af1d44b299f064cfa3a88803",
        "artifact_path": "evidence/paired_cluster_bootstrap_predictions.parquet",
        "protocol_version": "phase3a-paired-cluster-bootstrap-v1",
        "experiment_family": "paired_cluster_bootstrap",
        "prediction_identity_sha256": (
            "11f1d7796ff85975491cb56d5ea8103ed35bf62e63e62ecac9f5dba2a2821e42"
        ),
        "source_registry": ("reports/phase3a/paired_cluster_bootstrap_registry.json"),
        "source_registry_sha256": (
            "010cdbe23cebb01ccd754132aea08028f53854a4c45e97261bc1095055fdeb47"
        ),
        "source_observed": ("reports/phase3a/paired_cluster_bootstrap_observed.json"),
        "source_observed_sha256": (
            "f405ef7f0ee76ea622f9f9454c77add7d2a5bd94730e8a0262acfa15e583e780"
        ),
    }
    for name, expected in expected_source.items():
        if source.get(name) != expected:
            raise ValueError(f"Frozen prediction-source drift: {name}.")
    expected_models = {
        "r4": {
            "model_name": "lgbm_r4_stochastic_regularized",
            "source_run_id": "85a0150d05bf4961a892b1379bdc88b0",
            "score_column": "r4_score",
        },
        "logistic": {
            "model_name": "logistic_baseline",
            "source_run_id": "44c516593d2c49d398f796a8115d5c1c",
            "score_column": "logistic_score",
        },
    }
    if source.get("models") != expected_models:
        raise ValueError("Frozen model identities changed.")

    families = config.get("slices", {}).get("families", {})
    expected_families = {
        "purchase_history": {
            "source_column": "prior_purchase_sessions_30d",
            "groups": list(SLICE_ORDER["purchase_history"]),
            "rule": "zero_vs_strictly_positive",
        },
        "last_device_category": {
            "source_column": "last_device_category",
            "groups": list(SLICE_ORDER["last_device_category"]),
            "rule": "lowercase_trim_then_exact_known_else_unknown_other",
        },
        "activity_30d": {
            "source_column": "sessions_30d",
            "groups": list(SLICE_ORDER["activity_30d"]),
            "rule": "one_vs_two_to_three_vs_four_or_more",
        },
    }
    if families != expected_families:
        raise ValueError("Frozen slice-family definitions changed.")
    slice_policy = config.get("slices", {})
    if slice_policy.get("unknown_device_policy") != "retain_in_unknown_other":
        raise ValueError("Unknown-device policy changed.")
    if slice_policy.get("missing_numeric_policy") != "fail_closed":
        raise ValueError("Missing numeric policy changed.")
    if slice_policy.get("invalid_numeric_policy") != "fail_closed":
        raise ValueError("Invalid numeric policy changed.")
    if slice_policy.get("partition_requirement") != "exactly_one_group_per_family":
        raise ValueError("Partition requirement changed.")

    evaluation = config.get("evaluation", {})
    if float(evaluation.get("top_fraction", -1)) != 0.01:
        raise ValueError("Business capacity must remain top 1%.")
    if evaluation.get("ranking_scope") != "within_slice_within_cutoff":
        raise ValueError("Frozen ranking scope changed.")
    if evaluation.get("reported_top_k_metrics") != "tie_aware_expected":
        raise ValueError("Tie-aware metric policy changed.")
    if evaluation.get("top_k_policy") != "ceil_rows_times_fraction_minimum_one":
        raise ValueError("Top-k selection rule changed.")
    if evaluation.get("delta_definition") != "r4_minus_logistic":
        raise ValueError("Delta must remain R4 minus Logistic.")
    if tuple(evaluation.get("required_metrics", ())) != METRIC_NAMES:
        raise ValueError("Required metric set changed.")
    if evaluation.get("undefined_metric_policy") != "preserve_null_with_reason":
        raise ValueError("Undefined-metric policy changed.")
    if evaluation.get("performance_gate") != "none":
        raise ValueError("Issue #59 cannot impose a performance gate.")

    support = config.get("support", {})
    if int(support.get("minimum_positives_for_strong_conclusion", -1)) != 30:
        raise ValueError("Positive-support threshold changed.")
    if support.get("insufficient_label") != "insufficient_positive_support":
        raise ValueError("Low-support label changed.")
    if support.get("sufficient_label") != "sufficient_positive_support":
        raise ValueError("Sufficient-support label changed.")
    if support.get("low_support_strong_conclusion_forbidden") is not True:
        raise ValueError("Low-support interpretation rule changed.")


def identity_files(
    *,
    config: Path,
    contract: Path,
    manifest: Path,
    source_registry: Path,
    source_observed: Path,
) -> dict[str, str]:
    return {
        "config_sha256": file_sha256(config),
        "contract_sha256": file_sha256(contract),
        "manifest_sha256": file_sha256(manifest),
        "source_registry_sha256": file_sha256(source_registry),
        "source_observed_sha256": file_sha256(source_observed),
    }


def validate_identities(config: dict[str, Any], identities: dict[str, str]) -> None:
    expected = {
        "contract_sha256": config["data"]["feature_contract_sha256"],
        "manifest_sha256": config["data"]["manifest_sha256"],
        "source_registry_sha256": config["source_predictions"][
            "source_registry_sha256"
        ],
        "source_observed_sha256": config["source_predictions"][
            "source_observed_sha256"
        ],
    }
    for name, value in expected.items():
        if identities[name] != value:
            raise ValueError(f"Protocol file identity mismatch: {name}.")


def load_frozen_predictions(
    client: Any,
    config: dict[str, Any],
) -> pd.DataFrame:
    spec = config["source_predictions"]
    run = client.get_run(spec["run_id"])
    if run.info.status != "FINISHED":
        raise ValueError("Frozen prediction-source run is not FINISHED.")
    expected_tags = {
        "phase": "phase-3a",
        "issue": "58",
        "experiment_family": spec["experiment_family"],
        "protocol_version": spec["protocol_version"],
        "test_accessed": "false",
        "git.dirty": "false",
        "record_status": "current",
    }
    for name, expected in expected_tags.items():
        if run.data.tags.get(name) != expected:
            raise ValueError(f"Prediction-source tag mismatch: {name}.")
    local = Path(client.download_artifacts(spec["run_id"], spec["artifact_path"]))
    predictions = pd.read_parquet(local)
    expected_columns = {
        "visitor_id",
        "cutoff_date",
        "target",
        "r4_score",
        "logistic_score",
    }
    if set(predictions.columns) != expected_columns:
        raise ValueError("Frozen prediction snapshot schema changed.")
    if predictions.duplicated(["visitor_id", "cutoff_date"]).any():
        raise ValueError("Frozen prediction keys are not unique.")
    actual_identity = prediction_identity_sha256(predictions)
    if actual_identity != spec["prediction_identity_sha256"]:
        raise ValueError("Frozen prediction identity changed.")
    return predictions


def build_audit_frame(
    features: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    feature_frame = features.copy()
    prediction_frame = predictions.copy()
    if "future_purchase_14d" not in feature_frame:
        raise ValueError("Validation feature frame is missing future_purchase_14d.")
    feature_frame = feature_frame.rename(columns={"future_purchase_14d": "target"})
    for frame in (feature_frame, prediction_frame):
        frame["visitor_id"] = frame["visitor_id"].astype("string")
        frame["cutoff_date"] = pd.to_datetime(frame["cutoff_date"])
    feature_frame["_row_order"] = np.arange(len(feature_frame), dtype="int64")
    merged = feature_frame.merge(
        prediction_frame,
        on=["visitor_id", "cutoff_date"],
        how="inner",
        validate="one_to_one",
        suffixes=("_feature", "_prediction"),
        sort=False,
    )
    if len(merged) != len(feature_frame) or len(merged) != len(prediction_frame):
        raise ValueError(
            "Slice features and frozen predictions do not align one-to-one."
        )
    if (
        not merged["target_feature"]
        .astype("int8")
        .equals(merged["target_prediction"].astype("int8"))
    ):
        raise ValueError("Feature and prediction targets differ.")
    merged = merged.sort_values("_row_order", kind="stable").reset_index(drop=True)
    merged["target"] = merged.pop("target_feature").astype("int8")
    merged = merged.drop(columns=["target_prediction", "_row_order", "data_split"])
    assignments = assign_predefined_slices(merged)
    for family in FAMILY_ORDER:
        merged[family] = assignments[family]
    validate_slice_partitions(merged[list(FAMILY_ORDER)], expected_rows=len(merged))
    return merged


def pooled_source_reproduction(
    frame: pd.DataFrame,
    config: dict[str, Any],
    source_observed: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    metrics = ("average_precision", "lift_at_1pct", "log_loss", "brier_score")
    for role in ("r4", "logistic"):
        spec = config["source_predictions"]["models"][role]
        current = evaluate_slice_model(
            frame,
            score_column=spec["score_column"],
            model_role=role,
            model_name=spec["model_name"],
            minimum_positives=30,
            top_fraction=0.01,
        )
        for metric in metrics:
            actual = float(current[metric])
            expected = float(source_observed["metrics"][role][metric])
            difference = actual - expected
            within = math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12)
            rows.append(
                {
                    "model_role": role,
                    "metric": metric,
                    "source_value": expected,
                    "recomputed_value": actual,
                    "difference": difference,
                    "absolute_difference": abs(difference),
                    "within_tolerance": within,
                }
            )
    if not all(row["within_tolerance"] for row in rows):
        failed = [row for row in rows if not row["within_tolerance"]]
        raise ValueError(
            f"Frozen pooled predictions do not reproduce sources: {failed}"
        )
    return rows


def experiment_fingerprint(
    identities: dict[str, str],
    *,
    prediction_run_id: str,
    prediction_identity: str,
) -> str:
    return canonical_sha256(
        {
            "protocol": "phase3a-validation-slices-v1",
            **identities,
            "prediction_run_id": prediction_run_id,
            "prediction_identity": prediction_identity,
            "slice_families": FAMILY_ORDER,
            "slice_groups": SLICE_ORDER,
            "minimum_positives": 30,
            "top_fraction": 0.01,
            "ranking_scope": "within_slice_within_cutoff",
        }
    )


def create_plot(scorecard: pd.DataFrame, path: Path) -> None:
    r4 = scorecard.loc[scorecard["model_role"].eq("r4")].reset_index(drop=True)
    logistic = scorecard.loc[scorecard["model_role"].eq("logistic")].reset_index(
        drop=True
    )
    labels = [
        f"{family}\n{slice_name}"
        + ("*" if status == "insufficient_positive_support" else "")
        for family, slice_name, status in zip(
            r4["slice_family"],
            r4["slice_name"],
            r4["support_status"],
            strict=True,
        )
    ]
    x = np.arange(len(labels), dtype="float64")
    width = 0.38
    fig, axes = plt.subplots(2, 1, figsize=(15, 10), constrained_layout=True)
    for axis, metric, title in [
        (axes[0], "average_precision", "Average precision by predefined slice"),
        (axes[1], "lift_at_1pct", "Tie-aware Lift@1% by predefined slice"),
    ]:
        axis.bar(x - width / 2, r4[metric], width, label="R4 seed 42", color="#3264a8")
        axis.bar(
            x + width / 2,
            logistic[metric],
            width,
            label="Logistic",
            color="#d08a34",
        )
        axis.set_title(title)
        axis.set_xticks(x, labels, rotation=28, ha="right")
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    fig.suptitle(
        "Phase 3A predefined validation slices\n"
        "* fewer than 30 positives: descriptive only",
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
        raise ValueError("Duplicate current validation-slice runs.")
    if not runs:
        return None
    run = runs[0]
    if run.info.status != "FINISHED":
        client.set_tag(run.info.run_id, "record_status", "superseded")
        client.set_tag(run.info.run_id, "selection_eligible", "false")
        return None
    if run.data.tags.get("git.dirty") != "false":
        raise ValueError("Existing slice evidence came from a dirty tree.")
    if run.data.tags.get("test_accessed") != "false":
        raise ValueError("Existing slice evidence reports test access.")
    return run


def _copy_existing_outputs(client: Any, run_id: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_NAMES:
        source = Path(client.download_artifacts(run_id, f"evidence/{name}"))
        shutil.copy2(source, output_dir / name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen Phase 3A Issue #59 validation-slice audit."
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

    source_registry = _read_json(args.source_registry)
    source_observed = _read_json(args.source_observed)
    source_spec = config["source_predictions"]
    if source_registry["run_id"] != source_spec["run_id"]:
        raise ValueError("Source registry run ID changed.")
    if (
        source_registry["prediction_identity_sha256"]
        != source_spec["prediction_identity_sha256"]
    ):
        raise ValueError("Source registry prediction identity changed.")
    if source_registry["test_accessed"] is not False:
        raise ValueError("Source registry reports test access.")
    if source_observed["test_accessed"] is not False:
        raise ValueError("Source observed evidence reports test access.")

    git = git_metadata()
    if git["git.dirty"] != "false" or git["git.commit"] == "unknown":
        raise RuntimeError(
            "Final Issue #59 evidence requires a committed, clean Git worktree."
        )

    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
    )
    fingerprint = experiment_fingerprint(
        identities,
        prediction_run_id=source_spec["run_id"],
        prediction_identity=source_spec["prediction_identity_sha256"],
    )
    existing = _existing_run(client, experiment_id, fingerprint)
    if existing is not None:
        _copy_existing_outputs(client, existing.info.run_id, args.output_dir)
        print(f"Keeping existing Issue #59 run: {existing.info.run_id}")
        print("test_accessed=false")
        return

    print("Loading only the three predefined validation slice features ...")
    feature_columns = (
        contract.identifier_columns
        + (contract.split_column, contract.target)
        + SLICE_SOURCE_COLUMNS
    )
    features = load_local_split(
        "validation",
        contract,
        columns=feature_columns,
        manifest_path=args.manifest,
    )
    print("Loading the frozen paired R4 and Logistic prediction snapshot ...")
    predictions = load_frozen_predictions(client, config)
    audit_frame = build_audit_frame(features, predictions)
    del features, predictions
    gc.collect()

    expected_rows = int(config["data"]["expected_rows"])
    if len(audit_frame) != expected_rows:
        raise ValueError("Validation row count changed.")
    if int(audit_frame["target"].sum()) != int(config["data"]["expected_positives"]):
        raise ValueError("Validation positive count changed.")
    if audit_frame["cutoff_date"].nunique() != int(config["data"]["expected_cutoffs"]):
        raise ValueError("Validation cutoff count changed.")

    reproduction = pooled_source_reproduction(audit_frame, config, source_observed)
    minimum_positives = int(
        config["support"]["minimum_positives_for_strong_conclusion"]
    )
    model_specs = source_spec["models"]
    scorecard = build_slice_scorecard(
        audit_frame,
        model_specs=model_specs,
        minimum_positives=minimum_positives,
        top_fraction=float(config["evaluation"]["top_fraction"]),
    )
    differences = build_slice_differences(scorecard)
    assignment_identity = assignment_identity_sha256(audit_frame)

    coverage = []
    r4_rows = scorecard.loc[scorecard["model_role"].eq("r4")]
    for family in FAMILY_ORDER:
        family_rows = r4_rows.loc[r4_rows["slice_family"].eq(family)]
        coverage.append(
            {
                "slice_family": family,
                "declared_groups": list(SLICE_ORDER[family]),
                "rows_accounted": int(family_rows["rows"].sum()),
                "positives_accounted": int(family_rows["positives"].sum()),
                "all_rows_accounted_once": int(family_rows["rows"].sum())
                == expected_rows,
            }
        )
    low_support = differences.loc[
        differences["support_status"].eq("insufficient_positive_support"),
        ["slice_family", "slice_name", "positives"],
    ].to_dict(orient="records")
    summary = {
        "protocol_version": config["version"],
        "issue": 59,
        "phase": "phase-3a",
        "experiment_family": "validation_slice_audit",
        "evaluation_split": "validation",
        "rows": len(audit_frame),
        "positives": int(audit_frame["target"].sum()),
        "cutoffs": int(audit_frame["cutoff_date"].nunique()),
        "slice_family_count": len(FAMILY_ORDER),
        "slice_count": sum(len(groups) for groups in SLICE_ORDER.values()),
        "model_slice_rows": len(scorecard),
        "delta_definition": "r4_minus_logistic",
        "ranking_scope": "within_slice_within_cutoff",
        "top_fraction": 0.01,
        "minimum_positives_for_strong_conclusion": minimum_positives,
        "coverage": coverage,
        "insufficient_positive_support_slices": low_support,
        "insufficient_positive_support_count": len(low_support),
        "source_prediction_run_id": source_spec["run_id"],
        "source_prediction_identity_sha256": source_spec["prediction_identity_sha256"],
        "assignment_identity_sha256": assignment_identity,
        "source_reproduction": reproduction,
        "all_source_metrics_within_tolerance": all(
            row["within_tolerance"] for row in reproduction
        ),
        "performance_gate": "none",
        "may_change_final_selection": False,
        "test_accessed": False,
    }
    scorecard_json = {
        "protocol_version": config["version"],
        "delta_definition": "r4_minus_logistic",
        "records": scorecard.to_dict(orient="records"),
    }

    with tempfile.TemporaryDirectory() as directory:
        temporary = Path(directory)
        scorecard_csv = temporary / OUTPUT_NAMES[0]
        scorecard_json_path = temporary / OUTPUT_NAMES[1]
        differences_csv = temporary / OUTPUT_NAMES[2]
        summary_path = temporary / OUTPUT_NAMES[3]
        plot_path = temporary / OUTPUT_NAMES[4]
        registry_path = temporary / OUTPUT_NAMES[5]
        assignments_path = temporary / ASSIGNMENT_ARTIFACT

        scorecard.to_csv(scorecard_csv, index=False)
        _write_json(scorecard_json_path, scorecard_json)
        differences.to_csv(differences_csv, index=False)
        _write_json(summary_path, summary)
        create_plot(scorecard, plot_path)
        audit_frame.to_parquet(assignments_path, index=False, compression="zstd")

        tags = {
            "project": "purchase-propensity-ml",
            "phase": "phase-3a",
            "issue": "59",
            "run_stage": "robustness_audit",
            "experiment_family": "validation_slice_audit",
            "model_name": "frozen_r4_vs_logistic_validation_slices",
            "protocol_version": config["version"],
            "evaluation_split": "validation",
            "ranking_scope": "within_slice_within_cutoff",
            "test_accessed": "false",
            "selection_eligible": "false",
            "may_change_final_selection": "false",
            "record_status": "current",
            "source_prediction_run_id": source_spec["run_id"],
            "r4_source_run_id": model_specs["r4"]["source_run_id"],
            "logistic_source_run_id": model_specs["logistic"]["source_run_id"],
            "experiment_fingerprint": fingerprint,
            "data_manifest_sha256": identities["manifest_sha256"],
            **git,
        }
        parameters = {
            "slice_family_count": len(FAMILY_ORDER),
            "slice_count": sum(len(groups) for groups in SLICE_ORDER.values()),
            "minimum_positives": minimum_positives,
            "top_fraction": 0.01,
            "ranking_scope": "within_slice_within_cutoff",
            "delta_definition": "r4_minus_logistic",
            "config_sha256": identities["config_sha256"],
            "contract_sha256": identities["contract_sha256"],
            "manifest_sha256": identities["manifest_sha256"],
            "source_registry_sha256": identities["source_registry_sha256"],
            "source_observed_sha256": identities["source_observed_sha256"],
            "source_prediction_identity_sha256": source_spec[
                "prediction_identity_sha256"
            ],
            "assignment_identity_sha256": assignment_identity,
        }
        run_metrics = {
            "validation_rows": float(len(audit_frame)),
            "validation_positives": float(audit_frame["target"].sum()),
            "slice_family_count": float(len(FAMILY_ORDER)),
            "slice_count": float(sum(len(groups) for groups in SLICE_ORDER.values())),
            "insufficient_positive_support_count": float(len(low_support)),
        }

        with mlflow.start_run(
            run_name="predefined_validation_slice_audit", tags=tags
        ) as run:
            mlflow.log_params(parameters)
            mlflow.log_metrics(run_metrics)
            for path in [
                scorecard_csv,
                scorecard_json_path,
                differences_csv,
                summary_path,
                plot_path,
                assignments_path,
            ]:
                mlflow.log_artifact(str(path), artifact_path="evidence")
            for path in [
                args.config,
                args.contract,
                args.manifest,
                args.source_registry,
                args.source_observed,
            ]:
                mlflow.log_artifact(str(path), artifact_path="protocol")

            registry = {
                "created_at_utc": datetime.now(UTC).isoformat(),
                "issue": 59,
                "phase": "phase-3a",
                "experiment": args.experiment,
                "experiment_family": "validation_slice_audit",
                "protocol_version": config["version"],
                "run_id": run.info.run_id,
                "experiment_fingerprint": fingerprint,
                "git": git,
                "source_prediction_run_id": source_spec["run_id"],
                "source_prediction_identity_sha256": source_spec[
                    "prediction_identity_sha256"
                ],
                "assignment_identity_sha256": assignment_identity,
                "test_accessed": False,
                "record_status": "current",
            }
            _write_json(registry_path, registry)
            mlflow.log_artifact(str(registry_path), artifact_path="evidence")
            run_id = run.info.run_id

        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name in OUTPUT_NAMES:
            shutil.copy2(temporary / name, args.output_dir / name)

    print("Issue #59 predefined validation-slice audit completed.")
    print(f"MLflow run: {run_id}")
    print(f"Model-slice rows: {len(scorecard)}")
    print(f"Insufficient-support slices: {len(low_support)}")
    print("No model was fit, tuned, calibrated, or selected.")
    print("test_accessed=false")


if __name__ == "__main__":
    main()
