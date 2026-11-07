from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import yaml

from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    configure_tracking,
    git_metadata,
)

ROOT = project_root()
DEFAULT_CONFIG = ROOT / "configs" / "phase3_final_selection.yaml"
DEFAULT_SCORECARD = ROOT / "reports" / "metrics" / "final_validation_scorecard.json"
DEFAULT_SCORECARD_CSV = ROOT / "reports" / "metrics" / "final_validation_scorecard.csv"
DEFAULT_MANIFEST = ROOT / "reports" / "metrics" / "final_model_manifest.json"

METRICS = {
    "average_precision": "validation_average_precision",
    "roc_auc": "validation_roc_auc",
    "log_loss": "validation_log_loss",
    "brier": "validation_brier_score",
    "precision_at_1pct": "validation_expected_precision_at_1pct",
    "recall_at_1pct": "validation_expected_recall_at_1pct",
    "lift_at_1pct": "validation_expected_lift_at_1pct",
    "weekly_min_lift": "weekly_min_expected_lift_at_1pct",
    "weekly_max_lift": "weekly_max_expected_lift_at_1pct",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def one_current_run(
    client: Any,
    experiment_id: str,
    *,
    model_name: str,
    issue: int | None = None,
) -> Any:
    filters = [
        f"tags.model_name = '{model_name}'",
        "tags.record_status = 'current'",
    ]
    if issue is not None:
        filters.append(f"tags.issue = '{issue}'")
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=" AND ".join(filters),
        max_results=20,
    )
    require(
        len(runs) == 1, f"Expected one current run for {model_name}; found {len(runs)}."
    )
    run = runs[0]
    require(
        run.data.tags.get("test_accessed") == "false", f"Test accessed: {model_name}."
    )
    require(run.data.tags.get("git.dirty") == "false", f"Dirty Git run: {model_name}.")
    return run


def row_from_run(run: Any, *, role: str, eligible: bool) -> dict[str, Any]:
    metrics = run.data.metrics
    row: dict[str, Any] = {
        "model_name": run.data.tags["model_name"],
        "run_id": run.info.run_id,
        "role": role,
        "selection_eligible": eligible,
        "test_accessed": False,
    }
    for output, source in METRICS.items():
        row[output] = metrics.get(source)
    require(
        int(metrics["validation_rows"]) == 205112,
        f"Wrong validation rows: {row['model_name']}.",
    )
    require(
        int(metrics["validation_positives"]) == 403,
        f"Wrong validation positives: {row['model_name']}.",
    )
    return row


def select_shortlist(
    rows: list[dict[str, Any]], logistic: dict[str, Any], rule: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, float]]:
    require(len(rows) >= 2, "Final shortlist must contain at least two candidates.")
    best_lift = max(float(row["lift_at_1pct"]) for row in rows)
    best_weekly = max(float(row["weekly_min_lift"]) for row in rows)
    thresholds = {
        "minimum_lift_at_1pct": best_lift
        * float(rule["minimum_fraction_of_best_lift_at_1pct"]),
        "minimum_weekly_min_lift": best_weekly
        * float(rule["minimum_fraction_of_best_weekly_min_lift"]),
        "maximum_log_loss": float(logistic["log_loss"]),
        "maximum_brier": float(logistic["brier"]),
    }
    passing = []
    for row in rows:
        checks = {
            "lift": float(row["lift_at_1pct"]) >= thresholds["minimum_lift_at_1pct"],
            "weekly_stability": float(row["weekly_min_lift"])
            >= thresholds["minimum_weekly_min_lift"],
            "log_loss": float(row["log_loss"]) <= thresholds["maximum_log_loss"],
            "brier": float(row["brier"]) <= thresholds["maximum_brier"],
        }
        row["guardrail_checks"] = checks
        row["passes_guardrails"] = all(checks.values())
        if row["passes_guardrails"]:
            passing.append(row)
    require(passing, "No shortlisted model passed final-selection guardrails.")
    best_ap = max(float(row["average_precision"]) for row in passing)
    tied = [
        row
        for row in passing
        if best_ap - float(row["average_precision"])
        <= float(rule["tie_tolerance_average_precision"])
    ]
    selected = max(
        tied,
        key=lambda row: (
            float(row["lift_at_1pct"]),
            float(row["weekly_min_lift"]),
            -float(row["log_loss"]),
        ),
    )
    return selected, thresholds


def ft_summary(client: Any, experiment_id: str) -> dict[str, Any]:
    seed42 = one_current_run(
        client,
        experiment_id,
        model_name="ft_transformer_gpu_v1",
        issue=53,
    )
    later = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            "tags.issue = '54' AND tags.record_status = 'current' "
            "AND tags.model_family = 'ft_transformer' AND tags.variant = 'reference'"
        ),
        max_results=10,
    )
    require(len(later) == 2, "Expected two additional FT reference seeds.")
    runs = [seed42, *later]
    for run in runs:
        require(
            run.data.tags.get("test_accessed") == "false", "FT test access detected."
        )
        require(run.data.tags.get("git.dirty") == "false", "Dirty FT evidence.")
    return {
        "model_name": "ft_reference_three_seed_mean",
        "role": "context_only_not_promoted",
        "selection_eligible": False,
        "source_run_ids": sorted(run.info.run_id for run in runs),
        "average_precision": statistics.mean(
            run.data.metrics["validation_average_precision"] for run in runs
        ),
        "log_loss": statistics.mean(
            run.data.metrics["validation_log_loss"] for run in runs
        ),
        "brier": statistics.mean(
            run.data.metrics["validation_brier_score"] for run in runs
        ),
        "lift_at_1pct": statistics.mean(
            run.data.metrics["validation_expected_lift_at_1pct"] for run in runs
        ),
        "weekly_min_lift": statistics.mean(
            run.data.metrics["weekly_min_expected_lift_at_1pct"] for run in runs
        ),
        "test_accessed": False,
    }


def fingerprint(config: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    payload = {
        "config": config,
        "sources": sorted(
            (row["model_name"], row.get("run_id"), row.get("source_run_ids"))
            for row in rows
        ),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze the Issue #25 final validation decision."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--scorecard-output", type=Path, default=DEFAULT_SCORECARD)
    parser.add_argument(
        "--scorecard-csv-output", type=Path, default=DEFAULT_SCORECARD_CSV
    )
    parser.add_argument("--manifest-output", type=Path, default=DEFAULT_MANIFEST)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    require(config["test_policy"] == "locked", "Issue #25 requires locked test.")
    git = git_metadata()
    require(
        git["git.dirty"] == "false",
        "Commit and clean the worktree before final selection.",
    )
    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )

    logistic_run = one_current_run(
        client, experiment_id, model_name="logistic_baseline"
    )
    logistic = row_from_run(logistic_run, role="benchmark", eligible=False)
    shortlist = []
    for spec in config["shortlist"]:
        run = one_current_run(
            client,
            experiment_id,
            model_name=spec["model_name"],
            issue=int(spec["issue"]),
        )
        shortlist.append(row_from_run(run, role="final_shortlist", eligible=True))

    context_specs = [
        ("catboost_c2_bernoulli_stochastic", 51, "challenger_not_promoted"),
        ("rank_q0_lambdarank", 52, "challenger_not_promoted"),
        ("lgbm_r4_window_30d", 23, "representation_not_adopted"),
    ]
    context = []
    for name, issue, role in context_specs:
        run = one_current_run(client, experiment_id, model_name=name, issue=issue)
        context.append(row_from_run(run, role=role, eligible=False))
    context.append(ft_summary(client, experiment_id))

    selected, thresholds = select_shortlist(
        shortlist, logistic, config["selection_rule"]
    )
    artifact_files = client.list_artifacts(selected["run_id"], path="model")
    require(
        len(artifact_files) == 1, "Selected model artifact is missing or ambiguous."
    )
    all_rows = [logistic, *shortlist, *context]
    key = fingerprint(config, all_rows)
    scorecard = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "issue": 25,
        "protocol_version": config["version"],
        "evaluation_split": "validation",
        "test_accessed": False,
        "selection_rule": config["selection_rule"],
        "guardrail_thresholds": thresholds,
        "rows": all_rows,
    }
    manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "issue": 25,
        "protocol_version": config["version"],
        "decision_fingerprint": key,
        "selected_model_name": selected["model_name"],
        "selected_source_run_id": selected["run_id"],
        "selected_model_uri": f"runs:/{selected['run_id']}/model",
        "selected_metrics": {key: selected.get(key) for key in METRICS},
        "representation": config["selected_representation_contract"],
        "evaluation_split": "validation",
        "test_accessed": False,
        "test_policy": "locked_until_issue_26",
        "git": git,
    }
    for path, payload in [
        (args.scorecard_output, scorecard),
        (args.manifest_output, manifest),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    args.scorecard_csv_output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model_name", "role", "selection_eligible", *METRICS.keys(), "run_id"]
    with args.scorecard_csv_output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    existing = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.issue = '25' AND tags.decision_fingerprint = '{key}' AND tags.record_status = 'current'",
        max_results=10,
    )
    if existing:
        require(len(existing) == 1, "Multiple current Issue #25 decision runs.")
        run_id = existing[0].info.run_id
        manifest["selection_decision_run_id"] = run_id
        args.manifest_output.write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(f"Keeping existing final-selection decision run: {run_id}")
    else:
        prior = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string="tags.issue = '25' AND tags.record_status = 'current'",
            max_results=20,
        )
        for run in prior:
            client.set_tag(run.info.run_id, "record_status", "superseded")
        tags = {
            "project": "purchase-propensity-ml",
            "phase": "phase-3",
            "issue": "25",
            "run_stage": "final_model_selection",
            "model_name": selected["model_name"],
            "source_model_run_id": selected["run_id"],
            "decision_fingerprint": key,
            "record_status": "current",
            "selection_eligible": "true",
            "evaluation_split": "validation",
            "test_accessed": "false",
            **git,
        }
        with mlflow.start_run(
            run_name="final_validation_model_selection", tags=tags
        ) as run:
            run_id = run.info.run_id
            manifest["selection_decision_run_id"] = run_id
            args.manifest_output.write_text(
                json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
            )
            mlflow.log_params(
                {
                    "selected_model_name": selected["model_name"],
                    "selected_source_run_id": selected["run_id"],
                    "selected_model_uri": manifest["selected_model_uri"],
                    "feature_windows": config["selected_representation_contract"][
                        "feature_windows"
                    ],
                    "probability_representation": config[
                        "selected_representation_contract"
                    ]["probability_representation"],
                }
            )
            mlflow.log_metrics(
                {
                    f"selected_{name}": float(selected[name])
                    for name in METRICS
                    if selected.get(name) is not None
                }
            )
            mlflow.log_artifact(str(args.config), artifact_path="decision")
            mlflow.log_artifact(str(args.scorecard_output), artifact_path="decision")
            mlflow.log_artifact(
                str(args.scorecard_csv_output), artifact_path="decision"
            )
            mlflow.log_artifact(str(args.manifest_output), artifact_path="decision")
    print("Issue #25 final validation selection completed")
    print(f"Selected model: {selected['model_name']}")
    print(f"Source run: {selected['run_id']}")
    print(f"Model URI: {manifest['selected_model_uri']}")
    print(
        f"AP={selected['average_precision']:.6f} Lift@1%={selected['lift_at_1pct']:.3f} weekly-min={selected['weekly_min_lift']:.3f}"
    )
    print(f"Manifest: {args.manifest_output}")


if __name__ == "__main__":
    main()
