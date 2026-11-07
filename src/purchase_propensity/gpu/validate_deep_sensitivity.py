from __future__ import annotations

import argparse
import json
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    configure_tracking,
)

ROOT = project_root()
DEFAULT_CONFIG = ROOT / "configs" / "phase3_deep_sensitivity.yaml"
DEFAULT_DECISION = (
    ROOT / "reports" / "metrics" / "deep_sensitivity_screening_decision.json"
)
EXPECTED_CANDIDATES = {
    "ft_reference_seed_628",
    "ft_reference_seed_2026",
    "ft_small_regularized_seed_42",
    "resnet_reference_seed_42",
}
REQUIRED_METRICS = {
    "validation_average_precision",
    "validation_roc_auc",
    "validation_log_loss",
    "validation_brier_score",
    "validation_rows",
    "validation_positives",
    "validation_expected_precision_at_1pct",
    "validation_expected_recall_at_1pct",
    "validation_expected_lift_at_1pct",
    "weekly_min_expected_lift_at_1pct",
    "weekly_max_expected_lift_at_1pct",
    "selected_epochs",
    "ap_change_vs_lgbm_r4",
    "lift_1pct_change_vs_lgbm_r4",
    "weekly_min_lift_change_vs_lgbm_r4",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def row_from_run(run: Any, candidate_id: str) -> dict[str, Any]:
    tags, params, metrics = run.data.tags, run.data.params, run.data.metrics
    require(tags.get("model_name") == candidate_id, f"Wrong model name: {candidate_id}")
    require(tags.get("issue") == "54", f"Wrong issue tag: {candidate_id}")
    require(tags.get("record_status") == "current", f"Not current: {candidate_id}")
    require(tags.get("selection_eligible") == "true", f"Not eligible: {candidate_id}")
    require(tags.get("test_accessed") == "false", f"Test accessed: {candidate_id}")
    require(tags.get("git.dirty") == "false", f"Dirty Git run: {candidate_id}")
    require(tags.get("gpu_used") == "true", f"GPU missing: {candidate_id}")
    require(
        tags.get("execution_platform") == "kaggle", f"Wrong platform: {candidate_id}"
    )
    require(int(params["seed"]) in {42, 628, 2026}, f"Unexpected seed: {candidate_id}")
    missing = REQUIRED_METRICS - set(metrics)
    require(not missing, f"Missing metrics for {candidate_id}: {sorted(missing)}")
    require(int(metrics["validation_rows"]) == 205112, f"Row mismatch: {candidate_id}")
    require(
        int(metrics["validation_positives"]) == 403,
        f"Positive mismatch: {candidate_id}",
    )
    return {
        "candidate_id": candidate_id,
        "family": tags["model_family"],
        "variant": tags["variant"],
        "seed": int(params["seed"]),
        "epochs": int(metrics["selected_epochs"]),
        "ap": metrics["validation_average_precision"],
        "roc_auc": metrics["validation_roc_auc"],
        "log_loss": metrics["validation_log_loss"],
        "brier": metrics["validation_brier_score"],
        "lift_1pct": metrics["validation_expected_lift_at_1pct"],
        "weekly_min_lift": metrics["weekly_min_expected_lift_at_1pct"],
        "run_id": run.info.run_id,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate Issue #54 screening runs and apply the preregistered gate."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--decision-output", type=Path, default=DEFAULT_DECISION)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )
    current = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="tags.issue = '54' AND tags.record_status = 'current'",
        max_results=100,
    )
    by_name: dict[str, list[Any]] = {}
    for run in current:
        by_name.setdefault(run.data.tags.get("model_name", ""), []).append(run)
    require(
        set(by_name) == EXPECTED_CANDIDATES,
        "Current Issue #54 candidate set is incomplete.",
    )
    rows = []
    for candidate_id in sorted(EXPECTED_CANDIDATES):
        require(
            len(by_name[candidate_id]) == 1, f"Expected one current run: {candidate_id}"
        )
        rows.append(row_from_run(by_name[candidate_id][0], candidate_id))

    issue53 = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="tags.issue = '53' AND tags.record_status = 'current'",
        max_results=20,
    )
    require(len(issue53) == 1, "Expected one current Issue #53 seed-42 run.")
    issue53_metrics = issue53[0].data.metrics
    seed42 = {
        "candidate_id": "ft_reference_seed_42",
        "family": "ft_transformer",
        "variant": "reference",
        "seed": 42,
        "epochs": int(issue53_metrics["selected_epochs"]),
        "ap": issue53_metrics["validation_average_precision"],
        "roc_auc": issue53_metrics["validation_roc_auc"],
        "log_loss": issue53_metrics["validation_log_loss"],
        "brier": issue53_metrics["validation_brier_score"],
        "lift_1pct": issue53_metrics["validation_expected_lift_at_1pct"],
        "weekly_min_lift": issue53_metrics["weekly_min_expected_lift_at_1pct"],
        "run_id": issue53[0].info.run_id,
    }
    reference_rows = [seed42] + [
        row
        for row in rows
        if row["variant"] == "reference" and row["family"] == "ft_transformer"
    ]
    require(
        {row["seed"] for row in reference_rows} == {42, 628, 2026},
        "FT seeds incomplete.",
    )
    gate = config["screening_gate"]
    r4_ap = float(gate["r4_ap"])
    r4_lift = float(gate["r4_lift_at_1pct"])
    r4_weekly = float(gate["r4_weekly_min_lift_at_1pct"])
    reference_summary = {
        "ap_mean": statistics.mean(row["ap"] for row in reference_rows),
        "ap_sd": statistics.stdev(row["ap"] for row in reference_rows),
        "lift_1pct_mean": statistics.mean(row["lift_1pct"] for row in reference_rows),
        "lift_1pct_sd": statistics.stdev(row["lift_1pct"] for row in reference_rows),
        "weekly_min_lift_mean": statistics.mean(
            row["weekly_min_lift"] for row in reference_rows
        ),
        "weekly_min_lift_sd": statistics.stdev(
            row["weekly_min_lift"] for row in reference_rows
        ),
        "seed_wins_vs_r4_ap": sum(row["ap"] > r4_ap for row in reference_rows),
    }
    reference_promotes = (
        reference_summary["ap_mean"] > r4_ap
        and reference_summary["seed_wins_vs_r4_ap"]
        >= int(config["promotion_rule"]["minimum_seed_wins_vs_r4"])
        and reference_summary["lift_1pct_mean"] >= r4_lift
    )

    screening_rows = [row for row in rows if row["seed"] == 42]
    ap_threshold = float(gate["minimum_ap_fraction_of_r4"]) * r4_ap
    lift_threshold = float(gate["minimum_lift_at_1pct"])
    weekly_threshold = r4_weekly - float(gate["maximum_weekly_min_lift_drop_vs_r4"])
    for row in screening_rows:
        row["passes_followup_gate"] = (
            row["ap"] >= ap_threshold
            and row["lift_1pct"] >= lift_threshold
            and row["weekly_min_lift"] >= weekly_threshold
        )
    passing = sorted(
        (row for row in screening_rows if row["passes_followup_gate"]),
        key=lambda row: row["ap"],
        reverse=True,
    )
    selected_followup = (
        passing[0]["candidate_id"]
        if passing and int(gate["maximum_followup_candidates"]) == 1
        else None
    )
    decision = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "issue": 54,
        "test_accessed": False,
        "reference_ft_runs": reference_rows,
        "reference_ft_summary": reference_summary,
        "reference_ft_promotes": reference_promotes,
        "screening_gate": {
            "minimum_ap": ap_threshold,
            "minimum_lift_at_1pct": lift_threshold,
            "minimum_weekly_min_lift": weekly_threshold,
        },
        "screening_runs": screening_rows,
        "selected_followup_candidate": selected_followup,
        "followup_required": selected_followup is not None,
        "followup_seeds": gate["followup_seeds"] if selected_followup else [],
    }
    args.decision_output.parent.mkdir(parents=True, exist_ok=True)
    args.decision_output.write_text(
        json.dumps(decision, indent=2, sort_keys=True), encoding="utf-8"
    )

    print("Issue #54 screening acceptance checks passed")
    print("candidate seed epochs AP ROC_AUC log_loss Brier Lift@1% weekly_min_lift")
    for row in [seed42] + rows:
        print(
            row["candidate_id"],
            row["seed"],
            row["epochs"],
            f"{row['ap']:.6f}",
            f"{row['roc_auc']:.6f}",
            f"{row['log_loss']:.6f}",
            f"{row['brier']:.6f}",
            f"{row['lift_1pct']:.3f}",
            f"{row['weekly_min_lift']:.3f}",
        )
    print("\nFT REFERENCE THREE-SEED SUMMARY")
    print(
        f"AP mean={reference_summary['ap_mean']:.6f} "
        f"SD={reference_summary['ap_sd']:.6f}"
    )
    print(
        f"Lift@1% mean={reference_summary['lift_1pct_mean']:.3f} "
        f"SD={reference_summary['lift_1pct_sd']:.3f}"
    )
    print(
        f"Weekly-min Lift mean={reference_summary['weekly_min_lift_mean']:.3f} "
        f"SD={reference_summary['weekly_min_lift_sd']:.3f}"
    )
    print(f"Seed AP wins vs R4: {reference_summary['seed_wins_vs_r4_ap']}/3")
    print(f"Reference FT promotes: {reference_promotes}")
    print(f"Selected follow-up candidate: {selected_followup or 'none'}")
    print(f"Follow-up required: {selected_followup is not None}")
    print(f"Decision record: {args.decision_output}")


if __name__ == "__main__":
    main()
