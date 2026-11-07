from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from purchase_propensity.experiments.run_calibration import DEFAULT_CONFIG
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    configure_tracking,
)

ROOT = project_root()
DEFAULT_DECISION = ROOT / "reports" / "metrics" / "calibration_decision.json"

REQUIRED_METRICS = {
    "validation_average_precision",
    "validation_roc_auc",
    "validation_log_loss",
    "validation_brier_score",
    "validation_rows",
    "validation_positives",
    "validation_expected_lift_at_1pct",
    "weekly_min_expected_lift_at_1pct",
    "validation_expected_calibration_error",
    "validation_maximum_calibration_error",
    "validation_mean_predicted_probability",
    "raw_validation_average_precision",
    "raw_validation_log_loss",
    "raw_validation_brier_score",
    "raw_validation_expected_lift_at_1pct",
    "raw_weekly_min_expected_lift_at_1pct",
    "raw_validation_expected_calibration_error",
    "raw_validation_mean_predicted_probability",
    "log_loss_change_vs_raw",
    "brier_change_vs_raw",
    "ap_change_vs_raw",
    "lift_1pct_change_vs_raw",
    "weekly_min_lift_change_vs_raw",
    "calibration_rows",
    "calibration_positives",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def passes_adoption(
    calibrated: dict[str, float],
    raw: dict[str, float],
    rule: dict[str, Any],
) -> tuple[bool, dict[str, bool]]:
    checks = {
        "log_loss": calibrated["log_loss"]
        <= raw["log_loss"]
        * (1.0 - float(rule["minimum_relative_log_loss_improvement"])),
        "ece": calibrated["ece"]
        <= raw["ece"] * (1.0 - float(rule["minimum_relative_ece_improvement"])),
        "brier": calibrated["brier"]
        <= raw["brier"] + float(rule["maximum_brier_increase"]),
        "average_precision": calibrated["average_precision"]
        >= raw["average_precision"] - float(rule["maximum_ap_drop"]),
        "lift_at_1pct": calibrated["lift_at_1pct"]
        >= raw["lift_at_1pct"] - float(rule["maximum_lift_at_1pct_drop"]),
        "weekly_min_lift": calibrated["weekly_min_lift"]
        >= raw["weekly_min_lift"] - float(rule["maximum_weekly_min_lift_drop"]),
    }
    return all(checks.values()), checks


def run_values(run: Any) -> tuple[dict[str, float], dict[str, float]]:
    metrics = run.data.metrics
    calibrated = {
        "log_loss": metrics["validation_log_loss"],
        "brier": metrics["validation_brier_score"],
        "ece": metrics["validation_expected_calibration_error"],
        "average_precision": metrics["validation_average_precision"],
        "lift_at_1pct": metrics["validation_expected_lift_at_1pct"],
        "weekly_min_lift": metrics["weekly_min_expected_lift_at_1pct"],
    }
    raw = {
        "log_loss": metrics["raw_validation_log_loss"],
        "brier": metrics["raw_validation_brier_score"],
        "ece": metrics["raw_validation_expected_calibration_error"],
        "average_precision": metrics["raw_validation_average_precision"],
        "lift_at_1pct": metrics["raw_validation_expected_lift_at_1pct"],
        "weekly_min_lift": metrics["raw_weekly_min_expected_lift_at_1pct"],
    }
    return calibrated, raw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate Issue #24 calibration runs and apply adoption gates."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--decision-output", type=Path, default=DEFAULT_DECISION)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )
    current = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="tags.issue = '24' AND tags.record_status = 'current'",
        max_results=100,
    )
    by_name: dict[str, list[Any]] = {}
    for run in current:
        by_name.setdefault(run.data.tags.get("model_name", ""), []).append(run)

    expected = {
        f"{base}_{method}_calibrated"
        for base in config["base_candidates"]
        for method in config["methods"]
    }
    _require(set(by_name) == expected, "Current Issue #24 run set is incomplete.")

    rows: list[dict[str, Any]] = []
    decisions: dict[str, Any] = {}
    for base in config["base_candidates"]:
        source_runs = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=(
                "tags.issue = '50' AND tags.record_status = 'current' "
                f"AND tags.model_name = '{base}'"
            ),
            max_results=10,
        )
        _require(len(source_runs) == 1, f"Expected one current Issue #50 run: {base}.")
        source = source_runs[0]
        source_metrics = source.data.metrics
        eligible: list[dict[str, Any]] = []

        for method in config["methods"]:
            name = f"{base}_{method}_calibrated"
            runs = by_name[name]
            _require(len(runs) == 1, f"Expected one current run: {name}.")
            run = runs[0]
            tags, metrics = run.data.tags, run.data.metrics
            missing = REQUIRED_METRICS - set(metrics)
            _require(not missing, f"Missing metrics for {name}: {sorted(missing)}")
            _require(tags.get("git.dirty") == "false", f"Dirty Git run: {name}.")
            _require(tags.get("test_accessed") == "false", f"Test accessed: {name}.")
            _require(tags.get("base_model_name") == base, f"Wrong base: {name}.")
            _require(tags.get("calibration_method") == method, f"Wrong method: {name}.")
            _require(
                tags.get("source_model_run_id") == source.info.run_id,
                f"Stale source model link: {name}.",
            )
            _require(int(metrics["validation_rows"]) == 205112, f"Wrong rows: {name}.")
            _require(
                int(metrics["validation_positives"]) == 403, f"Wrong positives: {name}."
            )
            _require(
                metrics["calibration_positives"] >= 100,
                f"Too few calibration positives: {name}.",
            )
            calibrator_artifacts = client.list_artifacts(
                run.info.run_id, path="calibrator"
            )
            diagnostic_artifacts = client.list_artifacts(
                run.info.run_id, path="diagnostics"
            )
            _require(
                len(calibrator_artifacts) == 1,
                f"Missing calibrator artifact: {name}.",
            )
            _require(
                len(diagnostic_artifacts) >= 2,
                f"Missing reliability artifacts: {name}.",
            )
            for raw_name, source_name in [
                ("raw_validation_average_precision", "validation_average_precision"),
                ("raw_validation_log_loss", "validation_log_loss"),
                ("raw_validation_brier_score", "validation_brier_score"),
                (
                    "raw_validation_expected_lift_at_1pct",
                    "validation_expected_lift_at_1pct",
                ),
                (
                    "raw_weekly_min_expected_lift_at_1pct",
                    "weekly_min_expected_lift_at_1pct",
                ),
            ]:
                _require(
                    abs(metrics[raw_name] - source_metrics[source_name]) < 1e-9,
                    f"Raw score mismatch for {name}: {raw_name}.",
                )

            calibrated, raw = run_values(run)
            adopted, checks = passes_adoption(calibrated, raw, config["adoption_rule"])
            row = {
                "model_name": name,
                "base_model_name": base,
                "method": method,
                "run_id": run.info.run_id,
                "calibrated": calibrated,
                "raw": raw,
                "adoption_checks": checks,
                "passes_adoption_gate": adopted,
            }
            rows.append(row)
            if adopted:
                eligible.append(row)

        if eligible:
            winner = min(eligible, key=lambda row: row["calibrated"]["log_loss"])
            decisions[base] = {
                "selected_representation": winner["model_name"],
                "calibration_adopted": True,
                "reason": "Passed all pre-registered gates; lowest calibrated log loss.",
            }
        else:
            decisions[base] = {
                "selected_representation": base,
                "calibration_adopted": False,
                "reason": "No calibration method passed every pre-registered gate.",
            }

    output = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "issue": 24,
        "protocol_version": config["version"],
        "test_accessed": False,
        "adoption_rule": config["adoption_rule"],
        "runs": rows,
        "decisions": decisions,
    }
    args.decision_output.parent.mkdir(parents=True, exist_ok=True)
    args.decision_output.write_text(
        json.dumps(output, indent=2, sort_keys=True), encoding="utf-8"
    )

    print("Issue #24 acceptance checks passed")
    print("model log_loss raw_log_loss ECE raw_ECE Brier AP Lift@1% weekly_min adopted")
    for row in rows:
        calibrated, raw = row["calibrated"], row["raw"]
        print(
            row["model_name"],
            f"{calibrated['log_loss']:.6f}",
            f"{raw['log_loss']:.6f}",
            f"{calibrated['ece']:.6f}",
            f"{raw['ece']:.6f}",
            f"{calibrated['brier']:.6f}",
            f"{calibrated['average_precision']:.6f}",
            f"{calibrated['lift_at_1pct']:.3f}",
            f"{calibrated['weekly_min_lift']:.3f}",
            row["passes_adoption_gate"],
        )
    for base, decision in decisions.items():
        print(
            f"{base}: selected={decision['selected_representation']} "
            f"calibration_adopted={decision['calibration_adopted']}"
        )
    print(f"Decision record: {args.decision_output}")


if __name__ == "__main__":
    main()
