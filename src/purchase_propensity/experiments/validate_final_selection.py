from __future__ import annotations

import argparse
import json
from pathlib import Path

from purchase_propensity.experiments.select_final_model import (
    DEFAULT_CONFIG,
    DEFAULT_MANIFEST,
    DEFAULT_SCORECARD,
    load_config,
    select_shortlist,
)
from purchase_propensity.tracking.mlflow_utils import (
    DEFAULT_EXPERIMENT,
    configure_tracking,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the frozen Issue #25 decision."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--scorecard", type=Path, default=DEFAULT_SCORECARD)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--tracking-uri", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    scorecard = json.loads(args.scorecard.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    require(scorecard["evaluation_split"] == "validation", "Wrong evaluation split.")
    require(scorecard["test_accessed"] is False, "Scorecard accessed test.")
    require(manifest["test_accessed"] is False, "Manifest accessed test.")
    require(manifest["test_policy"] == "locked_until_issue_26", "Test is not locked.")
    require(
        manifest["representation"] == config["selected_representation_contract"],
        "Representation drift.",
    )
    rows = scorecard["rows"]
    logistic = next(row for row in rows if row["model_name"] == "logistic_baseline")
    shortlist = [row for row in rows if row["selection_eligible"]]
    selected, _ = select_shortlist(shortlist, logistic, config["selection_rule"])
    require(
        manifest["selected_model_name"] == selected["model_name"],
        "Selection is not reproducible.",
    )
    require(
        manifest["selected_source_run_id"] == selected["run_id"], "Source run mismatch."
    )
    require(
        manifest["selected_model_uri"] == f"runs:/{selected['run_id']}/model",
        "Model URI mismatch.",
    )
    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri, experiment_name=args.experiment
    )
    source = client.get_run(selected["run_id"])
    require(
        source.data.tags.get("record_status") == "current",
        "Selected source run is not current.",
    )
    require(
        source.data.tags.get("test_accessed") == "false",
        "Selected source accessed test.",
    )
    require(source.data.tags.get("git.dirty") == "false", "Selected source is dirty.")
    decision_runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="tags.issue = '25' AND tags.record_status = 'current'",
        max_results=10,
    )
    require(
        len(decision_runs) == 1, "Expected exactly one current Issue #25 decision run."
    )
    decision = decision_runs[0]
    require(
        decision.info.run_id == manifest["selection_decision_run_id"],
        "Decision run mismatch.",
    )
    require(
        decision.data.tags.get("test_accessed") == "false",
        "Decision run accessed test.",
    )
    require(decision.data.tags.get("git.dirty") == "false", "Decision run is dirty.")
    require(
        decision.data.tags.get("source_model_run_id") == selected["run_id"],
        "Decision source link mismatch.",
    )
    require(
        len(client.list_artifacts(selected["run_id"], path="model")) == 1,
        "Selected model artifact missing.",
    )
    require(
        len(client.list_artifacts(decision.info.run_id, path="decision")) >= 4,
        "Decision artifacts incomplete.",
    )
    print("Issue #25 acceptance checks passed")
    print(f"Selected model: {manifest['selected_model_name']}")
    print(f"Source run: {manifest['selected_source_run_id']}")
    print(f"Decision run: {manifest['selection_decision_run_id']}")
    print(f"Model URI: {manifest['selected_model_uri']}")
    metrics = manifest["selected_metrics"]
    print(
        f"AP={metrics['average_precision']:.6f} "
        f"Lift@1%={metrics['lift_at_1pct']:.3f} "
        f"weekly-min={metrics['weekly_min_lift']:.3f} "
        f"log_loss={metrics['log_loss']:.6f} Brier={metrics['brier']:.6f}"
    )
    print("Test accessed: False")


if __name__ == "__main__":
    main()
