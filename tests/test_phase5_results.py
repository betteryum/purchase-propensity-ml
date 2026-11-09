from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "reports/phase5/results_manifest.json"
DOCUMENT_PATH = ROOT / "docs/portfolio/results-and-uncertainty.md"
FIGURE_DIR = ROOT / "docs/assets/results"


def _load_json(relative_path: str) -> dict[str, Any]:
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def _load_csv(relative_path: str) -> list[dict[str, str]]:
    with (ROOT / relative_path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _assert_close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12)


def test_manifest_metadata_and_source_hashes() -> None:
    manifest = _load_json("reports/phase5/results_manifest.json")
    assert manifest["schema_version"] == "phase5-results-v1"
    assert manifest["issue"] == 38
    assert manifest["evaluation_claim"] is False
    assert manifest["test_accessed"] is False

    for source in manifest["sources"]:
        path = ROOT / source["path"]
        assert path.is_file(), source["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == source["sha256"], source["path"]


def test_validation_comparison_matches_committed_sources() -> None:
    manifest = _load_json("reports/phase5/results_manifest.json")
    scorecard = {
        row["model"]: row for row in _load_csv("reports/metrics/model_scorecard.csv")
    }
    comparison = {
        row["model"]: row for row in manifest["validation"]["model_comparison"]
    }
    source_names = {
        "Dummy prior": "dummy_prior",
        "Logistic": "logistic_baseline",
        "Default LightGBM": "lightgbm_baseline",
    }
    for display_name, source_name in source_names.items():
        source = scorecard[source_name]
        frozen = comparison[display_name]
        _assert_close(frozen["average_precision"], float(source["average_precision"]))
        _assert_close(frozen["lift_at_1pct"], float(source["expected_lift_at_1pct"]))

    registry = _load_json("reports/metrics/regularized_lightgbm_registry.json")
    source_r4 = next(
        row
        for row in registry["runs"]
        if row["name"] == "lgbm_r4_stochastic_regularized"
    )
    frozen_r4 = comparison["Frozen R4"]
    _assert_close(frozen_r4["average_precision"], source_r4["average_precision"])
    _assert_close(frozen_r4["lift_at_1pct"], source_r4["expected_lift_at_1pct"])
    assert manifest["frozen_model"]["trees"] == source_r4["selected_tree_count"]
    assert manifest["frozen_model"]["source_mlflow_run"] == source_r4["run_id"]


def test_frozen_validation_metrics_match_committed_sources() -> None:
    manifest = _load_json("reports/phase5/results_manifest.json")
    final_metrics = _load_json("reports/final_test/final_test_metrics.json")
    source = final_metrics["validation_benchmark"]
    frozen = manifest["validation"]["frozen_r4"]
    for metric in [
        "average_precision",
        "roc_auc",
        "log_loss",
        "brier_score",
        "expected_lift_at_1pct",
        "weekly_min_expected_lift_at_1pct",
    ]:
        target_name = metric.replace("expected_", "")
        _assert_close(frozen[target_name], source[metric])

    seed_rows = _load_csv("reports/phase3a/r4_seed_stability_scorecard.csv")
    seed_42 = next(row for row in seed_rows if row["seed"] == "42")
    _assert_close(frozen["precision_at_1pct"], float(seed_42["precision_at_1pct"]))
    _assert_close(frozen["recall_at_1pct"], float(seed_42["recall_at_1pct"]))


def test_locked_test_presentation_matches_committed_receipt() -> None:
    manifest = _load_json("reports/phase5/results_manifest.json")
    source = _load_json("reports/final_test/final_test_metrics.json")
    frozen = manifest["locked_final_test"]
    probability = source["test"]["probability"]
    metrics = frozen["metrics"]

    assert frozen["run_id"] == "2163929eb79444a3907508c54be514dc"
    assert frozen["rows"] == probability["validation_rows"]
    assert frozen["positives"] == probability["validation_positives"]
    _assert_close(frozen["prevalence"], probability["validation_positive_rate"])
    for metric in ["average_precision", "roc_auc", "log_loss", "brier_score"]:
        _assert_close(metrics[metric], probability[metric])

    one_percent = next(
        item
        for item in source["test"]["ranking"]["fractions"]
        if item["top_percent"] == 1.0
    )["micro"]
    _assert_close(metrics["precision_at_1pct"], one_percent["deterministic_precision"])
    _assert_close(metrics["recall_at_1pct"], one_percent["deterministic_recall"])
    _assert_close(metrics["lift_at_1pct"], one_percent["deterministic_lift"])
    assert metrics["selected_at_1pct"] == one_percent["selected_count"]
    assert (
        metrics["purchasers_captured_at_1pct"]
        == one_percent["deterministic_true_positives"]
    )

    weekly_rows = _load_csv("reports/final_test/final_test_weekly_metrics.csv")
    weekly_lifts = [float(row["deterministic_lift"]) for row in weekly_rows]
    _assert_close(metrics["weekly_min_lift_at_1pct"], min(weekly_lifts))
    _assert_close(metrics["weekly_max_lift_at_1pct"], max(weekly_lifts))


def test_capacity_sensitivity_matches_locked_receipt() -> None:
    manifest = _load_json("reports/phase5/results_manifest.json")
    source = _load_json("reports/final_test/final_test_metrics.json")
    source_fractions = {
        item["top_percent"]: item["micro"]
        for item in source["test"]["ranking"]["fractions"]
    }
    for frozen in manifest["locked_final_test"]["capacity_sensitivity"]:
        source_row = source_fractions[frozen["top_percent"]]
        assert frozen["selected"] == source_row["selected_count"]
        assert (
            frozen["purchasers_captured"] == source_row["deterministic_true_positives"]
        )
        _assert_close(frozen["precision"], source_row["deterministic_precision"])
        _assert_close(frozen["recall"], source_row["deterministic_recall"])
        _assert_close(frozen["lift"], source_row["deterministic_lift"])


def test_generalization_changes_match_locked_receipt() -> None:
    manifest = _load_json("reports/phase5/results_manifest.json")
    source = _load_json("reports/final_test/final_test_metrics.json")
    frozen = manifest["locked_final_test"]["test_vs_validation"]
    mapping = {
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
        "log_loss": "log_loss",
        "brier_score": "brier_score",
        "lift_at_1pct": "expected_lift_at_1pct",
        "weekly_min_lift_at_1pct": "weekly_min_expected_lift_at_1pct",
    }
    for target, source_name in mapping.items():
        _assert_close(
            frozen[f"{target}_difference"],
            source["test_vs_validation"][f"{source_name}_test_minus_validation"],
        )
        _assert_close(
            frozen[f"{target}_ratio"],
            source["test_vs_validation"][f"{source_name}_test_to_validation_ratio"],
        )


def test_bootstrap_intervals_match_committed_summary() -> None:
    manifest = _load_json("reports/phase5/results_manifest.json")
    source = _load_json("reports/phase3a/paired_cluster_bootstrap_summary.json")
    source_metrics = {row["metric"]: row for row in source["metrics"]}
    name_map = {
        "Average precision": "average_precision",
        "Lift@1%": "lift_at_1pct",
        "Log loss": "log_loss",
        "Brier score": "brier_score",
        "Weekly-min Lift@1%": "weekly_min_lift_at_1pct",
    }
    frozen_bootstrap = manifest["robustness"]["paired_visitor_bootstrap"]
    assert frozen_bootstrap["resamples"] == source["n_resamples"]
    assert frozen_bootstrap["seed"] == source["bootstrap_seed"]
    for frozen in frozen_bootstrap["metrics"]:
        source_row = source_metrics[name_map[frozen["metric"]]]
        _assert_close(frozen["observed"], source_row["observed_delta"])
        _assert_close(frozen["lower"], source_row["percentile_2_5"])
        _assert_close(frozen["upper"], source_row["percentile_97_5"])
        _assert_close(frozen["favorable_fraction"], source_row["favorable_fraction"])
        assert frozen["includes_zero"] is (
            source_row["percentile_2_5"] <= 0 <= source_row["percentile_97_5"]
        )


def test_rolling_weekly_downside_matches_committed_metrics() -> None:
    manifest = _load_json("reports/phase5/results_manifest.json")
    source_rows = _load_csv("reports/phase3a/rolling_origin_weekly_metrics.csv")
    paired: dict[tuple[int, str], dict[str, float]] = defaultdict(dict)
    for row in source_rows:
        key = (int(row["fold_id"]), row["cutoff_date"])
        paired[key][row["model_key"]] = float(row["tie_aware_expected_lift"])

    expected = []
    for (fold, cutoff), values in sorted(paired.items()):
        expected.append(
            {
                "fold": fold,
                "cutoff": cutoff,
                "delta": values["r4"] - values["logistic"],
            }
        )

    frozen = manifest["robustness"]["rolling_origin"]
    assert len(expected) == len(frozen["weekly_lift_at_1pct"]) == 16
    for expected_row, frozen_row in zip(
        expected, frozen["weekly_lift_at_1pct"], strict=True
    ):
        assert frozen_row["fold"] == expected_row["fold"]
        assert frozen_row["cutoff"] == expected_row["cutoff"]
        _assert_close(frozen_row["delta"], expected_row["delta"])
    assert frozen["weekly_r4_higher"] == sum(row["delta"] > 0 for row in expected)
    assert frozen["weekly_equal"] == sum(row["delta"] == 0 for row in expected)
    assert frozen["weekly_r4_lower"] == sum(row["delta"] < 0 for row in expected)


def test_seed_and_slice_support_counts_match_sources() -> None:
    manifest = _load_json("reports/phase5/results_manifest.json")
    seed_comparison = _load_csv(
        "reports/phase3a/r4_seed_stability_logistic_comparison.csv"
    )
    seed_by_metric = {row["metric"]: row for row in seed_comparison}
    frozen_seed = manifest["robustness"]["seed_stability"]
    assert frozen_seed["seeds_better_than_logistic_pooled"] == int(
        seed_by_metric["average_precision"]["r4_seeds_better"]
    )
    assert frozen_seed["seeds_better_than_logistic_weekly_min"] == int(
        seed_by_metric["weekly_min_lift_at_1pct"]["r4_seeds_better"]
    )

    slice_summary = _load_json("reports/phase3a/validation_slice_summary.json")
    frozen_slices = manifest["robustness"]["validation_slices"]
    assert (
        frozen_slices["insufficient_slice_count"]
        == slice_summary["insufficient_positive_support_count"]
    )
    assert frozen_slices["supported_slice_count"] == (
        slice_summary["slice_count"]
        - slice_summary["insufficient_positive_support_count"]
    )
    assert (
        frozen_slices["minimum_positives_for_strong_conclusion"]
        == (slice_summary["minimum_positives_for_strong_conclusion"])
    )


def test_figures_are_current_accessible_svg() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/build_phase5_results.py"),
            "--repo-root",
            str(ROOT),
            "--check",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "PHASE5_RESULTS_FIGURES=PASS" in completed.stdout

    for name in [
        "validation-model-comparison.svg",
        "bootstrap-uncertainty.svg",
        "rolling-weekly-lift-delta.svg",
    ]:
        root = ET.parse(FIGURE_DIR / name).getroot()
        namespace = {"svg": "http://www.w3.org/2000/svg"}
        title = root.find("svg:title", namespace)
        description = root.find("svg:desc", namespace)
        assert title is not None and title.text
        assert description is not None and len(description.text or "") >= 80
        assert root.attrib["role"] == "img"
        assert root.attrib["aria-labelledby"] == "chart-title chart-description"


def test_document_preserves_required_unfavorable_findings() -> None:
    document = DOCUMENT_PATH.read_text(encoding="utf-8")
    required_text = [
        "−16.09%",
        "−18.52%",
        "2 lower",
        "Only seed 42 exceeded",
        "AP point estimate and",
        "interval includes zero",
        "Mobile",
        "13",
        "propensity, not uplift",
        "No mature production labels",
    ]
    for text in required_text:
        assert text in document

    normalized = " ".join(document.lower().split())
    assert "/Users/" not in document
    assert "fully production deployed" not in normalized
    assert "causal impact" in normalized
    assert "does not report" in normalized


def test_document_relative_links_exist() -> None:
    document = DOCUMENT_PATH.read_text(encoding="utf-8")
    relative_targets = [
        "../assets/results/validation-model-comparison.svg",
        "../assets/results/bootstrap-uncertainty.svg",
        "../assets/results/rolling-weekly-lift-delta.svg",
        "../../reports/phase5/results_manifest.json",
        "../phases/phase-5-evidence-map.md",
        "../phases/phase-3-closeout.md",
        "../phases/phase-3a-closeout.md",
    ]
    for target in relative_targets:
        assert target in document
        assert (DOCUMENT_PATH.parent / target).resolve().is_file()
