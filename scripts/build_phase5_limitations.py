#!/usr/bin/env python3
"""Build and verify the Phase 5 limitations evidence manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/phase5/limitations_manifest.json"
SOURCE_COMMIT = "812b0e0ff1dd8092ffe72c2dbdbc77d3da7f24f5"

SOURCE_HASHES = {
    "configs/phase4_monitoring.yaml": "76128378e4f6b543e4ce81ab529a570174df04ce70fd1882b0f5b6f9927e929f",
    "docs/phases/phase-3a-closeout.md": "76d12137f3b6ce2deb5e3a7c1bafddc98f253446a4e9d5ea103a982e4ffc7e2c",
    "docs/phases/phase-4-closeout.md": "917ed8141b6a277b537b97e16fffd8895932d5950fa6abee3a0b4ef3a1fa03b9",
    "docs/portfolio/architecture.md": "58c2b012ff6e07b6695cd2dfde5d2749428fc2e33b0974201557fc6ad05f5b9e",
    "docs/portfolio/results-and-uncertainty.md": "10855dcf9f0b91cd0bbea7c882d96df78f84bbac9a398f67af581640136fe6af",
    "reports/phase3a/paired_cluster_bootstrap_summary.json": "9166b48bf67e792f5b8a039fc97e58543df73c1a92fe795f221c7caad65ef382",
    "reports/phase3a/validation_slice_summary.json": "79c6086f783d66902e6a1c5cf5fd2532a327e641516cd8ff08a9eb466ff49fda",
    "reports/phase4/monitoring_receipt.json": "94fd59f6bf3fdf4d9fcb85add237acbc1e41904c6c067448e893953fd0dd6654",
    "reports/phase4/monitoring_report.json": "baf05bcfb039856851e36cbe198160a52b2d8ba11d63fac1cdd677dee9eb6c92",
    "reports/phase5/architecture_manifest.json": "9a43502f66e13c6699d6a4d128f4a8bacd8197b9719a1a8e00508a5b9fbb2e84",
    "reports/phase5/results_manifest.json": "2f4fd71f1f9e8577a9e38d46dcb309b9829c1dd06943d25f4ff862188a782220",
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sources() -> None:
    """Verify that the manifest is built from the accepted committed evidence."""
    failures: list[str] = []
    for relative, expected in SOURCE_HASHES.items():
        path = ROOT / relative
        if not path.is_file():
            failures.append(f"missing source: {relative}")
            continue
        observed = sha256(path)
        if observed != expected:
            failures.append(
                f"source hash mismatch: {relative}: expected {expected}, observed {observed}"
            )
    if failures:
        raise SystemExit("\n".join(failures))


def build_manifest() -> dict[str, object]:
    """Return the deterministic Issue #40 manifest."""
    return {
        "protocol_version": "phase5-limitations-v1",
        "issue": 40,
        "source_commit": SOURCE_COMMIT,
        "purpose": "portfolio_documentation_and_future_evidence_contract",
        "boundaries": {
            "test_accessed": False,
            "evaluation_claim_added": False,
            "model_changed": False,
            "features_changed": False,
            "threshold_selected": False,
            "external_system_write": False,
            "production_deployment_claimed": False,
        },
        "current_evidence": [
            {
                "id": "frozen_offline_evaluation",
                "status": "completed",
                "claim": "validation and one-time locked-test estimates are frozen",
            },
            {
                "id": "robustness_and_uncertainty",
                "status": "completed",
                "claim": "temporal, seed, visitor-bootstrap, and predefined-slice audits",
            },
            {
                "id": "production_style_batch_pipeline",
                "status": "implemented_and_demonstrated",
                "claim": "configuration, artifact, deterministic scoring, versioned output, and lineage",
            },
            {
                "id": "pre_label_monitoring",
                "status": "implemented_for_demonstration_batch",
                "claim": "50 checks passed with zero warnings and failures",
            },
            {
                "id": "delayed_performance",
                "status": "pending_labels",
                "claim": "no evaluation performed and no live performance claim",
            },
        ],
        "preserved_limitations": [
            "rare_positive_outcome",
            "approximately_one_year_of_historical_coverage",
            "two_of_sixteen_rolling_weeks_lower_than_logistic",
            "weekly_min_lift_seed_sensitivity",
            "bootstrap_average_precision_interval_includes_zero",
            "bootstrap_brier_interval_includes_zero",
            "bootstrap_weekly_min_lift_interval_includes_zero",
            "mobile_slice_has_thirteen_positives",
            "tablet_slice_has_zero_positives",
            "unknown_device_slice_is_empty",
            "raw_uncalibrated_probabilities",
            "browser_identifier_is_not_person_identity",
            "pseudonymous_behavioral_data_has_privacy_risk",
            "no_protected_class_fairness_evaluation",
            "capacity_allocation_and_feedback_loop_risk",
        ],
        "future_controls": [
            {
                "id": "label_maturity_and_join",
                "status": "not_implemented_data_dependent",
                "requires": [
                    "completed_fourteen_day_outcome_window",
                    "observed_ingestion_delay",
                    "join_completeness_and_duplicate_checks",
                    "immutable_batch_model_artifact_and_cutoff_lineage",
                ],
            },
            {
                "id": "delayed_predictive_performance",
                "status": "not_implemented_data_dependent",
                "minimum_positives": 100,
                "metrics": [
                    "average_precision",
                    "lift_at_1pct",
                    "log_loss",
                    "brier_score",
                    "per_cutoff_lift",
                    "supported_slices",
                ],
                "policy": "report_only_until_thresholds_are_approved",
            },
            {
                "id": "campaign_incrementality_and_roi",
                "status": "not_implemented_requires_randomized_experiment",
                "requires": [
                    "randomized_treatment_and_control",
                    "predefined_estimand_and_analysis_window",
                    "intent_to_treat_analysis",
                    "complete_cost_and_value_data_for_roi",
                ],
            },
            {
                "id": "operational_response",
                "status": "not_implemented",
                "requires": [
                    "approved_thresholds",
                    "alert_owner_and_routing",
                    "pause_or_rollback_procedure",
                    "reviewed_retraining_and_promotion_protocol",
                ],
            },
        ],
        "prohibited_claims": [
            "uplift_or_causal_targeting",
            "incremental_purchase_prediction",
            "live_predictive_performance_monitoring",
            "campaign_roi",
            "demographic_fairness_established",
            "fully_production_deployed",
            "real_time_serving",
            "automatic_retraining_promotion_or_rollback",
            "enterprise_orchestration_or_on_call_response",
            "new_conclusion_from_consumed_locked_test",
        ],
        "official_references": [
            {
                "title": "NIST AI Risk Management Framework 1.0",
                "url": "https://doi.org/10.6028/NIST.AI.100-1",
                "use": "document context, generalization limits, privacy, fairness, and risk ownership",
            },
            {
                "title": "NIST AI RMF Core",
                "url": "https://airc.nist.gov/airmf-resources/airmf/5-sec-core/",
                "use": "track risks and future controls even when metrics are unavailable",
            },
            {
                "title": "NIST Privacy Framework",
                "url": "https://www.nist.gov/privacy-framework/privacy-framework",
                "use": "treat behavioral-data processing as privacy-risk management",
            },
            {
                "title": "Model Cards for Model Reporting",
                "url": "https://research.google/pubs/model-cards-for-model-reporting/",
                "use": "structure intended use, evaluation conditions, subgroup support, and limitations",
            },
            {
                "title": "Google Cloud high-quality predictive ML guidance",
                "url": "https://cloud.google.com/architecture/guidelines-for-developing-high-quality-ml-solutions",
                "use": "separate drift from ground-truth performance and specify delayed label joins",
            },
            {
                "title": "Google Cloud MLOps continuous delivery and automation",
                "url": "https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning",
                "use": "separate CI from absent scheduling, deployment, continuous training, and rollback",
            },
            {
                "title": "Online Experimentation at Microsoft",
                "url": "https://www.microsoft.com/en-us/research/publication/online-experimentation-at-microsoft/",
                "use": "require randomized control for causal campaign impact",
            },
        ],
        "source_hashes": dict(sorted(SOURCE_HASHES.items())),
    }


def render_manifest() -> str:
    """Serialize the manifest deterministically."""
    return json.dumps(build_manifest(), indent=2, sort_keys=True) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify sources and confirm the committed manifest is deterministic",
    )
    args = parser.parse_args()

    verify_sources()
    expected = render_manifest()
    if args.check:
        if not OUTPUT.is_file():
            raise SystemExit(f"missing manifest: {OUTPUT.relative_to(ROOT)}")
        if OUTPUT.read_text(encoding="utf-8") != expected:
            raise SystemExit("PHASE5_LIMITATIONS_MANIFEST=FAIL")
        print(f"verified_source_hashes={len(SOURCE_HASHES)}")
        print("PHASE5_LIMITATIONS_MANIFEST=PASS")
        return

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(expected, encoding="utf-8")
    print(f"wrote={OUTPUT.relative_to(ROOT)}")
    print(f"verified_source_hashes={len(SOURCE_HASHES)}")


if __name__ == "__main__":
    main()
