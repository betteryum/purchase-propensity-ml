#!/usr/bin/env python3
"""Build and verify the Phase 5 model-card evidence manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/phase5/model_card_manifest.json"
SOURCE_COMMIT = "b9170ff29456f315cab925f54b83e01afab6fad7"

SOURCE_HASHES = {
    "configs/feature_contract.yaml": "38d89fb1f12e7a3cc9e178913ff870bb157707c4633ebda1ccf403ce3dcf8783",
    "configs/phase3_final_selection.yaml": "7afe88d0f7f4f2a0f19df241fbbbf34e49e029efc34344f50ee528b7ecc6492f",
    "configs/phase4_artifact.yaml": "f1186b17be3bce852652faabec1e580bbdc7a41b4b42618500b1524481f82f8f",
    "configs/phase4_monitoring.yaml": "76128378e4f6b543e4ce81ab529a570174df04ce70fd1882b0f5b6f9927e929f",
    "configs/phase4_reproduction.yaml": "013ff4bcffabd278147349d940c9a568271a4ba8491a7ebbaeb59924a56dc9db",
    "configs/phase4_scoring.yaml": "073d75c32453839833531b1a4c4e41a2ecbe5c58a157426cad825464d2a35a00",
    "configs/phase4_training.yaml": "173be3084f81a15c99c7835533e86a2ac80b3a04926916790ace58fed1cfaffb",
    "docs/phases/phase-3a-closeout.md": "76d12137f3b6ce2deb5e3a7c1bafddc98f253446a4e9d5ea103a982e4ffc7e2c",
    "docs/phases/phase-4-closeout.md": "917ed8141b6a277b537b97e16fffd8895932d5950fa6abee3a0b4ef3a1fa03b9",
    "docs/phases/phase-5-evidence-map.md": "95097290cf4d15425d5ef294efbaf6c9ba62b8cad68769a5ffd26e3802fcbc53",
    "docs/portfolio/architecture.md": "58c2b012ff6e07b6695cd2dfde5d2749428fc2e33b0974201557fc6ad05f5b9e",
    "docs/portfolio/limitations-and-ethics.md": "9d37ec2d86c09bbc6025708f02bf9936517beb97fdce727907d738ad9681d02d",
    "docs/portfolio/results-and-uncertainty.md": "10855dcf9f0b91cd0bbea7c882d96df78f84bbac9a398f67af581640136fe6af",
    "docs/prediction_contract.md": "29dc3508f944fd96f218789983b93c8a18f19723d23ca45c37785ae5776e0d62",
    "reports/phase4/artifact_receipt.json": "842b73f589a37363fa8dc38b723274d41073f6cd28d255a775f69c7793cb17d7",
    "reports/phase4/batch_scoring_receipt.json": "590a362902b4c762049800490996875557ac9c22262d513587a2c547d4c8af2c",
    "reports/phase4/clean_environment_receipt.json": "1e7112f6d0970b461e72139e8f5f966b78e4156aaf3c0aec7b8161c124f58285",
    "reports/phase4/monitoring_receipt.json": "94fd59f6bf3fdf4d9fcb85add237acbc1e41904c6c067448e893953fd0dd6654",
    "reports/phase4/prediction_table_receipt.json": "d34f4aadf3ee2a2c327a0b506c31b095690cf93e4fcc68e9a00f68d32449da2e",
    "reports/phase4/training_receipt.json": "ffab46863a0edfd63948d2b6c482025090a37584b763ef2154d761920185e71b",
    "reports/phase5/architecture_manifest.json": "9a43502f66e13c6699d6a4d128f4a8bacd8197b9719a1a8e00508a5b9fbb2e84",
    "reports/phase5/limitations_manifest.json": "67484706ddfba8b7a8bf4394f9e210ad01b00ff678bbcd2b2508e7cf3ffe245d",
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
    """Verify that all model-card claims use the accepted committed evidence."""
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
    """Return the deterministic Issue #39 model-card manifest."""
    return {
        "protocol_version": "phase5-model-card-v1",
        "issue": 39,
        "source_commit": SOURCE_COMMIT,
        "purpose": "transparent_model_reporting_from_frozen_evidence",
        "boundaries": {
            "test_accessed": False,
            "evaluation_claim_added": False,
            "model_changed": False,
            "features_changed": False,
            "threshold_selected": False,
            "external_system_write": False,
            "production_deployment_claimed": False,
        },
        "model": {
            "name": "lgbm_r4_stochastic_regularized",
            "family": "LightGBM",
            "objective": "binary_purchase_propensity",
            "seed": 42,
            "trees": 168,
            "representation": "mixed_7_day_and_30_day_features",
            "probability_representation": "raw_uncalibrated",
            "source_mlflow_run": "85a0150d05bf4961a892b1379bdc88b0",
            "selection_decision_run": "6975f1898cd94aeaae9b142b3defc623",
            "locked_test_run": "2163929eb79444a3907508c54be514dc",
        },
        "prediction_contract": {
            "unit": "one_eligible_visitor_at_one_weekly_cutoff",
            "identifier": "anonymous_browser_level_fullVisitorId",
            "cadence": "weekly",
            "observation": "mixed_7_day_and_30_day_history",
            "availability_gap": "exclude_calendar_day_immediately_before_cutoff",
            "label": "purchase_in_half_open_14_day_window",
            "selection_metric": "validation_average_precision",
            "operational_metric": "within_cutoff_lift_at_1pct",
        },
        "data": {
            "modeling_rows": 2841748,
            "modeling_positives": 4938,
            "train": {"rows": 2216532, "positives": 3635},
            "validation": {"rows": 205112, "positives": 403, "cutoffs": 4},
            "purged": {"rows": 161097, "positives": 349},
            "locked_test": {
                "rows": 259007,
                "positives": 551,
                "cutoffs": 5,
                "status": "consumed_once",
            },
            "phase4_fit": {"rows": 2421644, "positives": 4038},
        },
        "evaluation": {
            "validation": {
                "average_precision": 0.06340404596223133,
                "roc_auc": 0.9469331803529568,
                "log_loss": 0.010212281227382597,
                "brier_score": 0.0018949836416490848,
                "precision_at_1pct": 0.05893813930832927,
                "recall_at_1pct": 0.3002481389578164,
                "lift_at_1pct": 29.997785461158156,
                "weekly_min_lift_at_1pct": 24.72434017595308,
            },
            "locked_test": {
                "average_precision": 0.05320054548777601,
                "roc_auc": 0.9506653556282887,
                "log_loss": 0.010914654744379007,
                "brier_score": 0.0020626974007493175,
                "precision_at_1pct": 0.062114197530864196,
                "recall_at_1pct": 0.29219600725952816,
                "lift_at_1pct": 29.19780055754328,
                "weekly_min_lift_at_1pct": 20.146,
                "selected_at_1pct": 2592,
                "purchasers_captured_at_1pct": 161,
            },
        },
        "robustness_limitations": [
            "two_of_sixteen_rolling_weeks_lower_than_logistic",
            "weekly_min_lift_seed_sensitivity",
            "bootstrap_average_precision_interval_includes_zero",
            "bootstrap_brier_interval_includes_zero",
            "bootstrap_weekly_min_lift_interval_includes_zero",
            "mobile_slice_has_thirteen_positives",
            "tablet_slice_has_zero_positives",
            "unknown_device_slice_is_empty",
        ],
        "intended_use": [
            "weekly_within_cutoff_ranking",
            "human_reviewed_capacity_limited_marketing_shortlist",
            "offline_batch_engineering_demonstration",
        ],
        "out_of_scope": [
            "uplift_or_causal_targeting",
            "high_impact_eligibility_decisions",
            "real_time_scoring",
            "verified_person_or_household_identity",
            "demographic_fairness_claim",
            "automatic_retraining_promotion_or_rollback",
            "new_decision_from_consumed_locked_test",
        ],
        "deployment_candidate": {
            "status": "packaged_not_fully_production_deployed",
            "training_run": "36408006d5684d9c88f0db4fd748dfd6",
            "artifact_run": "bfb130e4d930436ebeacd0404874e409",
            "artifact_format": "phase4-unified-artifact-v1",
            "artifact_sha256": "4e82e81d67d856ca8fc14506c7fc8723caa96a4eb39e0ea2ef341b7f8478c704",
            "raw_features": 24,
            "transformed_features": 186,
            "evaluation_claim": False,
            "persistence_security": "trusted_hash_verified_source_and_compatible_environment_required",
        },
        "monitoring": {
            "current_scope": "pre_label_only",
            "recorded_checks": {"pass": 50, "warning": 0, "fail": 0},
            "delayed_performance": "pending_labels",
            "evaluation_performed": False,
            "future_policy": "report_only_until_thresholds_are_approved",
        },
        "official_references": [
            {
                "title": "Model Cards for Model Reporting",
                "url": "https://research.google/pubs/model-cards-for-model-reporting/",
                "use": "structure provenance, use, evaluation, subgroup evidence, ethics, and caveats",
            },
            {
                "title": "NIST AI RMF Map",
                "url": "https://airc.nist.gov/airmf-resources/playbook/map/",
                "use": "document purpose, users, assumptions, proxies, lineage, impacts, and misuse",
            },
            {
                "title": "NIST AI RMF Measure",
                "url": "https://airc.nist.gov/airmf-resources/playbook/measure/",
                "use": "document generalization, fairness, privacy, monitoring, and response limits",
            },
            {
                "title": "scikit-learn model persistence",
                "url": "https://scikit-learn.org/stable/model_persistence.html",
                "use": "state joblib trust and version-compatibility constraints",
            },
            {
                "title": "LightGBM parameters",
                "url": "https://lightgbm.readthedocs.io/en/stable/Parameters.html",
                "use": "scope deterministic CPU training and force_col_wise",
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
            raise SystemExit("PHASE5_MODEL_CARD_MANIFEST=FAIL")
        print(f"verified_source_hashes={len(SOURCE_HASHES)}")
        print("PHASE5_MODEL_CARD_MANIFEST=PASS")
        return

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(expected, encoding="utf-8")
    print(f"wrote={OUTPUT.relative_to(ROOT)}")
    print(f"verified_source_hashes={len(SOURCE_HASHES)}")


if __name__ == "__main__":
    main()
