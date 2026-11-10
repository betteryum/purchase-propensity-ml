#!/usr/bin/env python3
"""Build and verify the Phase 5 recruiter-facing README manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
OUTPUT = ROOT / "reports/phase5/readme_manifest.json"
SOURCE_COMMIT = "d1c31670d5382a16d03ba0c252d493bc7b7bfc88"
README_SHA256 = "51e41b433eb8e6bf218fb0237f71fbfa51a127d2920bd99accdff6ed4799096c"

SOURCE_HASHES = {
    ".github/workflows/ci.yml": "dcdd226b61307882e48537d5963fa626f414a118f6156c1c04aa73eafc2f1d0c",
    "docs/assets/architecture/batch-system-architecture.svg": "e947a39ca6316bbcb2cb9b1d002a373ba41f1b5482c076ba2d49cda33c898050",
    "docs/assets/results/validation-model-comparison.svg": "0e6ac0e4936f02f5c12c8e6bb190d42c82be7706e6787419511374f03ad90623",
    "docs/phases/phase-1-closeout.md": "7b3947cf18b6f94f117e4c326266aa7100f5eba4799605f56e0c922865ff567a",
    "docs/phases/phase-3-closeout.md": "9845accebf5c6e6d4d3cf313ce1bba2efafad76074bc6271af09c1948dab2469",
    "docs/phases/phase-3a-closeout.md": "76d12137f3b6ce2deb5e3a7c1bafddc98f253446a4e9d5ea103a982e4ffc7e2c",
    "docs/phases/phase-4-closeout.md": "917ed8141b6a277b537b97e16fffd8895932d5950fa6abee3a0b4ef3a1fa03b9",
    "docs/phases/phase-5-evidence-map.md": "95097290cf4d15425d5ef294efbaf6c9ba62b8cad68769a5ffd26e3802fcbc53",
    "docs/portfolio/architecture.md": "58c2b012ff6e07b6695cd2dfde5d2749428fc2e33b0974201557fc6ad05f5b9e",
    "docs/portfolio/limitations-and-ethics.md": "9d37ec2d86c09bbc6025708f02bf9936517beb97fdce727907d738ad9681d02d",
    "docs/portfolio/model-card.md": "29df1eb4b1b428e0aef341802c9fe3d122b7cda05bae106ef292e7f6e4b188a1",
    "docs/portfolio/results-and-uncertainty.md": "10855dcf9f0b91cd0bbea7c882d96df78f84bbac9a398f67af581640136fe6af",
    "docs/prediction_contract.md": "29dc3508f944fd96f218789983b93c8a18f19723d23ca45c37785ae5776e0d62",
    "pyproject.toml": "58f745615767edba9c28004f0c18e2af8c64ccb51a15f2f5b4c8139bb5ff0360",
    "reports/phase5/architecture_manifest.json": "9a43502f66e13c6699d6a4d128f4a8bacd8197b9719a1a8e00508a5b9fbb2e84",
    "reports/phase5/limitations_manifest.json": "67484706ddfba8b7a8bf4394f9e210ad01b00ff678bbcd2b2508e7cf3ffe245d",
    "reports/phase5/model_card_manifest.json": "f500230beed4c8aa818d41f2d36c4e2480c21c5246f9ee1f10e20c23a032fade",
    "reports/phase5/results_manifest.json": "2f4fd71f1f9e8577a9e38d46dcb309b9829c1dd06943d25f4ff862188a782220",
    "scripts/quality_gate.sh": "e0480f32d5d07c023404e9d88695c7b66d14de724430aa2e577c12b20c7be742",
}


def sha256(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sources() -> None:
    """Confirm that README claims still point to accepted committed evidence."""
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
    if not README.is_file():
        failures.append("missing README.md")
    elif sha256(README) != README_SHA256:
        failures.append(
            f"README hash mismatch: expected {README_SHA256}, observed {sha256(README)}"
        )
    if failures:
        raise SystemExit("\n".join(failures))


def build_manifest() -> dict[str, object]:
    """Return the deterministic Issue #36 README manifest."""
    return {
        "protocol_version": "phase5-readme-v1",
        "issue": 36,
        "source_commit": SOURCE_COMMIT,
        "purpose": "recruiter_first_evidence_navigation",
        "readme_sha256": README_SHA256,
        "boundaries": {
            "test_accessed": False,
            "evaluation_claim_added": False,
            "model_changed": False,
            "features_changed": False,
            "threshold_selected": False,
            "external_system_write": False,
            "production_deployment_claimed": False,
        },
        "audiences": [
            "recruiter",
            "hiring_manager",
            "technical_interviewer",
            "engineer_reproducing_software_checks",
        ],
        "information_architecture": [
            "value_and_claim_boundary",
            "project_at_a_glance",
            "business_and_prediction_contract",
            "project_evolution",
            "results",
            "phase3a_robustness_and_uncertainty",
            "system_architecture",
            "software_reproduction",
            "repository_navigation",
            "limitations_and_responsible_use",
            "project_status",
        ],
        "frozen_model": {
            "name": "lgbm_r4_stochastic_regularized",
            "family": "LightGBM",
            "seed": 42,
            "trees": 168,
            "representation": "mixed_7_day_and_30_day_features",
            "probability_representation": "raw_uncalibrated",
        },
        "locked_test": {
            "status": "consumed_once",
            "rows": 259007,
            "positives": 551,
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
        "phase3a_summary": {
            "rolling_weeks": {"higher": 13, "equal": 1, "lower": 2},
            "seed_stability": {
                "average_precision_cv_pct": 1.56,
                "lift_at_1pct_cv_pct": 1.41,
                "weekly_min_lift_cv_pct": 7.13,
                "seeds_beating_logistic_on_weekly_min_lift": 1,
            },
            "bootstrap": {
                "resamples": 2000,
                "cluster_unit": "visitor_id",
                "lift_difference_95pct": [0.958, 8.577],
                "ap_interval_includes_zero": True,
                "brier_interval_includes_zero": True,
                "weekly_min_lift_interval_includes_zero": True,
            },
            "unsupported_slices": {
                "mobile_positives": 13,
                "tablet_positives": 0,
                "unknown_rows": 0,
            },
        },
        "engineering_summary": {
            "scope": "production_style_batch_pipeline",
            "batch_rows": 59752,
            "batch_selected_at_1pct": 598,
            "monitoring": {
                "current_scope": "pre_label_only",
                "checks_passed": 50,
                "warnings": 0,
                "failures": 0,
                "delayed_performance": "pending_labels",
            },
            "clean_reproduction": {
                "python": "3.11.18",
                "repository_tests_at_recorded_run": 218,
                "integration_tests": 1,
                "resolved_packages": 108,
            },
        },
        "visuals": [
            {
                "path": "docs/assets/results/validation-model-comparison.svg",
                "purpose": "show_validation_only_model_selection",
                "text_equivalent": "docs/portfolio/results-and-uncertainty.md",
            },
            {
                "path": "docs/assets/architecture/batch-system-architecture.svg",
                "purpose": "show_implemented_and_future_batch_system_boundaries",
                "text_equivalent": "docs/portfolio/architecture.md",
            },
        ],
        "navigation": {
            "results": "docs/portfolio/results-and-uncertainty.md",
            "architecture": "docs/portfolio/architecture.md",
            "model_card": "docs/portfolio/model-card.md",
            "limitations": "docs/portfolio/limitations-and-ethics.md",
            "phase3a": "docs/phases/phase-3a-closeout.md",
            "phase4": "docs/phases/phase-4-closeout.md",
            "evidence_map": "docs/phases/phase-5-evidence-map.md",
        },
        "official_references": [
            {
                "title": "GitHub: About READMEs",
                "url": "https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes",
                "use": "prioritize project value, use, getting started, help, and relative navigation",
            },
            {
                "title": "scikit-learn README",
                "url": "https://github.com/scikit-learn/scikit-learn/blob/main/README.rst",
                "use": "separate concise overview, installation, testing, and important links",
            },
            {
                "title": "MLflow README",
                "url": "https://github.com/mlflow/mlflow/blob/master/README.md",
                "use": "lead with value and give a short runnable path before deeper documentation",
            },
            {
                "title": "Google Model Card Toolkit README",
                "url": "https://github.com/tensorflow/model-card-toolkit/blob/main/README.md",
                "use": "route detailed model context, use boundaries, and accountability to dedicated documentation",
            },
            {
                "title": "Google developer documentation style guide",
                "url": "https://developers.google.com/style/highlights",
                "use": "use direct, reader-oriented, concise technical language",
            },
            {
                "title": "W3C complex images guidance",
                "url": "https://www.w3.org/WAI/tutorials/images/complex/",
                "use": "pair complex figures with descriptive alt text and nearby text equivalents",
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
        help="verify sources, README bytes, and the committed deterministic manifest",
    )
    args = parser.parse_args()

    verify_sources()
    expected = render_manifest()
    if args.check:
        if not OUTPUT.is_file():
            raise SystemExit(f"missing manifest: {OUTPUT.relative_to(ROOT)}")
        if OUTPUT.read_text(encoding="utf-8") != expected:
            raise SystemExit("PHASE5_README_MANIFEST=FAIL")
        print(f"verified_source_hashes={len(SOURCE_HASHES)}")
        print("PHASE5_README_MANIFEST=PASS")
        return

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(expected, encoding="utf-8")
    print(f"wrote={OUTPUT.relative_to(ROOT)}")
    print(f"verified_source_hashes={len(SOURCE_HASHES)}")


if __name__ == "__main__":
    main()
