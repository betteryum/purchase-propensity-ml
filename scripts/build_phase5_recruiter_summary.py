#!/usr/bin/env python3
"""Build and verify the Phase 5 recruiter-summary evidence manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = ROOT / "docs/portfolio/recruiter-summary.md"
OUTPUT = ROOT / "reports/phase5/recruiter_summary_manifest.json"
SOURCE_COMMIT = "83c9c565030ace4f3326fe98c703ecc87f743720"
DOCUMENT_SHA256 = "16579b04e2de781cac615af6d6eb1b885250419fd405621f1835261d798db409"

SOURCE_HASHES = {
    "README.md": "5153c50bcebb7666cd9306398828e6e7b7e182e3fc56e524e08c34db1dd665e9",
    "docs/phases/phase-3a-closeout.md": "76d12137f3b6ce2deb5e3a7c1bafddc98f253446a4e9d5ea103a982e4ffc7e2c",
    "docs/phases/phase-4-closeout.md": "917ed8141b6a277b537b97e16fffd8895932d5950fa6abee3a0b4ef3a1fa03b9",
    "docs/phases/phase-5-evidence-map.md": "95097290cf4d15425d5ef294efbaf6c9ba62b8cad68769a5ffd26e3802fcbc53",
    "docs/portfolio/architecture.md": "58c2b012ff6e07b6695cd2dfde5d2749428fc2e33b0974201557fc6ad05f5b9e",
    "docs/portfolio/limitations-and-ethics.md": "9d37ec2d86c09bbc6025708f02bf9936517beb97fdce727907d738ad9681d02d",
    "docs/portfolio/model-card.md": "29df1eb4b1b428e0aef341802c9fe3d122b7cda05bae106ef292e7f6e4b188a1",
    "docs/portfolio/results-and-uncertainty.md": "10855dcf9f0b91cd0bbea7c882d96df78f84bbac9a398f67af581640136fe6af",
    "reports/phase5/architecture_manifest.json": "9a43502f66e13c6699d6a4d128f4a8bacd8197b9719a1a8e00508a5b9fbb2e84",
    "reports/phase5/limitations_manifest.json": "67484706ddfba8b7a8bf4394f9e210ad01b00ff678bbcd2b2508e7cf3ffe245d",
    "reports/phase5/model_card_manifest.json": "f500230beed4c8aa818d41f2d36c4e2480c21c5246f9ee1f10e20c23a032fade",
    "reports/phase5/readme_manifest.json": "ddeb616c60c13608c2449842f4640d098328d1991a042988fa2bb9c12557bc38",
    "reports/phase5/results_manifest.json": "2f4fd71f1f9e8577a9e38d46dcb309b9829c1dd06943d25f4ff862188a782220",
}


def sha256(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sources() -> None:
    """Verify the accepted evidence and the recruiter-summary bytes."""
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
    if not DOCUMENT.is_file():
        failures.append("missing docs/portfolio/recruiter-summary.md")
    elif sha256(DOCUMENT) != DOCUMENT_SHA256:
        failures.append(
            "recruiter summary hash mismatch: "
            f"expected {DOCUMENT_SHA256}, observed {sha256(DOCUMENT)}"
        )
    if failures:
        raise SystemExit("\n".join(failures))


def build_manifest() -> dict[str, object]:
    """Return the deterministic Issue #42 recruiter-summary manifest."""
    return {
        "protocol_version": "phase5-recruiter-summary-v1",
        "issue": 42,
        "source_commit": SOURCE_COMMIT,
        "purpose": "nontechnical_recruiter_and_hiring_manager_brief",
        "document_sha256": DOCUMENT_SHA256,
        "boundaries": {
            "test_accessed": False,
            "evaluation_claim_added": False,
            "model_changed": False,
            "features_changed": False,
            "threshold_selected": False,
            "external_system_write": False,
            "production_deployment_claimed": False,
        },
        "audience": {
            "primary": ["recruiter", "hiring_manager"],
            "assumed_repository_knowledge": "none",
            "scan_target_seconds": 90,
            "detail_route": "README.md",
        },
        "content_contract": [
            "project_summary",
            "business_relevance",
            "phase1_to_phase4_ownership",
            "evidence_at_a_glance",
            "skills_demonstrated",
            "responsible_scope",
            "evidence_navigation",
        ],
        "headline_evidence": {
            "modeling_rows": 2841748,
            "locked_test_rows": 259007,
            "locked_test_positives": 551,
            "selected_at_1pct": 2592,
            "purchasers_captured_at_1pct": 161,
            "precision_at_1pct": 0.062114197530864196,
            "recall_at_1pct": 0.29219600725952816,
            "lift_at_1pct": 29.19780055754328,
            "average_precision": 0.05320054548777601,
        },
        "robustness_boundaries": [
            "two_of_sixteen_rolling_weeks_lower_than_logistic",
            "bootstrap_average_precision_interval_includes_zero",
            "bootstrap_brier_interval_includes_zero",
            "bootstrap_weekly_min_lift_interval_includes_zero",
            "mobile_slice_has_thirteen_positives",
            "tablet_slice_has_zero_positives",
            "unknown_device_slice_is_empty",
        ],
        "prohibited_claims": [
            "uplift_or_causal_targeting",
            "campaign_roi_proven",
            "fully_production_deployed",
            "real_time_serving",
            "mature_post_label_monitoring",
            "demographic_fairness_established",
            "new_conclusion_from_consumed_locked_test",
        ],
        "separation_from_later_issues": {
            "resume_bullets": "Issue 43",
            "spoken_three_minute_narrative": "Issue 44",
            "technical_interview_questions": "Issue 45",
        },
        "official_references": [
            {
                "title": "Google Technical Writing: Audience",
                "url": "https://developers.google.com/tech-writing/one/audience",
                "use": "match vocabulary and detail to a non-specialist reader",
            },
            {
                "title": "Google Technical Writing: Documents",
                "url": "https://developers.google.com/tech-writing/one/documents",
                "use": "summarize key points first and organize around reader needs",
            },
            {
                "title": "Google developer documentation style guide highlights",
                "url": "https://developers.google.com/style/highlights",
                "use": "use active voice, sentence-case headings, accessible language, and descriptive links",
            },
            {
                "title": "GitHub: About READMEs",
                "url": "https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes",
                "use": "route the recruiter brief to the repository's complete technical entry point",
            },
        ],
        "source_hashes": dict(sorted(SOURCE_HASHES.items())),
    }


def render_manifest() -> str:
    """Serialize the recruiter-summary manifest deterministically."""
    return json.dumps(build_manifest(), indent=2, sort_keys=True) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify sources, document bytes, and the committed manifest",
    )
    args = parser.parse_args()

    verify_sources()
    expected = render_manifest()
    if args.check:
        if not OUTPUT.is_file():
            raise SystemExit(f"missing manifest: {OUTPUT.relative_to(ROOT)}")
        if OUTPUT.read_text(encoding="utf-8") != expected:
            raise SystemExit("PHASE5_RECRUITER_SUMMARY_MANIFEST=FAIL")
        print(f"verified_source_hashes={len(SOURCE_HASHES)}")
        print("PHASE5_RECRUITER_SUMMARY_MANIFEST=PASS")
        return

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(expected, encoding="utf-8")
    print(f"wrote={OUTPUT.relative_to(ROOT)}")
    print(f"verified_source_hashes={len(SOURCE_HASHES)}")


if __name__ == "__main__":
    main()
