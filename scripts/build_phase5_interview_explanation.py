#!/usr/bin/env python3
"""Build and verify the Phase 5 interview-explanation evidence manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = ROOT / "docs/portfolio/three-minute-interview-explanation.md"
OUTPUT = ROOT / "reports/phase5/interview_explanation_manifest.json"
SOURCE_COMMIT = "8d576e4b5da5da1ad33871f9fb80594586dc2ebf"
DOCUMENT_SHA256 = "81bc167d55b03bc2e516c5685e95977ebdd9f00be06783db0562edf91085eda0"

SOURCE_HASHES = {
    "README.md": "5153c50bcebb7666cd9306398828e6e7b7e182e3fc56e524e08c34db1dd665e9",
    "docs/phases/phase-3a-closeout.md": "76d12137f3b6ce2deb5e3a7c1bafddc98f253446a4e9d5ea103a982e4ffc7e2c",
    "docs/phases/phase-4-closeout.md": "917ed8141b6a277b537b97e16fffd8895932d5950fa6abee3a0b4ef3a1fa03b9",
    "docs/phases/phase-5-evidence-map.md": "95097290cf4d15425d5ef294efbaf6c9ba62b8cad68769a5ffd26e3802fcbc53",
    "docs/portfolio/architecture.md": "58c2b012ff6e07b6695cd2dfde5d2749428fc2e33b0974201557fc6ad05f5b9e",
    "docs/portfolio/limitations-and-ethics.md": "9d37ec2d86c09bbc6025708f02bf9936517beb97fdce727907d738ad9681d02d",
    "docs/portfolio/model-card.md": "29df1eb4b1b428e0aef341802c9fe3d122b7cda05bae106ef292e7f6e4b188a1",
    "docs/portfolio/recruiter-summary.md": "16579b04e2de781cac615af6d6eb1b885250419fd405621f1835261d798db409",
    "docs/portfolio/results-and-uncertainty.md": "10855dcf9f0b91cd0bbea7c882d96df78f84bbac9a398f67af581640136fe6af",
    "docs/portfolio/resume-bullets.md": "c83d5ecc42e274e60ce017cac9af6689d9eefabe38762aa7061c73ba58bf1b43",
    "reports/phase5/architecture_manifest.json": "9a43502f66e13c6699d6a4d128f4a8bacd8197b9719a1a8e00508a5b9fbb2e84",
    "reports/phase5/limitations_manifest.json": "67484706ddfba8b7a8bf4394f9e210ad01b00ff678bbcd2b2508e7cf3ffe245d",
    "reports/phase5/model_card_manifest.json": "f500230beed4c8aa818d41f2d36c4e2480c21c5246f9ee1f10e20c23a032fade",
    "reports/phase5/readme_manifest.json": "ddeb616c60c13608c2449842f4640d098328d1991a042988fa2bb9c12557bc38",
    "reports/phase5/recruiter_summary_manifest.json": "e8e6403a06171cca5424acd74778d19af22327c103a67be8afc3e14b7652a7d6",
    "reports/phase5/results_manifest.json": "2f4fd71f1f9e8577a9e38d46dcb309b9829c1dd06943d25f4ff862188a782220",
    "reports/phase5/resume_bullets_manifest.json": "cb7c1181f397a539c7134325f31f016be295ae7a314da86fd59cf2b9be54efc5",
}


def sha256(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def section_text(start: str, end: str) -> str:
    """Return one document section without its heading boundaries."""
    text = DOCUMENT.read_text(encoding="utf-8")
    return text.split(start, 1)[1].split(end, 1)[0]


def spoken_word_count(start: str, end: str) -> int:
    """Count spoken words, excluding Markdown headings."""
    text = section_text(start, end)
    text = re.sub(r"^#{1,6} .*$", "", text, flags=re.MULTILINE)
    return len(re.findall(r"\b[\w@×%.-]+\b", text))


def verify_sources() -> None:
    """Verify accepted evidence and interview-document bytes."""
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
        failures.append("missing docs/portfolio/three-minute-interview-explanation.md")
    elif sha256(DOCUMENT) != DOCUMENT_SHA256:
        failures.append(
            "interview explanation hash mismatch: "
            f"expected {DOCUMENT_SHA256}, observed {sha256(DOCUMENT)}"
        )
    if failures:
        raise SystemExit("\n".join(failures))


def build_manifest() -> dict[str, object]:
    """Return the deterministic Issue #44 interview manifest."""
    return {
        "protocol_version": "phase5-interview-explanation-v1",
        "issue": 44,
        "source_commit": SOURCE_COMMIT,
        "purpose": "spoken_project_explanation_for_data_and_ml_interviews",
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
        "delivery_contract": {
            "three_minute_word_count": spoken_word_count(
                "## Three-minute version", "## 60-second version"
            ),
            "sixty_second_word_count": spoken_word_count(
                "## 60-second version", "## Role-specific emphasis"
            ),
            "practice_pace_words_per_minute": [130, 150],
            "timed_segments": 6,
            "role_variants": [
                "data_scientist",
                "product_data_scientist",
                "machine_learning_engineer",
            ],
        },
        "narrative_order": [
            "decision_and_prediction_contract",
            "leakage_safe_data_design",
            "validation_selection_and_locked_result",
            "robustness_and_uncertainty",
            "engineering_delivery",
            "accurate_conclusion_and_handoff",
        ],
        "verified_spoken_claims": {
            "modeling_rows_display": "2.84 million",
            "locked_test_positives": 551,
            "purchasers_captured_at_1pct": 161,
            "precision_at_1pct_display": "6.21%",
            "overall_purchase_rate_display": "0.213%",
            "lift_at_1pct_display": "29.20 times",
            "validation_to_test_ap_change_display": "-16.09%",
            "rolling_weeks_lower_than_logistic": 2,
            "rolling_weeks_total": 16,
            "training_seeds": 5,
            "visitor_bootstrap_resamples": 2000,
        },
        "claim_boundaries": [
            "propensity_not_uplift_or_causal",
            "lift_not_incremental_purchases",
            "production_style_not_live_company_system",
            "pre_label_monitoring_not_live_predictive_performance",
            "locked_test_not_reopened",
            "mixed_robustness_evidence_retained",
        ],
        "separation_from_next_issue": {"technical_interview_question_bank": "Issue 45"},
        "official_references": [
            {
                "title": "MIT Interview Primer",
                "url": "https://capd.mit.edu/resources/interview-primer/",
                "use": "keep introductory responses concise, relevant, and matched to interviewer needs",
            },
            {
                "title": "Harvard Interviewing Guidance",
                "url": "https://careerservices.fas.harvard.edu/resources/interviewing/",
                "use": "communicate competencies clearly and concisely",
            },
            {
                "title": "MIT STAR Interview Guidance",
                "url": "https://capd.mit.edu/resources/the-star-method-for-behavioral-interviews/",
                "use": "practice a structure without memorizing an unnatural script",
            },
            {
                "title": "MIT: Seven Data Science Skills and How to Show Them",
                "url": "https://capd.mit.edu/blog/2021/06/17/7-skills-you-need-to-succeed-in-data-science-and-how-to-show-them-off-in-a-job-search/",
                "use": "prepare technical and nontechnical explanations of project choices",
            },
            {
                "title": "UW–Madison Recruiting Activity Expectations",
                "url": "https://careers.wisc.edu/recruiting-activity-expectations/",
                "use": "keep interview statements honest and accurate",
            },
        ],
        "source_hashes": dict(sorted(SOURCE_HASHES.items())),
    }


def render_manifest() -> str:
    """Serialize the interview manifest deterministically."""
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
            raise SystemExit("PHASE5_INTERVIEW_EXPLANATION_MANIFEST=FAIL")
        print(f"verified_source_hashes={len(SOURCE_HASHES)}")
        print("PHASE5_INTERVIEW_EXPLANATION_MANIFEST=PASS")
        return

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(expected, encoding="utf-8")
    print(f"wrote={OUTPUT.relative_to(ROOT)}")
    print(f"verified_source_hashes={len(SOURCE_HASHES)}")


if __name__ == "__main__":
    main()
