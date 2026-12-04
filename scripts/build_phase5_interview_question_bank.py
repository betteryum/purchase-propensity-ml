#!/usr/bin/env python3
"""Build and verify the Phase 5 technical-interview question-bank manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = ROOT / "docs/portfolio/technical-interview-question-bank.md"
OUTPUT = ROOT / "reports/phase5/interview_question_bank_manifest.json"
SOURCE_COMMIT = "a647088bf18f1f90ec30de54bcaabdf5ee6b118c"
DOCUMENT_SHA256 = "f3abff5b848351efda5dff6ed2a3006f7d6831ea11aceda76990839577953fee"

SOURCE_HASHES = {
    "docs/phases/phase-3a-closeout.md": "76d12137f3b6ce2deb5e3a7c1bafddc98f253446a4e9d5ea103a982e4ffc7e2c",
    "docs/phases/phase-4-closeout.md": "917ed8141b6a277b537b97e16fffd8895932d5950fa6abee3a0b4ef3a1fa03b9",
    "docs/phases/phase-5-evidence-map.md": "95097290cf4d15425d5ef294efbaf6c9ba62b8cad68769a5ffd26e3802fcbc53",
    "docs/portfolio/architecture.md": "58c2b012ff6e07b6695cd2dfde5d2749428fc2e33b0974201557fc6ad05f5b9e",
    "docs/portfolio/limitations-and-ethics.md": "9d37ec2d86c09bbc6025708f02bf9936517beb97fdce727907d738ad9681d02d",
    "docs/portfolio/model-card.md": "29df1eb4b1b428e0aef341802c9fe3d122b7cda05bae106ef292e7f6e4b188a1",
    "docs/portfolio/results-and-uncertainty.md": "10855dcf9f0b91cd0bbea7c882d96df78f84bbac9a398f67af581640136fe6af",
    "docs/portfolio/three-minute-interview-explanation.md": "81bc167d55b03bc2e516c5685e95977ebdd9f00be06783db0562edf91085eda0",
    "reports/phase5/architecture_manifest.json": "9a43502f66e13c6699d6a4d128f4a8bacd8197b9719a1a8e00508a5b9fbb2e84",
    "reports/phase5/interview_explanation_manifest.json": "84f1fd217bc48d28bc7aaf1ae461ce8c856960efebd1356db1990a3d0e2c1836",
    "reports/phase5/limitations_manifest.json": "67484706ddfba8b7a8bf4394f9e210ad01b00ff678bbcd2b2508e7cf3ffe245d",
    "reports/phase5/model_card_manifest.json": "f500230beed4c8aa818d41f2d36c4e2480c21c5246f9ee1f10e20c23a032fade",
    "reports/phase5/results_manifest.json": "2f4fd71f1f9e8577a9e38d46dcb309b9829c1dd06943d25f4ff862188a782220",
}


def sha256(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def question_headings() -> list[str]:
    """Return the ordered numbered question headings."""
    text = DOCUMENT.read_text(encoding="utf-8")
    return re.findall(r"^### (\d+\. .+)$", text, flags=re.MULTILINE)


def verify_sources() -> None:
    """Verify frozen evidence and question-bank bytes."""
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
        failures.append("missing docs/portfolio/technical-interview-question-bank.md")
    elif sha256(DOCUMENT) != DOCUMENT_SHA256:
        failures.append(
            "question bank hash mismatch: "
            f"expected {DOCUMENT_SHA256}, observed {sha256(DOCUMENT)}"
        )
    if failures:
        raise SystemExit("\n".join(failures))


def build_manifest() -> dict[str, object]:
    """Return the deterministic Issue #45 question-bank manifest."""
    return {
        "protocol_version": "phase5-technical-interview-question-bank-v1",
        "issue": 45,
        "source_commit": SOURCE_COMMIT,
        "purpose": "evidence_backed_technical_interview_preparation",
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
        "question_count": len(question_headings()),
        "sections": {
            "problem_framing_and_leakage_control": 4,
            "modeling_and_evaluation": 6,
            "robustness_and_uncertainty": 4,
            "engineering_and_operationalization": 4,
        },
        "answer_method": [
            "direct_answer",
            "strongest_evidence",
            "claim_boundary",
            "invite_follow_up",
        ],
        "verified_claims": {
            "modeling_rows": 2841748,
            "overall_positive_rate_approx": 0.0017,
            "locked_test_rows": 259007,
            "locked_test_positives": 551,
            "selected_rows_at_1pct": 2592,
            "purchasers_captured_at_1pct": 161,
            "precision_at_1pct_display": "6.21%",
            "overall_test_rate_display": "0.213%",
            "lift_at_1pct_display": "29.20x",
            "validation_to_test_ap_change_display": "-16.09%",
            "rolling_origin_folds": 4,
            "rolling_weeks_lower_than_logistic": 2,
            "rolling_weeks_total": 16,
            "training_seeds": 5,
            "visitor_bootstrap_resamples": 2000,
            "pre_label_monitoring_checks": 50,
        },
        "prohibited_claims": [
            "accuracy_was_29_22_percent",
            "purchases_increased_29_20_times",
            "model_estimates_uplift_or_causal_impact",
            "demographic_fairness_was_proved",
            "system_is_live_company_production",
            "pre_label_checks_measure_live_performance_or_roi",
            "locked_test_was_reopened",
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
        help="verify frozen sources, question-bank bytes, and committed manifest",
    )
    args = parser.parse_args()

    verify_sources()
    expected = render_manifest()
    if args.check:
        if not OUTPUT.is_file():
            raise SystemExit(f"missing manifest: {OUTPUT.relative_to(ROOT)}")
        if OUTPUT.read_text(encoding="utf-8") != expected:
            raise SystemExit("PHASE5_INTERVIEW_QUESTION_BANK_MANIFEST=FAIL")
        print(f"verified_source_hashes={len(SOURCE_HASHES)}")
        print("PHASE5_INTERVIEW_QUESTION_BANK_MANIFEST=PASS")
        return

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(expected, encoding="utf-8")
    print(f"wrote={OUTPUT.relative_to(ROOT)}")
    print(f"verified_source_hashes={len(SOURCE_HASHES)}")


if __name__ == "__main__":
    main()
