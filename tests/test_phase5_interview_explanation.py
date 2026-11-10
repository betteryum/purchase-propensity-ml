from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT_PATH = ROOT / "docs/portfolio/three-minute-interview-explanation.md"
MANIFEST_PATH = ROOT / "reports/phase5/interview_explanation_manifest.json"
BUILD_SCRIPT_PATH = ROOT / "scripts/build_phase5_interview_explanation.py"

SPEC = importlib.util.spec_from_file_location(
    "phase5_interview_explanation_builder", BUILD_SCRIPT_PATH
)
assert SPEC is not None and SPEC.loader is not None
BUILD_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILD_MODULE)
build_manifest = BUILD_MODULE.build_manifest
render_manifest = BUILD_MODULE.render_manifest
spoken_word_count = BUILD_MODULE.spoken_word_count


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest() -> dict[str, object]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def document() -> str:
    return DOCUMENT_PATH.read_text(encoding="utf-8")


def normalized_document() -> str:
    return " ".join(document().split())


def test_manifest_is_deterministic() -> None:
    assert MANIFEST_PATH.read_text(encoding="utf-8") == render_manifest()
    assert load_manifest() == build_manifest()


def test_manifest_source_hashes_match_committed_evidence() -> None:
    source_hashes = load_manifest()["source_hashes"]
    assert isinstance(source_hashes, dict)
    assert len(source_hashes) == 17
    for relative, expected in source_hashes.items():
        path = ROOT / relative
        assert path.is_file(), relative
        assert sha256(path) == expected, relative


def test_document_hash_matches_manifest() -> None:
    assert sha256(DOCUMENT_PATH) == load_manifest()["document_sha256"]


def test_manifest_records_documentation_only_boundaries() -> None:
    assert load_manifest()["boundaries"] == {
        "evaluation_claim_added": False,
        "external_system_write": False,
        "features_changed": False,
        "model_changed": False,
        "production_deployment_claimed": False,
        "test_accessed": False,
        "threshold_selected": False,
    }


def test_three_minute_version_has_speakable_length() -> None:
    count = spoken_word_count("## Three-minute version", "## 60-second version")
    assert count == 417
    assert 380 <= count <= 450
    assert load_manifest()["delivery_contract"]["three_minute_word_count"] == count


def test_sixty_second_version_has_speakable_length() -> None:
    count = spoken_word_count("## 60-second version", "## Role-specific emphasis")
    assert count == 163
    assert 130 <= count <= 175
    assert load_manifest()["delivery_contract"]["sixty_second_word_count"] == count


def test_three_minute_version_has_six_ordered_time_segments() -> None:
    section = (
        document()
        .split("## Three-minute version", 1)[1]
        .split("## 60-second version", 1)[0]
    )
    headings = re.findall(r"^### (.+)$", section, flags=re.MULTILINE)
    assert headings == [
        "0:00–0:30 — Decision and prediction contract",
        "0:30–1:05 — Data design",
        "1:05–1:45 — Model selection and frozen result",
        "1:45–2:15 — Robustness and uncertainty",
        "2:15–2:50 — Engineering delivery",
        "2:50–3:00 — Accurate conclusion and handoff",
    ]


def test_opening_defines_decision_unit_horizon_and_causal_boundary() -> None:
    text = normalized_document().lower()
    for phrase in (
        "capacity-limited marketing",
        "one visitor at one weekly cutoff",
        "purchasing in the next 14 days",
        "it is a propensity model",
        "does not estimate whether marketing causes the purchase",
    ):
        assert phrase in text


def test_data_design_explains_problem_reframing_and_leakage_controls() -> None:
    text = normalized_document().lower()
    for phrase in (
        "session-level and descriptive",
        "2.84-million-row point-in-time dataset",
        "mixed 7-day and 30-day behavioral history",
        "excluded the day immediately before each cutoff",
        "chronological train, validation, purge, and test periods",
    ):
        assert phrase in text


def test_model_selection_and_capacity_result_are_accurate() -> None:
    text = normalized_document()
    for phrase in (
        "Average precision was the primary selection metric",
        "within-week Lift at the top 1%",
        "selected a regularized LightGBM on validation before opening",
        "top 1% captured 161 of 551 future purchasers",
        "6.21%, compared with 0.213% overall",
        "29.20 times the within-cutoff concentration",
    ):
        assert phrase in text


def test_phase3a_mixed_and_unfavorable_evidence_is_spoken() -> None:
    text = normalized_document().lower()
    for phrase in (
        "rolling-origin backtests",
        "five training seeds",
        "2,000 visitor-cluster bootstrap samples",
        "two of 16 rolling weeks were worse than logistic regression",
        "several bootstrap intervals included zero",
        "some device slices had too few positives",
        "average precision also declined by 16.09%",
    ):
        assert phrase in text


def test_phase4_engineering_is_complete_but_not_overclaimed() -> None:
    text = normalized_document().lower()
    for phrase in (
        "production-style batch pipeline",
        "configuration-driven training",
        "one artifact containing preprocessing and the classifier",
        "deterministic batch ranking",
        "versioned bigquery output",
        "feature-logic unit tests",
        "synthetic train-to-score integration test",
        "github actions quality gate",
        "pre-label monitoring",
        "clean python-wheel reproduction",
        "not a live company production system",
    ):
        assert phrase in text


def test_role_specific_emphasis_has_three_distinct_targets() -> None:
    section = (
        document()
        .split("## Role-specific emphasis", 1)[1]
        .split("## Follow-up handoff lines", 1)[0]
    )
    for role in ("Data scientist", "Product data scientist", "ML engineer"):
        assert f"| {role} |" in section
    assert load_manifest()["delivery_contract"]["role_variants"] == [
        "data_scientist",
        "product_data_scientist",
        "machine_learning_engineer",
    ]


def test_follow_up_handoffs_are_questions_not_preemptive_answers() -> None:
    section = (
        document()
        .split("## Follow-up handoff lines", 1)[1]
        .split("## Claim boundaries to preserve while speaking", 1)[0]
    )
    bullets = re.findall(r"^- “(.+?)”$", section, flags=re.MULTILINE | re.DOTALL)
    assert len(bullets) == 4
    assert "Detailed answers belong" in section
    assert load_manifest()["separation_from_next_issue"] == {
        "technical_interview_question_bank": "Issue 45"
    }


def test_claim_boundaries_are_explicit() -> None:
    text = normalized_document().lower()
    for phrase in (
        "not “29.20-times more purchases.”",
        "not “achieved 29.22% accuracy.”",
        "not uplift, treatment effect, or causal targeting",
        "not fully production deployed",
        "post-label ap, lift, log loss, brier, campaign incrementality, and roi remain unavailable",
        "do not imply that the locked test was rerun",
    ):
        assert phrase in text


def test_spoken_answer_uses_individual_ownership_not_collective_we() -> None:
    spoken = (
        document()
        .split("## Three-minute version", 1)[1]
        .split("## Role-specific emphasis", 1)[0]
    )
    spoken = " ".join(spoken.split())
    assert "I defined" in spoken
    assert "I reframed" in spoken
    assert "I compared" in spoken
    assert "I selected" in spoken
    assert "I audited" in spoken
    assert "I then converted" in spoken
    assert not re.search(r"\bwe\b", spoken, flags=re.IGNORECASE)


def test_practice_guidance_discourages_rigid_memorization() -> None:
    section = (
        document().split("## Practice checklist", 1)[1].split("## Evidence trail", 1)[0]
    )
    assert "not by memorizing every sentence" in section
    assert "130–150 spoken words per minute" in section
    assert "Record at least three attempts" in section
    assert "Stop after the handoff" in section


def test_internal_evidence_links_resolve() -> None:
    section = (
        document()
        .split("## Evidence trail", 1)[1]
        .split("## Interview guidance used", 1)[0]
    )
    links = re.findall(r"\[[^]]+\]\(([^)]+)\)", section)
    assert len(links) == 6
    for link in links:
        target = (DOCUMENT_PATH.parent / link).resolve()
        assert target.is_file(), link


def test_official_references_are_specific_and_https() -> None:
    references = load_manifest()["official_references"]
    assert len(references) == 5
    for reference in references:
        assert reference["url"].startswith("https://")
        assert reference["title"]
        assert reference["use"]


def test_issue_files_have_no_personal_path_or_stale_placeholder() -> None:
    paths = (
        DOCUMENT_PATH,
        MANIFEST_PATH,
        BUILD_SCRIPT_PATH,
        ROOT / "scripts/audit_phase5_interview_explanation.sh",
        ROOT / "tests/test_phase5_interview_explanation.py",
    )
    stale_words = ("TO" + "DO", "Dra" + "ft", "Provi" + "sional")
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "/" + "Users/" not in text, path
        assert "liyou" + "ming" not in text.lower(), path
        assert not any(re.search(rf"\b{word}\b", text) for word in stale_words), path
