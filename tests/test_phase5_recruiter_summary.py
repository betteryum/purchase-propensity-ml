from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT_PATH = ROOT / "docs/portfolio/recruiter-summary.md"
MANIFEST_PATH = ROOT / "reports/phase5/recruiter_summary_manifest.json"
BUILD_SCRIPT_PATH = ROOT / "scripts/build_phase5_recruiter_summary.py"

SPEC = importlib.util.spec_from_file_location(
    "phase5_recruiter_summary_builder", BUILD_SCRIPT_PATH
)
assert SPEC is not None and SPEC.loader is not None
BUILD_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILD_MODULE)
build_manifest = BUILD_MODULE.build_manifest
render_manifest = BUILD_MODULE.render_manifest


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
    assert len(source_hashes) == 13
    for relative, expected in source_hashes.items():
        path = ROOT / relative
        assert path.is_file(), relative
        assert sha256(path) == expected, relative


def test_document_hash_matches_manifest() -> None:
    assert sha256(DOCUMENT_PATH) == load_manifest()["document_sha256"]


def test_manifest_records_presentation_only_boundaries() -> None:
    assert load_manifest()["boundaries"] == {
        "evaluation_claim_added": False,
        "external_system_write": False,
        "features_changed": False,
        "model_changed": False,
        "production_deployment_claimed": False,
        "test_accessed": False,
        "threshold_selected": False,
    }


def test_audience_and_scan_contract_are_explicit() -> None:
    audience = load_manifest()["audience"]
    assert audience["primary"] == ["recruiter", "hiring_manager"]
    assert audience["assumed_repository_knowledge"] == "none"
    assert audience["scan_target_seconds"] == 90
    assert audience["detail_route"] == "README.md"
    opening = " ".join(document().splitlines()[:20]).lower()
    assert "audience:" in opening
    assert "no prior knowledge of the repository is required" in opening


def test_document_has_required_reader_first_sections() -> None:
    raw = document()
    headings = (
        "## Project summary",
        "## Why the project matters",
        "## Evidence at a glance",
        "## Skills demonstrated",
        "## Scope and responsible interpretation",
        "## Explore the evidence",
    )
    positions = [raw.index(heading) for heading in headings]
    assert positions == sorted(positions)
    assert len(re.findall(r"^## ", raw, flags=re.MULTILINE)) == len(headings)


def test_phase1_through_phase4_ownership_is_visible() -> None:
    text = normalized_document().lower()
    for phrase in (
        "phase 1 — problem definition",
        "identified its mismatch with forward-looking marketing",
        "phase 2 — leakage-safe dataset",
        "2,841,748-row point-in-time dataset",
        "phase 3 — controlled modeling",
        "selected the regularized lightgbm model on validation before test access",
        "phase 3a — robustness audit",
        "without replacing the frozen model",
        "phase 4 — batch engineering",
        "production-style batch pipeline",
    ):
        assert phrase in text


def test_headline_result_is_accurate_and_explained_in_plain_language() -> None:
    evidence = load_manifest()["headline_evidence"]
    assert evidence["locked_test_rows"] == 259007
    assert evidence["locked_test_positives"] == 551
    assert evidence["selected_at_1pct"] == 2592
    assert evidence["purchasers_captured_at_1pct"] == 161
    assert evidence["lift_at_1pct"] == 29.19780055754328
    text = normalized_document()
    for phrase in (
        "161 of 551 future purchasers",
        "6.21% versus 0.213% overall",
        "29.20× concentration relative to random targeting",
    ):
        assert phrase in text


def test_generalization_and_uncertainty_are_not_hidden() -> None:
    text = normalized_document().lower()
    for phrase in (
        "average precision declined 16.09%",
        "worst-week lift declined 18.52%",
        "two of 16 rolling weeks were worse than logistic",
        "bootstrap intervals for average precision, brier score, and worst-week lift included zero",
        "several device slices also lack enough positive examples",
    ):
        assert phrase in text


def test_claim_boundaries_are_explicit() -> None:
    text = normalized_document().lower()
    for phrase in (
        "propensity model, not an uplift or causal model",
        "does not show that marketing caused additional purchases or improved campaign roi",
        "production-style batch pipeline",
        "not real-time serving or a continuously operated company system",
        "live predictive performance remains unavailable",
    ):
        assert phrase in text
    for forbidden in (
        "fully production deployed",
        "production-ready system",
        "proven campaign roi",
        "causal targeting model",
        "mature post-label monitoring",
    ):
        assert forbidden not in text


def test_skills_are_supported_by_documented_work() -> None:
    text = normalized_document().lower()
    for skill in (
        "prediction contract",
        "leakage-safe sql feature engineering",
        "imbalanced classification",
        "one-time final-test governance",
        "uncertainty analysis",
        "artifact lineage",
        "continuous integration",
    ):
        assert skill in text


def test_internal_links_resolve() -> None:
    links = re.findall(r"\[[^]]+\]\(([^)]+)\)", document())
    assert len(links) == 5
    for link in links:
        assert not link.startswith(("http://", "https://"))
        target = (DOCUMENT_PATH.parent / link.split("#", 1)[0]).resolve()
        assert target.is_file(), link


def test_summary_is_compact_and_uses_short_paragraphs() -> None:
    raw = document()
    word_count = len(re.findall(r"\b[\w@×%.-]+\b", raw))
    assert 450 <= word_count <= 700
    paragraphs = [
        paragraph
        for paragraph in re.split(r"\n\s*\n", raw)
        if paragraph and not paragraph.startswith(("#", "|", "-"))
    ]
    assert max(len(paragraph.split()) for paragraph in paragraphs) <= 90


def test_summary_does_not_replace_later_career_artifacts() -> None:
    separation = load_manifest()["separation_from_later_issues"]
    assert separation == {
        "resume_bullets": "Issue 43",
        "spoken_three_minute_narrative": "Issue 44",
        "technical_interview_questions": "Issue 45",
    }
    assert "STAR interview answer" not in document()
    assert "Resume version" not in document()


def test_markdown_table_has_consistent_columns() -> None:
    table_rows = [line for line in document().splitlines() if line.startswith("|")]
    assert len(table_rows) == 7
    assert {row.count("|") for row in table_rows} == {3}


def test_official_references_are_specific_and_https() -> None:
    references = load_manifest()["official_references"]
    assert len(references) == 4
    for reference in references:
        assert reference["url"].startswith("https://")
        assert reference["title"]
        assert reference["use"]


def test_issue_files_have_no_personal_path_or_stale_placeholder() -> None:
    paths = (
        DOCUMENT_PATH,
        MANIFEST_PATH,
        BUILD_SCRIPT_PATH,
        ROOT / "scripts/audit_phase5_recruiter_summary.sh",
        ROOT / "tests/test_phase5_recruiter_summary.py",
    )
    stale_words = ("TO" + "DO", "Dra" + "ft", "Provi" + "sional")
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "/" + "Users/" not in text, path
        assert "liyou" + "ming" not in text.lower(), path
        assert not any(re.search(rf"\b{word}\b", text) for word in stale_words), path
