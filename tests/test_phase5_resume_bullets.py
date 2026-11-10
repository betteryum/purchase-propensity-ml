from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT_PATH = ROOT / "docs/portfolio/resume-bullets.md"
MANIFEST_PATH = ROOT / "reports/phase5/resume_bullets_manifest.json"
BUILD_SCRIPT_PATH = ROOT / "scripts/build_phase5_resume_bullets.py"

SPEC = importlib.util.spec_from_file_location(
    "phase5_resume_bullets_builder", BUILD_SCRIPT_PATH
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


def section_bullets(start: str, end: str) -> list[str]:
    section = document().split(start, 1)[1].split(end, 1)[0]
    blocks = re.split(r"\n(?=- )", section.strip())
    return [" ".join(block.split()) for block in blocks if block.startswith("- ")]


def test_manifest_is_deterministic() -> None:
    assert MANIFEST_PATH.read_text(encoding="utf-8") == render_manifest()
    assert load_manifest() == build_manifest()


def test_manifest_source_hashes_match_committed_evidence() -> None:
    source_hashes = load_manifest()["source_hashes"]
    assert isinstance(source_hashes, dict)
    assert len(source_hashes) == 15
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


def test_role_variants_have_expected_bullet_counts() -> None:
    assert (
        len(
            section_bullets(
                "## Data science version", "## Machine-learning engineering version"
            )
        )
        == 3
    )
    assert (
        len(
            section_bullets(
                "## Machine-learning engineering version", "## Compact hybrid version"
            )
        )
        == 3
    )
    assert (
        len(section_bullets("## Compact hybrid version", "## Recommended selection"))
        == 2
    )
    assert load_manifest()["variants"] == {
        "compact_hybrid": 2,
        "data_science": 3,
        "machine_learning_engineering": 3,
    }


def test_every_resume_bullet_starts_with_a_strong_action_verb() -> None:
    bullets = (
        section_bullets(
            "## Data science version", "## Machine-learning engineering version"
        )
        + section_bullets(
            "## Machine-learning engineering version", "## Compact hybrid version"
        )
        + section_bullets("## Compact hybrid version", "## Recommended selection")
    )
    expected = (
        "Reframed",
        "Benchmarked",
        "Audited",
        "Built",
        "Implemented",
        "Established",
        "Designed",
        "Converted",
    )
    assert tuple(bullet.removeprefix("- ").split()[0] for bullet in bullets) == expected


def test_resume_bullets_are_compact_but_evidence_rich() -> None:
    bullets = (
        section_bullets(
            "## Data science version", "## Machine-learning engineering version"
        )
        + section_bullets(
            "## Machine-learning engineering version", "## Compact hybrid version"
        )
        + section_bullets("## Compact hybrid version", "## Recommended selection")
    )
    for bullet in bullets:
        words = re.findall(r"\b[\w@×%./-]+\b", bullet)
        assert 20 <= len(words) <= 50, (len(words), bullet)
        assert ";" in bullet


def test_data_science_evidence_is_accurate() -> None:
    text = normalized_document()
    for phrase in (
        "2.84M-row, point-in-time dataset",
        "mixed 7-/30-day histories",
        "selected a regularized LightGBM on validation",
        "29.20× Lift@1%",
        "captured 29.22% of purchasers",
        "4-fold rolling-origin backtests",
        "5 training seeds",
        "2,000 visitor-cluster bootstraps",
        "2/16 weaker weeks",
    ):
        assert phrase in text


def test_engineering_evidence_is_accurate() -> None:
    text = normalized_document()
    for phrase in (
        "unified preprocessing-plus-LightGBM artifact",
        "verified exact prediction parity",
        "59,752 visitor-cutoffs",
        "schema-versioned BigQuery output",
        "verified idempotent retry behavior",
        "50-check pre-label monitoring",
        "clean Python 3.11 wheel reproduction",
    ):
        assert phrase in text


def test_compact_version_preserves_capacity_interpretation() -> None:
    text = normalized_document()
    assert "captured 161 of 551 purchasers in the top 1%" in text
    assert "29.20× Lift@1%" in text


def test_unfavorable_and_unsupported_evidence_remains_visible() -> None:
    text = normalized_document().lower()
    for phrase in (
        "validation-to-test declines",
        "2/16 weaker weeks",
        "unsupported device slices",
        "rather than suppressing unfavorable evidence",
        "proved universal stability across time and subgroups",
    ):
        assert phrase in text


def test_claim_guardrails_block_common_resume_misstatements() -> None:
    text = normalized_document().lower()
    for phrase in (
        "increased purchases or conversion by 29.20×",
        "achieved 29.22% accuracy",
        "fully production deployed",
        "operated a continuously scheduled cloud service",
        "monitored live ap, lift, roi, or campaign performance",
        "proved uplift, causality, or incremental campaign roi",
    ):
        assert phrase in text


def test_recommended_usage_prevents_bullet_dumping() -> None:
    usage = load_manifest()["recommended_usage"]
    assert usage == {
        "bullets_per_application": [2, 3],
        "select_by_job_description": True,
        "use_all_variants_at_once": False,
    }
    text = normalized_document()
    assert "should not all appear at once" in text
    assert "Do not combine every alternative" in text


def test_resume_language_avoids_first_person_and_responsibility_fillers() -> None:
    resume_sections = (
        document()
        .split("## Data science version", 1)[1]
        .split("## Recommended selection", 1)[0]
    )
    lower = resume_sections.lower()
    assert " i " not in f" {lower} "
    assert "responsible for" not in lower
    assert "helped with" not in lower
    assert "worked on" not in lower


def test_technology_heading_uses_only_documented_stack() -> None:
    heading = " ".join(document().split("## Data science version", 1)[0].split())
    for technology in (
        "Python",
        "SQL",
        "LightGBM",
        "scikit-learn",
        "BigQuery",
        "MLflow",
        "pytest",
        "GitHub Actions",
    ):
        assert technology in heading


def test_internal_evidence_links_resolve() -> None:
    section = (
        document()
        .split("## Verification trail", 1)[1]
        .split("## Writing standard used", 1)[0]
    )
    links = re.findall(r"\[[^]]+\]\(([^)]+)\)", section)
    assert len(links) == 5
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


def test_resume_bullets_do_not_replace_later_interview_artifacts() -> None:
    assert load_manifest()["separation_from_later_issues"] == {
        "spoken_three_minute_narrative": "Issue 44",
        "technical_interview_questions": "Issue 45",
    }
    assert "STAR interview answer" not in document()


def test_guardrail_table_has_consistent_columns() -> None:
    section = (
        document()
        .split("## Evidence and wording guardrails", 1)[1]
        .split("## Verification trail", 1)[0]
    )
    rows = [line for line in section.splitlines() if line.startswith("|")]
    assert len(rows) == 9
    assert {row.count("|") for row in rows} == {4}


def test_issue_files_have_no_personal_path_or_stale_placeholder() -> None:
    paths = (
        DOCUMENT_PATH,
        MANIFEST_PATH,
        BUILD_SCRIPT_PATH,
        ROOT / "scripts/audit_phase5_resume_bullets.sh",
        ROOT / "tests/test_phase5_resume_bullets.py",
    )
    stale_words = ("TO" + "DO", "Dra" + "ft", "Provi" + "sional")
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "/" + "Users/" not in text, path
        assert "liyou" + "ming" not in text.lower(), path
        assert not any(re.search(rf"\b{word}\b", text) for word in stale_words), path
