from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README_PATH = ROOT / "README.md"
MANIFEST_PATH = ROOT / "reports/phase5/readme_manifest.json"
BUILD_SCRIPT_PATH = ROOT / "scripts/build_phase5_readme.py"

SPEC = importlib.util.spec_from_file_location(
    "phase5_readme_builder", BUILD_SCRIPT_PATH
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


def readme() -> str:
    return README_PATH.read_text(encoding="utf-8")


def normalized_readme() -> str:
    return " ".join(readme().split())


def test_manifest_is_deterministic() -> None:
    assert MANIFEST_PATH.read_text(encoding="utf-8") == render_manifest()
    assert load_manifest() == build_manifest()


def test_manifest_source_hashes_match_committed_evidence() -> None:
    source_hashes = load_manifest()["source_hashes"]
    assert isinstance(source_hashes, dict)
    assert len(source_hashes) == 19
    for relative, expected in source_hashes.items():
        path = ROOT / relative
        assert path.is_file(), relative
        assert sha256(path) == expected, relative


def test_readme_hash_matches_manifest() -> None:
    assert sha256(README_PATH) == load_manifest()["readme_sha256"]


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


def test_readme_has_reader_first_section_order() -> None:
    raw = readme()
    headings = [
        "## Project at a glance",
        "## Business and prediction contract",
        "## Project evolution",
        "## Results",
        "## Robustness and uncertainty",
        "## System architecture",
        "## Reproduce the software checks",
        "## Repository map",
        "## Evidence and documentation",
        "## Limitations and responsible use",
        "## Project status",
    ]
    positions = [raw.index(heading) for heading in headings]
    assert positions == sorted(positions)
    assert len(re.findall(r"^## ", raw, flags=re.MULTILINE)) == len(headings)


def test_project_summary_matches_frozen_contract() -> None:
    document = normalized_readme()
    for phrase in (
        "2,841,748 visitor-cutoff rows",
        "4,938 positives",
        "Mixed 7-day and 30-day history",
        "one-day availability gap",
        "Regularized LightGBM, seed 42, 168 trees",
        "one-time locked temporal test, now consumed",
    ):
        assert phrase.lower() in document.lower()


def test_phase1_and_phase2_are_visible_as_distinct_foundations() -> None:
    document = normalized_readme().lower()
    for phrase in (
        "phase 1 — problem definition",
        "reproduced the tutorial baseline",
        "identified the target mismatch",
        "phase 2 — leakage-safe dataset",
        "built the 2,841,748-row point-in-time modeling table",
        "chronological train, validation, purge, and test boundaries",
        "better model scores would not repair a misaligned target or a leaked dataset",
    ):
        assert phrase in document


def test_locked_test_numbers_match_committed_evidence() -> None:
    evidence = load_manifest()["locked_test"]
    assert evidence["rows"] == 259007
    assert evidence["positives"] == 551
    assert evidence["average_precision"] == 0.05320054548777601
    assert evidence["lift_at_1pct"] == 29.19780055754328
    assert evidence["weekly_min_lift_at_1pct"] == 20.146
    assert evidence["selected_at_1pct"] == 2592
    assert evidence["purchasers_captured_at_1pct"] == 161
    document = normalized_readme()
    for phrase in ("0.053201", "29.198", "20.146", "2,592", "161 of 551"):
        assert phrase in document


def test_phase3a_unfavorable_and_unsupported_findings_are_visible() -> None:
    phase3a = load_manifest()["phase3a_summary"]
    assert phase3a["rolling_weeks"] == {"higher": 13, "equal": 1, "lower": 2}
    assert phase3a["seed_stability"]["seeds_beating_logistic_on_weekly_min_lift"] == 1
    assert phase3a["bootstrap"]["ap_interval_includes_zero"] is True
    assert phase3a["bootstrap"]["brier_interval_includes_zero"] is True
    assert phase3a["bootstrap"]["weekly_min_lift_interval_includes_zero"] is True
    assert phase3a["unsupported_slices"] == {
        "mobile_positives": 13,
        "tablet_positives": 0,
        "unknown_rows": 0,
    }
    document = normalized_readme().lower()
    for phrase in (
        "lower in 2",
        "only frozen seed 42 beat logistic on weekly-min lift",
        "ap, brier, and weekly-min lift difference intervals included zero",
        "mobile had 13 positives, tablet had 0, and unknown/other was empty",
    ):
        assert phrase in document


def test_engineering_scope_and_monitoring_boundary_are_visible() -> None:
    engineering = load_manifest()["engineering_summary"]
    assert engineering["scope"] == "production_style_batch_pipeline"
    assert engineering["batch_rows"] == 59752
    assert engineering["batch_selected_at_1pct"] == 598
    assert engineering["monitoring"] == {
        "current_scope": "pre_label_only",
        "checks_passed": 50,
        "warnings": 0,
        "failures": 0,
        "delayed_performance": "pending_labels",
    }
    document = normalized_readme().lower()
    for phrase in (
        "production-style batch pipeline",
        "bounded sandbox demonstration",
        "no mature labels",
        "pending_labels",
        "no real-time serving, automatic retraining, promotion, or rollback",
    ):
        assert phrase in document


def test_visuals_are_limited_to_two_evidence_backed_figures() -> None:
    images = [
        (alt_text, target)
        for alt_text, target in re.findall(r"!\[([^]]+)\]\(([^)]+)\)", readme())
        if not target.startswith(("http://", "https://"))
    ]
    assert images == [
        (
            "Validation comparison of Dummy, Logistic, Default LightGBM, and frozen R4 on average precision and within-cutoff Lift at one percent",
            "docs/assets/results/validation-model-comparison.svg",
        ),
        (
            "Production-style batch architecture from versioned configuration and unified model artifact through weekly scoring, versioned BigQuery output, pre-label monitoring, and future-only labeled evaluation",
            "docs/assets/architecture/batch-system-architecture.svg",
        ),
    ]
    for alt_text, relative in images:
        assert len(alt_text.split()) >= 12
        assert (ROOT / relative).is_file()


def test_complex_figures_have_accessible_svg_metadata() -> None:
    for visual in load_manifest()["visuals"]:
        svg = (ROOT / visual["path"]).read_text(encoding="utf-8")
        assert 'role="img"' in svg
        assert "aria-labelledby=" in svg
        assert "<title" in svg
        assert "<desc" in svg
        assert (ROOT / visual["text_equivalent"]).is_file()


def test_all_internal_links_resolve() -> None:
    targets = re.findall(r"!?\[[^]]*\]\(([^)]+)\)", readme())
    local_targets = [
        target.split("#", 1)[0]
        for target in targets
        if not target.startswith(("http://", "https://", "mailto:"))
    ]
    assert local_targets
    for relative in local_targets:
        assert (ROOT / relative).is_file(), relative


def test_documentation_navigation_is_complete_without_duplication() -> None:
    navigation = load_manifest()["navigation"]
    assert set(navigation) == {
        "results",
        "architecture",
        "model_card",
        "limitations",
        "phase3a",
        "phase4",
        "evidence_map",
    }
    for relative in navigation.values():
        assert relative in readme()
        assert (ROOT / relative).is_file()


def test_reproduction_path_matches_ci_dependency_and_quality_gate() -> None:
    document = readme()
    for command in (
        'python -m pip install ".[dev,tree-lightgbm]"',
        "bash scripts/quality_gate.sh",
        "ruff check .",
        "ruff format --check .",
        "pytest",
    ):
        assert command in document
    normalized = normalized_readme()
    assert "without cloud credentials" in normalized
    assert "Full historical data reconstruction requires" in normalized


def test_claim_boundaries_are_explicit_and_prohibited_claims_absent() -> None:
    document = normalized_readme().lower()
    for phrase in (
        "propensity model, not an uplift or causal model",
        "does not estimate who will buy because of marketing",
        "not a continuously operated company production system",
        "does not measure incremental purchases or campaign roi",
        "cannot claim a demographic fairness audit",
        "cannot establish live ap, lift, log loss, brier score",
        "cannot be reloaded, rescored, sliced, recalibrated, or reused for promotion",
    ):
        assert phrase in document
    for forbidden in (
        "fully production deployed",
        "production-ready system",
        "causal targeting model",
        "proven campaign roi",
        "mature post-label monitoring",
    ):
        assert forbidden not in document


def test_markdown_tables_have_consistent_column_counts() -> None:
    table: list[str] = []
    for line in readme().splitlines() + [""]:
        if line.startswith("|") and line.endswith("|"):
            table.append(line)
            continue
        if table:
            counts = {row.count("|") for row in table}
            assert len(counts) == 1, table
            assert len(table) >= 2, table
            table = []


def test_readme_is_concise_enough_for_github_rendering() -> None:
    raw = readme()
    assert len(raw.encode("utf-8")) < 50_000
    assert len(raw.splitlines()) <= 260


def test_official_references_are_specific_and_https() -> None:
    references = load_manifest()["official_references"]
    assert len(references) == 6
    for reference in references:
        assert reference["url"].startswith("https://")
        assert reference["title"]
        assert reference["use"]


def test_issue_files_have_no_personal_path_or_stale_placeholder() -> None:
    paths = (
        README_PATH,
        MANIFEST_PATH,
        BUILD_SCRIPT_PATH,
        ROOT / "scripts/audit_phase5_readme.sh",
        ROOT / "tests/test_phase4_closeout_docs.py",
        ROOT / "tests/test_phase5_readme.py",
    )
    stale_words = ("TO" + "DO", "Dra" + "ft", "Provi" + "sional")
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "/" + "Users/" not in text, path
        assert "liyou" + "ming" not in text.lower(), path
        assert not any(re.search(rf"\b{word}\b", text) for word in stale_words), path
