from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(relative_path: str) -> str:
    return (ROOT / relative_path).read_text(encoding="utf-8")


def test_readme_marks_phase5_complete() -> None:
    readme = read("README.md")
    normalized_readme = " ".join(readme.split())
    assert "Phases 1–5 are complete." in readme
    assert "| Phase 4 — Batch engineering |" in readme
    assert "Phase 4 will convert" not in readme
    assert "Phase 5 is preparing the audited documentation" not in readme
    assert "audited version 1.0 portfolio release" in normalized_readme
    assert "docs/phases/phase-4-closeout.md" in readme


def test_roadmap_records_phase4_completion() -> None:
    roadmap = read("ROADMAP.md")
    phase4 = roadmap.split("## Phase 4 — Production-Style Batch Pipeline", 1)[1]
    phase4 = phase4.split("## Phase 5 — Portfolio Release", 1)[0]
    assert "**Status:** Complete" in phase4
    assert "docs/phases/phase-4-closeout.md" in phase4
    assert "Issues #27–#35" in phase4
    assert "consumed final test" in phase4


def test_closeout_contains_complete_delivery_and_integrity_evidence() -> None:
    closeout = read("docs/phases/phase-4-closeout.md")
    for issue in range(27, 36):
        assert f"#{issue}" in closeout
    for run_id in (
        "36408006d5684d9c88f0db4fd748dfd6",
        "bfb130e4d930436ebeacd0404874e409",
        "8a3073a6ece44fd1ae764df3d3980f03",
        "016b3241ddff4f36826d3969eefd9517",
        "d1d97cbbb7ac445a802bc0c0cdcf08ab",
        "817e77598fff4c629ae7854947fbd005",
    ):
        assert run_id in closeout
    assert "test_accessed=false" in closeout
    assert "evaluation_claim=false" in closeout
    assert "Delayed performance" in closeout
    assert "Residual Limitations" in closeout
    assert "Phase 5 Handoff" in closeout


def test_closeout_retains_incident_learning() -> None:
    closeout = read("docs/phases/phase-4-closeout.md")
    assert "BigQuery publishing mismatch" in closeout
    assert "Repeated static-quality misses" in closeout
    assert "Installed-package path failure" in closeout
