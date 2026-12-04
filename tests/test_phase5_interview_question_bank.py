from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT_PATH = ROOT / "docs/portfolio/technical-interview-question-bank.md"
MANIFEST_PATH = ROOT / "reports/phase5/interview_question_bank_manifest.json"
BUILD_SCRIPT_PATH = ROOT / "scripts/build_phase5_interview_question_bank.py"

SPEC = importlib.util.spec_from_file_location(
    "phase5_interview_question_bank_builder", BUILD_SCRIPT_PATH
)
assert SPEC is not None and SPEC.loader is not None
BUILD_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILD_MODULE)
build_manifest = BUILD_MODULE.build_manifest
question_headings = BUILD_MODULE.question_headings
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


def test_manifest_source_hashes_match_frozen_evidence() -> None:
    source_hashes = load_manifest()["source_hashes"]
    assert isinstance(source_hashes, dict)
    assert len(source_hashes) == 13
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


def test_question_count_and_numbering_are_fixed() -> None:
    headings = question_headings()
    assert len(headings) == 18
    assert [int(heading.split(".", 1)[0]) for heading in headings] == list(range(1, 19))
    assert load_manifest()["question_count"] == 18
    assert load_manifest()["sections"] == {
        "engineering_and_operationalization": 4,
        "modeling_and_evaluation": 6,
        "problem_framing_and_leakage_control": 4,
        "robustness_and_uncertainty": 4,
    }


def test_problem_framing_and_leakage_answers_are_explicit() -> None:
    text = normalized_document().lower()
    for phrase in (
        "session in which the purchase occurs",
        "weekly cutoff for purchase during the next 14 days",
        "one anonymous browser-level `fullvisitorid` at one weekly cutoff",
        "excludes the calendar day immediately before scoring",
        "purge gaps remove rows whose label windows would cross a split boundary",
    ):
        assert phrase in text


def test_model_selection_and_capacity_interpretation_are_accurate() -> None:
    text = normalized_document()
    for phrase in (
        "Average precision directly summarizes precision-recall ranking",
        "within-cutoff Lift@1% as the operational capacity metric",
        "improved validation AP by 32.38% and Lift@1% by 18.63%",
        "selected 2,592 visitor-cutoff rows and captured 161 of 551 purchasers",
        "6.21%, compared with a 0.213% overall purchase rate",
        "29.20× lift",
    ):
        assert phrase in text


def test_unfavorable_and_unsupported_evidence_is_preserved() -> None:
    text = normalized_document().lower()
    for phrase in (
        "average precision fell 16.09%",
        "weekly-min lift@1% fell 18.52%",
        "lower weekly lift than logistic regression in two of 16 rolling weeks",
        "bootstrap intervals for ap, brier score, and weekly-min lift differences included zero",
        "mobile had only 13 positives, tablet had none",
    ):
        assert phrase in text


def test_engineering_scope_and_monitoring_boundary_are_explicit() -> None:
    text = normalized_document().lower()
    for phrase in (
        "configuration-driven training",
        "unified preprocessing-plus-lightgbm artifact",
        "idempotent bigquery publication",
        "synthetic train-to-score integration test",
        "production-style controls",
        "not evidence of a continuously operated company production system",
        "cannot calculate live ap, lift, log loss, brier score, incrementality, or roi",
        "`pending_labels` status",
    ):
        assert phrase in text


def test_causal_fairness_and_deployment_boundaries_are_explicit() -> None:
    text = normalized_document().lower()
    for phrase in (
        "not an uplift or causal model",
        "does not mean 29.20 times more purchases",
        "no demographic fairness claim is supported",
        "randomized control group would be required",
        "retraining and rollback policies",
    ):
        assert phrase in text


def test_answering_method_prevents_overlong_scripts() -> None:
    assert load_manifest()["answer_method"] == [
        "direct_answer",
        "strongest_evidence",
        "claim_boundary",
        "invite_follow_up",
    ]
    text = normalized_document()
    assert "Do not memorize every sentence" in text
    assert "Stop and invite the interviewer" in text


def test_internal_evidence_links_resolve() -> None:
    section = document().split("## Evidence trail", 1)[1]
    links = re.findall(r"\[[^]]+\]\(([^)]+)\)", section)
    assert len(links) == 7
    for link in links:
        target = (DOCUMENT_PATH.parent / link).resolve()
        assert target.is_file(), link


def test_issue_files_have_no_personal_path_or_stale_placeholder() -> None:
    paths = (
        DOCUMENT_PATH,
        MANIFEST_PATH,
        BUILD_SCRIPT_PATH,
        ROOT / "scripts/audit_phase5_interview_question_bank.sh",
        ROOT / "tests/test_phase5_interview_question_bank.py",
    )
    stale_words = ("TO" + "DO", "Dra" + "ft", "Provi" + "sional")
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "/" + "Users/" not in text, path
        assert "liyou" + "ming" not in text.lower(), path
        assert not any(re.search(rf"\b{word}\b", text) for word in stale_words), path
