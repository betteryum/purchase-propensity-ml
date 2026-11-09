from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT_PATH = ROOT / "docs/portfolio/limitations-and-ethics.md"
MANIFEST_PATH = ROOT / "reports/phase5/limitations_manifest.json"
BUILD_SCRIPT_PATH = ROOT / "scripts/build_phase5_limitations.py"

SPEC = importlib.util.spec_from_file_location(
    "phase5_limitations_builder", BUILD_SCRIPT_PATH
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


def normalized_document() -> str:
    return " ".join(DOCUMENT_PATH.read_text(encoding="utf-8").split())


def test_manifest_is_deterministic() -> None:
    assert MANIFEST_PATH.read_text(encoding="utf-8") == render_manifest()
    assert load_manifest() == build_manifest()


def test_manifest_source_hashes_match_committed_evidence() -> None:
    source_hashes = load_manifest()["source_hashes"]
    assert isinstance(source_hashes, dict)
    assert len(source_hashes) == 11
    for relative, expected in source_hashes.items():
        path = ROOT / relative
        assert path.is_file(), relative
        assert sha256(path) == expected, relative


def test_boundaries_prohibit_new_evaluation_or_external_writes() -> None:
    boundaries = load_manifest()["boundaries"]
    assert isinstance(boundaries, dict)
    assert boundaries == {
        "evaluation_claim_added": False,
        "external_system_write": False,
        "features_changed": False,
        "model_changed": False,
        "production_deployment_claimed": False,
        "test_accessed": False,
        "threshold_selected": False,
    }


def test_current_monitoring_boundary_is_machine_readable() -> None:
    evidence = {item["id"]: item for item in load_manifest()["current_evidence"]}
    assert evidence["pre_label_monitoring"]["status"] == (
        "implemented_for_demonstration_batch"
    )
    assert evidence["delayed_performance"]["status"] == "pending_labels"
    assert "no live performance claim" in evidence["delayed_performance"]["claim"]


def test_future_controls_are_explicitly_unimplemented() -> None:
    controls = {item["id"]: item for item in load_manifest()["future_controls"]}
    assert controls["label_maturity_and_join"]["status"] == (
        "not_implemented_data_dependent"
    )
    performance = controls["delayed_predictive_performance"]
    assert performance["status"] == "not_implemented_data_dependent"
    assert performance["minimum_positives"] == 100
    assert performance["policy"] == "report_only_until_thresholds_are_approved"
    assert set(performance["metrics"]) >= {
        "average_precision",
        "lift_at_1pct",
        "log_loss",
        "brier_score",
    }
    assert controls["campaign_incrementality_and_roi"]["status"] == (
        "not_implemented_requires_randomized_experiment"
    )
    assert controls["operational_response"]["status"] == "not_implemented"


def test_unfavorable_and_unsupported_findings_are_preserved() -> None:
    limitations = set(load_manifest()["preserved_limitations"])
    assert {
        "two_of_sixteen_rolling_weeks_lower_than_logistic",
        "weekly_min_lift_seed_sensitivity",
        "bootstrap_average_precision_interval_includes_zero",
        "bootstrap_brier_interval_includes_zero",
        "bootstrap_weekly_min_lift_interval_includes_zero",
        "mobile_slice_has_thirteen_positives",
        "tablet_slice_has_zero_positives",
        "unknown_device_slice_is_empty",
    } <= limitations


def test_document_states_propensity_causal_and_roi_boundaries() -> None:
    document = normalized_document()
    assert "propensity model, not an uplift or causal model" in document
    assert "randomized controlled campaign experiment" in document
    assert (
        "Observed conversion among targeted visitors is also not sufficient" in document
    )
    assert "proven campaign ROI" in document


def test_document_states_identity_privacy_and_fairness_boundaries() -> None:
    document = normalized_document()
    assert "Browser identity is not person identity" in document
    assert "Pseudonymous behavioral data still carries privacy risk" in document
    assert "cannot claim a demographic fairness audit" in document
    assert "not valid proxies" in document


def test_document_preserves_monitoring_boundary() -> None:
    document = normalized_document()
    for phrase in (
        "pre-label only",
        "pending_labels",
        "evaluation_performed=false",
        "evaluation_claim=false",
        "feature or score drift is an investigation signal",
        "report_only_until_thresholds_are_approved",
    ):
        assert phrase in document


def test_document_does_not_overstate_production_scope() -> None:
    document = normalized_document()
    assert "production-style batch pipeline" in document
    assert (
        "does not demonstrate a continuously operated company production system"
        in document
    )
    prohibited = set(load_manifest()["prohibited_claims"])
    assert {
        "fully_production_deployed",
        "real_time_serving",
        "automatic_retraining_promotion_or_rollback",
        "new_conclusion_from_consumed_locked_test",
    } <= prohibited


def test_document_internal_links_resolve() -> None:
    document = DOCUMENT_PATH.read_text(encoding="utf-8")
    links = re.findall(r"\[[^]]+\]\(([^)]+)\)", document)
    local_links = [
        link for link in links if not link.startswith(("http://", "https://"))
    ]
    assert local_links
    for link in local_links:
        target = (DOCUMENT_PATH.parent / link.split("#", 1)[0]).resolve()
        assert target.is_file(), link


def test_official_references_are_specific_and_https() -> None:
    references = load_manifest()["official_references"]
    assert len(references) == 7
    for reference in references:
        assert reference["url"].startswith("https://")
        assert reference["title"]
        assert reference["use"]


def test_issue_files_contain_no_personal_path_or_stale_status() -> None:
    paths = [
        DOCUMENT_PATH,
        MANIFEST_PATH,
        ROOT / "scripts/build_phase5_limitations.py",
        ROOT / "scripts/audit_phase5_limitations.sh",
        ROOT / "tests/test_phase5_limitations.py",
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "/" + "Users/" not in text, path
        assert "liyou" + "ming" not in text.lower(), path
        stale_words = ("TO" + "DO", "Dra" + "ft", "Provi" + "sional")
        assert not any(re.search(rf"\b{word}\b", text) for word in stale_words), path
