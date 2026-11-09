from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT_PATH = ROOT / "docs/portfolio/model-card.md"
MANIFEST_PATH = ROOT / "reports/phase5/model_card_manifest.json"
BUILD_SCRIPT_PATH = ROOT / "scripts/build_phase5_model_card.py"

SPEC = importlib.util.spec_from_file_location(
    "phase5_model_card_builder", BUILD_SCRIPT_PATH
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
    assert len(source_hashes) == 23
    for relative, expected in source_hashes.items():
        path = ROOT / relative
        assert path.is_file(), relative
        assert sha256(path) == expected, relative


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


def test_frozen_model_identity_is_complete() -> None:
    model = load_manifest()["model"]
    assert model["name"] == "lgbm_r4_stochastic_regularized"
    assert model["family"] == "LightGBM"
    assert model["seed"] == 42
    assert model["trees"] == 168
    assert model["representation"] == "mixed_7_day_and_30_day_features"
    assert model["probability_representation"] == "raw_uncalibrated"
    assert model["source_mlflow_run"] == "85a0150d05bf4961a892b1379bdc88b0"


def test_prediction_contract_is_machine_readable() -> None:
    contract = load_manifest()["prediction_contract"]
    assert contract["unit"] == "one_eligible_visitor_at_one_weekly_cutoff"
    assert contract["identifier"] == "anonymous_browser_level_fullVisitorId"
    assert contract["availability_gap"] == (
        "exclude_calendar_day_immediately_before_cutoff"
    )
    assert contract["label"] == "purchase_in_half_open_14_day_window"
    assert contract["selection_metric"] == "validation_average_precision"
    assert contract["operational_metric"] == "within_cutoff_lift_at_1pct"


def test_data_counts_preserve_split_and_refit_distinction() -> None:
    data = load_manifest()["data"]
    assert data["modeling_rows"] == 2_841_748
    assert data["modeling_positives"] == 4_938
    assert data["validation"] == {"rows": 205112, "positives": 403, "cutoffs": 4}
    assert data["locked_test"] == {
        "rows": 259007,
        "positives": 551,
        "cutoffs": 5,
        "status": "consumed_once",
    }
    assert data["phase4_fit"] == {"rows": 2421644, "positives": 4038}


def test_metrics_match_frozen_results_manifest() -> None:
    evaluation = load_manifest()["evaluation"]
    assert evaluation["validation"]["average_precision"] == 0.06340404596223133
    assert evaluation["validation"]["lift_at_1pct"] == 29.997785461158156
    assert evaluation["locked_test"]["average_precision"] == 0.05320054548777601
    assert evaluation["locked_test"]["lift_at_1pct"] == 29.19780055754328
    assert evaluation["locked_test"]["weekly_min_lift_at_1pct"] == 20.146
    assert evaluation["locked_test"]["purchasers_captured_at_1pct"] == 161


def test_unfavorable_and_unsupported_findings_remain_visible() -> None:
    limitations = set(load_manifest()["robustness_limitations"])
    assert {
        "two_of_sixteen_rolling_weeks_lower_than_logistic",
        "weekly_min_lift_seed_sensitivity",
        "bootstrap_average_precision_interval_includes_zero",
        "bootstrap_brier_interval_includes_zero",
        "bootstrap_weekly_min_lift_interval_includes_zero",
        "mobile_slice_has_thirteen_positives",
        "tablet_slice_has_zero_positives",
        "unknown_device_slice_is_empty",
    } == limitations


def test_intended_and_out_of_scope_uses_are_distinct() -> None:
    manifest = load_manifest()
    assert "weekly_within_cutoff_ranking" in manifest["intended_use"]
    assert (
        "human_reviewed_capacity_limited_marketing_shortlist"
        in (manifest["intended_use"])
    )
    out_of_scope = set(manifest["out_of_scope"])
    assert {
        "uplift_or_causal_targeting",
        "high_impact_eligibility_decisions",
        "demographic_fairness_claim",
        "automatic_retraining_promotion_or_rollback",
        "new_decision_from_consumed_locked_test",
    } <= out_of_scope


def test_packaged_artifact_is_not_confused_with_evaluation_model() -> None:
    artifact = load_manifest()["deployment_candidate"]
    assert artifact["status"] == "packaged_not_fully_production_deployed"
    assert artifact["evaluation_claim"] is False
    assert artifact["raw_features"] == 24
    assert artifact["transformed_features"] == 186
    assert artifact["artifact_sha256"] == (
        "4e82e81d67d856ca8fc14506c7fc8723caa96a4eb39e0ea2ef341b7f8478c704"
    )
    assert "trusted_hash_verified_source" in artifact["persistence_security"]


def test_monitoring_boundary_is_explicit() -> None:
    monitoring = load_manifest()["monitoring"]
    assert monitoring["current_scope"] == "pre_label_only"
    assert monitoring["recorded_checks"] == {"pass": 50, "warning": 0, "fail": 0}
    assert monitoring["delayed_performance"] == "pending_labels"
    assert monitoring["evaluation_performed"] is False
    assert monitoring["future_policy"] == "report_only_until_thresholds_are_approved"


def test_document_contains_required_model_card_sections() -> None:
    raw = DOCUMENT_PATH.read_text(encoding="utf-8")
    required_headings = (
        "## 1. Model summary",
        "## 2. Model identity",
        "## 3. Intended use",
        "## 4. Prediction contract",
        "## 5. Inputs and features",
        "## 6. Data",
        "## 7. Evaluation protocol",
        "## 8. Robustness and uncertainty",
        "## 9. Ethical considerations and foreseeable risks",
        "## 10. Packaged deployment candidate",
        "## 11. Engineering and operational evidence",
        "## 12. Monitoring and change management",
        "## 13. Known limitations",
        "## 14. Lineage and versioning",
        "## 15. Authoritative references and project impact",
    )
    for heading in required_headings:
        assert heading in raw


def test_document_preserves_core_claim_boundaries() -> None:
    document = normalized_document().lower()
    for phrase in (
        "propensity model, not an uplift or causal model",
        "production-style batch pipeline",
        "raw and uncalibrated",
        "does not establish privacy or fairness",
        "evaluation_claim=false",
        "status=pending_labels",
        "report_only_until_thresholds_are_approved",
        "consumed final test cannot be reused as a promotion set",
        "randomized campaign experiment",
        "trusted, hash-verified source",
    ):
        assert phrase in document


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
    assert len(references) == 5
    for reference in references:
        assert reference["url"].startswith("https://")
        assert reference["title"]
        assert reference["use"]


def test_issue_files_contain_no_personal_path_or_stale_status() -> None:
    paths = [
        DOCUMENT_PATH,
        MANIFEST_PATH,
        ROOT / "scripts/build_phase5_model_card.py",
        ROOT / "scripts/audit_phase5_model_card.sh",
        ROOT / "tests/test_phase5_model_card.py",
    ]
    stale_words = ("TO" + "DO", "Dra" + "ft", "Provi" + "sional")
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "/" + "Users/" not in text, path
        assert "liyou" + "ming" not in text.lower(), path
        assert not any(re.search(rf"\b{word}\b", text) for word in stale_words), path
