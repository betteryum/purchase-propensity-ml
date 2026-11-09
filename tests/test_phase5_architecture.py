from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "portfolio" / "architecture.md"
MANIFEST = ROOT / "reports" / "phase5" / "architecture_manifest.json"
BUILDER = ROOT / "scripts" / "build_phase5_architecture.py"
FIGURES = (
    ROOT / "docs" / "assets" / "architecture" / "evaluation-governance.svg",
    ROOT / "docs" / "assets" / "architecture" / "batch-system-architecture.svg",
    ROOT / "docs" / "assets" / "architecture" / "engineering-assurance.svg",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest() -> dict[str, object]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def load_builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "phase5_architecture_builder", BUILDER
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_required_files_exist() -> None:
    for path in (DOC, MANIFEST, BUILDER, *FIGURES):
        assert path.is_file(), path


def test_manifest_boundaries_are_presentation_only() -> None:
    manifest = load_manifest()
    assert manifest["protocol_version"] == "phase5-architecture-v1"
    assert manifest["issue"] == 37
    assert manifest["purpose"] == "portfolio_presentation_only"
    assert manifest["boundaries"] == {
        "evaluation_claim_added": False,
        "external_system_write": False,
        "features_changed": False,
        "model_changed": False,
        "production_deployment_claimed": False,
        "test_accessed": False,
    }


def test_manifest_source_hashes_match_committed_evidence() -> None:
    source_hashes = load_manifest()["source_hashes"]
    assert isinstance(source_hashes, dict)
    assert len(source_hashes) >= 24
    for relative, expected in source_hashes.items():
        path = ROOT / relative
        assert path.is_file(), relative
        assert sha256(path) == expected, relative


def test_implemented_components_have_hashed_evidence() -> None:
    manifest = load_manifest()
    source_hashes = manifest["source_hashes"]
    assert isinstance(source_hashes, dict)
    components = manifest["implemented_components"]
    assert isinstance(components, list)
    statuses = {component["status"] for component in components}
    assert statuses == {"implemented", "demonstrated"}
    for component in components:
        assert component["evidence"]
        for relative in component["evidence"]:
            assert relative in source_hashes


def test_future_only_boundary_is_complete() -> None:
    absent = set(load_manifest()["not_implemented"])
    assert {
        "continuous_cloud_scheduling",
        "automatic_retraining_or_promotion",
        "real_time_serving",
        "mature_post_label_performance_monitoring",
        "production_alert_routing_or_on_call_response",
        "automatic_rollback",
        "campaign_incrementality_or_roi_measurement",
    } <= absent


def test_figures_match_deterministic_generation() -> None:
    generated = load_builder().generated_files()
    for path in (*FIGURES, MANIFEST):
        assert path in generated
        assert path.read_text(encoding="utf-8") == generated[path]


def test_svgs_are_accessible_and_self_contained() -> None:
    namespace = {"svg": "http://www.w3.org/2000/svg"}
    for path in FIGURES:
        raw = path.read_text(encoding="utf-8")
        root = ET.fromstring(raw)
        assert root.attrib["role"] == "img"
        assert root.attrib["aria-labelledby"] == "figure-title figure-description"
        assert root.find("svg:title", namespace) is not None
        assert root.find("svg:desc", namespace) is not None
        assert "<image" not in raw
        assert "http://www.w3.org/1999/xlink" not in raw


def test_svgs_encode_implementation_status_visually() -> None:
    batch = FIGURES[1].read_text(encoding="utf-8")
    assert "IMPLEMENTED" in batch
    assert "DEMONSTRATED" in batch
    assert "FUTURE ONLY" in batch
    assert "stroke-dasharray" in batch
    evaluation = FIGURES[0].read_text(encoding="utf-8")
    assert "CONSUMED" in evaluation
    assert "NO TEST" in evaluation


def test_document_internal_links_resolve() -> None:
    text = DOC.read_text(encoding="utf-8")
    targets = re.findall(r"!?(?:\[[^\]]*\])\(([^)]+)\)", text)
    local_targets = [target for target in targets if not target.startswith("https://")]
    assert len(local_targets) >= 25
    for target in local_targets:
        path = (DOC.parent / target.split("#", 1)[0]).resolve()
        assert path.exists(), target


def test_document_distinguishes_claim_status() -> None:
    text = DOC.read_text(encoding="utf-8")
    normalized = " ".join(text.split())
    required = (
        "production-style batch pipeline",
        "not a claim that a company is running it as a production service",
        "Delayed performance is explicitly `pending_labels`",
        "does **not** claim live AP",
        "not continuous cloud scheduling",
        "not claims of large-scale production incidents",
        "no retraining, no rescoring, no threshold selection, and no new evaluation claim",
    )
    for phrase in required:
        assert phrase in normalized


def test_document_explains_all_three_planes() -> None:
    text = DOC.read_text(encoding="utf-8")
    for plane in ("Data plane", "Control plane", "Evidence plane"):
        assert plane in text
    for identity in ("batch ID", "artifact hash", "Git commit", "MLflow run"):
        assert identity in text


def test_official_reference_urls_are_pinned_in_manifest() -> None:
    references = load_manifest()["official_references"]
    assert isinstance(references, list)
    urls = {reference["url"] for reference in references}
    assert len(urls) == 5
    assert all(url.startswith("https://") for url in urls)
    assert any("cloud.google.com/architecture/mlops" in url for url in urls)
    assert any("docs.github.com/actions" in url for url in urls)
    assert any("scikit-learn.org/stable/model_persistence" in url for url in urls)


def test_receipts_support_diagram_counts_and_lineage() -> None:
    training = json.loads(
        (ROOT / "reports" / "phase4" / "training_receipt.json").read_text()
    )
    scoring = json.loads(
        (ROOT / "reports" / "phase4" / "batch_scoring_receipt.json").read_text()
    )
    monitoring = json.loads(
        (ROOT / "reports" / "phase4" / "monitoring_receipt.json").read_text()
    )
    assert training["fit_rows"] == 2_421_644
    assert training["raw_feature_count"] == 24
    assert training["transformed_feature_count"] == 186
    assert scoring["input_rows"] == scoring["output_rows"] == 59_752
    assert scoring["selected_top_1pct_rows"] == 598
    assert scoring["labels_included"] is False
    assert monitoring["delayed_performance_status"] == "pending_labels"
    assert monitoring["failure_count"] == monitoring["warning_count"] == 0


def test_artifact_and_table_contracts_support_diagram() -> None:
    artifact = json.loads(
        (ROOT / "reports" / "phase4" / "artifact_receipt.json").read_text()
    )
    table = json.loads(
        (ROOT / "reports" / "phase4" / "prediction_table_receipt.json").read_text()
    )
    assert artifact["pipeline_steps"] == ["preprocessor", "classifier"]
    assert artifact["prediction_max_absolute_difference"] == 0.0
    assert table["schema_version"] == "prediction-output-v1"
    assert table["partition_field"] == "scored_at_utc"
    assert table["clustering_fields"] == [
        "cutoff_date",
        "model_name",
        "batch_id",
        "visitor_id",
    ]
    assert table["published_rows"] == 59_752


def test_no_personal_path_or_stale_status_language() -> None:
    files = (DOC, MANIFEST, BUILDER, *FIGURES)
    personal = re.compile(r"/(?:Users|home)/[^/\s]+/")
    stale = re.compile(r"\b(?:TODO|TBD|Draft|Provisional)\b", re.IGNORECASE)
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert personal.search(text) is None, path
        assert stale.search(text) is None, path
