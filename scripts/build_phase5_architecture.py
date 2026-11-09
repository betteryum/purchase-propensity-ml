#!/usr/bin/env python3
"""Build deterministic Phase 5 architecture diagrams and their evidence manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "docs" / "assets" / "architecture"
MANIFEST_PATH = ROOT / "reports" / "phase5" / "architecture_manifest.json"

INK = "#17212B"
MUTED = "#53606D"
LIGHT = "#F4F7F9"
LINE = "#C8D1D9"
BLUE = "#0B73B7"
BLUE_LIGHT = "#E8F3FA"
GREEN = "#008A67"
GREEN_LIGHT = "#E5F5F0"
ORANGE = "#D96500"
ORANGE_LIGHT = "#FFF1E5"
PURPLE = "#6B4BB6"
PURPLE_LIGHT = "#F0ECFA"
GRAY = "#6D7378"
GRAY_LIGHT = "#F0F1F2"
RED = "#B74040"


SOURCE_HASHES = {
    "configs/feature_contract.yaml": (
        "38d89fb1f12e7a3cc9e178913ff870bb157707c4633ebda1ccf403ce3dcf8783"
    ),
    "configs/phase3_final_selection.yaml": (
        "7afe88d0f7f4f2a0f19df241fbbbf34e49e029efc34344f50ee528b7ecc6492f"
    ),
    "configs/phase3_final_test.yaml": (
        "34bc3ede6e795ad7ee719c46b87a80541850d707cba1e3d2b466f9f82ffefec9"
    ),
    "configs/phase3a_rolling_origin.yaml": (
        "b2c9522b2adfff17f5e3db9d5854833bd581c44a34d87ac90cd1878fef50bccb"
    ),
    "configs/phase3a_paired_cluster_bootstrap.yaml": (
        "41a7950048acbe853295b9b3e025844faaeb4ea75bf095f54fdfb152b0745596"
    ),
    "configs/phase4_training.yaml": (
        "173be3084f81a15c99c7835533e86a2ac80b3a04926916790ace58fed1cfaffb"
    ),
    "configs/phase4_artifact.yaml": (
        "f1186b17be3bce852652faabec1e580bbdc7a41b4b42618500b1524481f82f8f"
    ),
    "configs/phase4_scoring.yaml": (
        "073d75c32453839833531b1a4c4e41a2ecbe5c58a157426cad825464d2a35a00"
    ),
    "configs/phase4_prediction_table.yaml": (
        "7a8117fa2cb099707d3ed263eef367a78de080769e295f332846e5b5132f62a7"
    ),
    "configs/phase4_monitoring.yaml": (
        "76128378e4f6b543e4ce81ab529a570174df04ce70fd1882b0f5b6f9927e929f"
    ),
    "configs/phase4_reproduction.yaml": (
        "013ff4bcffabd278147349d940c9a568271a4ba8491a7ebbaeb59924a56dc9db"
    ),
    "reports/phase4/training_receipt.json": (
        "ffab46863a0edfd63948d2b6c482025090a37584b763ef2154d761920185e71b"
    ),
    "reports/phase4/artifact_receipt.json": (
        "842b73f589a37363fa8dc38b723274d41073f6cd28d255a775f69c7793cb17d7"
    ),
    "reports/phase4/batch_scoring_receipt.json": (
        "590a362902b4c762049800490996875557ac9c22262d513587a2c547d4c8af2c"
    ),
    "reports/phase4/prediction_table_receipt.json": (
        "d34f4aadf3ee2a2c327a0b506c31b095690cf93e4fcc68e9a00f68d32449da2e"
    ),
    "reports/phase4/monitoring_receipt.json": (
        "94fd59f6bf3fdf4d9fcb85add237acbc1e41904c6c067448e893953fd0dd6654"
    ),
    "reports/phase4/clean_environment_receipt.json": (
        "1e7112f6d0970b461e72139e8f5f966b78e4156aaf3c0aec7b8161c124f58285"
    ),
    "src/purchase_propensity/training/train.py": (
        "ee1ea233f5a91b48d409a23fdf4be8d4d4f9387e14046148d39aa9b5af7b8f24"
    ),
    "src/purchase_propensity/deployment/artifact.py": (
        "f4a7087901bfe57b9760f787a74ea3f294dd99fb3d889858a2a5f44fb283e38e"
    ),
    "src/purchase_propensity/scoring/score_batch.py": (
        "0ec5ac92b06f6b6e633bdece2e1a22ba878b40a48bd7f81df31d2e411519f932"
    ),
    "src/purchase_propensity/publishing/prediction_table.py": (
        "fb47bf9919c37b2e529e7982a9086ac295e3de528e96d4d47980bea4c7fcbde3"
    ),
    "src/purchase_propensity/publishing/publish_predictions.py": (
        "e1762dd2d44732fafa803b7dc6162cd6e886fb3eb47e5467ad7553d00788116b"
    ),
    "src/purchase_propensity/monitoring/run_monitoring.py": (
        "b703388d294552084d19b21fe4c21cccdb6837ddaeb6ea456da59cb33fde606a"
    ),
    "src/purchase_propensity/reproducibility/clean_environment.py": (
        "15b41b4534fa49775aa712f4bdeeae8c483573c37bff0dc6b29f9a457e5d11e9"
    ),
}


def manifest_data() -> dict[str, Any]:
    """Return the stable, machine-readable architecture claim map."""

    return {
        "protocol_version": "phase5-architecture-v1",
        "issue": 37,
        "purpose": "portfolio_presentation_only",
        "boundaries": {
            "test_accessed": False,
            "model_changed": False,
            "features_changed": False,
            "evaluation_claim_added": False,
            "external_system_write": False,
            "production_deployment_claimed": False,
        },
        "source_hashes": SOURCE_HASHES,
        "figures": [
            {
                "path": "docs/assets/architecture/evaluation-governance.svg",
                "claim": "model selection and locked-test governance",
            },
            {
                "path": "docs/assets/architecture/batch-system-architecture.svg",
                "claim": "implemented production-style batch data flow and lineage",
            },
            {
                "path": "docs/assets/architecture/engineering-assurance.svg",
                "claim": "implemented software assurance layers",
            },
        ],
        "implemented_components": [
            {
                "id": "configuration_training",
                "status": "implemented",
                "evidence": [
                    "configs/phase4_training.yaml",
                    "src/purchase_propensity/training/train.py",
                    "reports/phase4/training_receipt.json",
                ],
            },
            {
                "id": "unified_artifact",
                "status": "implemented",
                "evidence": [
                    "configs/phase4_artifact.yaml",
                    "src/purchase_propensity/deployment/artifact.py",
                    "reports/phase4/artifact_receipt.json",
                ],
            },
            {
                "id": "label_free_batch_scoring",
                "status": "implemented",
                "evidence": [
                    "configs/phase4_scoring.yaml",
                    "src/purchase_propensity/scoring/score_batch.py",
                    "reports/phase4/batch_scoring_receipt.json",
                ],
            },
            {
                "id": "versioned_bigquery_output",
                "status": "demonstrated",
                "evidence": [
                    "configs/phase4_prediction_table.yaml",
                    "src/purchase_propensity/publishing/prediction_table.py",
                    "src/purchase_propensity/publishing/publish_predictions.py",
                    "reports/phase4/prediction_table_receipt.json",
                ],
            },
            {
                "id": "pre_label_monitoring",
                "status": "implemented",
                "evidence": [
                    "configs/phase4_monitoring.yaml",
                    "src/purchase_propensity/monitoring/run_monitoring.py",
                    "reports/phase4/monitoring_receipt.json",
                ],
            },
            {
                "id": "clean_environment_reproduction",
                "status": "implemented",
                "evidence": [
                    "configs/phase4_reproduction.yaml",
                    "src/purchase_propensity/reproducibility/clean_environment.py",
                    "reports/phase4/clean_environment_receipt.json",
                ],
            },
        ],
        "not_implemented": [
            "continuous_cloud_scheduling",
            "automatic_retraining_or_promotion",
            "real_time_serving",
            "mature_post_label_performance_monitoring",
            "production_alert_routing_or_on_call_response",
            "automatic_rollback",
            "campaign_incrementality_or_roi_measurement",
        ],
        "official_references": [
            {
                "title": "MLOps: Continuous delivery and automation pipelines",
                "url": "https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning",
                "use": "separate implemented CI and batch components from absent CD/CT automation",
            },
            {
                "title": "MLflow Tracking",
                "url": "https://www.mlflow.org/docs/latest/tracking/",
                "use": "describe run-level parameters, code versions, metrics, and artifacts as lineage",
            },
            {
                "title": "Introduction to partitioned tables",
                "url": "https://cloud.google.com/bigquery/docs/partitioned-tables",
                "use": "explain the demonstrated partition-and-cluster prediction table",
            },
            {
                "title": "Workflow syntax for GitHub Actions",
                "url": "https://docs.github.com/actions/reference/workflows-and-actions/workflow-syntax",
                "use": "document the read-only CI permission boundary",
            },
            {
                "title": "scikit-learn model persistence",
                "url": "https://scikit-learn.org/stable/model_persistence.html",
                "use": "state trusted-artifact and same-environment constraints for joblib persistence",
            },
        ],
    }


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float

    @property
    def top(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y

    @property
    def bottom(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h

    @property
    def left(self) -> tuple[float, float]:
        return self.x, self.y + self.h / 2

    @property
    def right(self) -> tuple[float, float]:
        return self.x + self.w, self.y + self.h / 2


class Svg:
    def __init__(self, width: int, height: int, title: str, description: str) -> None:
        self.width = width
        self.height = height
        self.parts = [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
                f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
                'aria-labelledby="figure-title figure-description">'
            ),
            f'<title id="figure-title">{escape(title)}</title>',
            f'<desc id="figure-description">{escape(description)}</desc>',
            "<defs>",
            (
                '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
                'markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
                f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{MUTED}"/></marker>'
            ),
            (
                '<marker id="arrow-dashed" viewBox="0 0 10 10" refX="9" refY="5" '
                'markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
                f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{GRAY}"/></marker>'
            ),
            "</defs>",
            '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        ]

    def text(
        self,
        x: float,
        y: float,
        value: str,
        *,
        size: int = 24,
        weight: int = 400,
        fill: str = INK,
        anchor: str = "start",
    ) -> None:
        self.parts.append(
            f'<text x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}">{escape(value)}</text>'
        )

    def header(self, title: str, subtitle: str) -> None:
        self.text(56, 70, title, size=42, weight=700)
        self.text(56, 112, subtitle, size=22, fill=MUTED)

    def box(
        self,
        box: Box,
        title: str,
        lines: list[str],
        *,
        fill: str,
        stroke: str,
        tag: str | None = None,
        dashed: bool = False,
        title_size: int = 23,
        body_size: int = 18,
    ) -> None:
        dash = ' stroke-dasharray="9 7"' if dashed else ""
        self.parts.append(
            f'<rect x="{box.x}" y="{box.y}" width="{box.w}" height="{box.h}" '
            f'rx="16" fill="{fill}" stroke="{stroke}" stroke-width="2.5"{dash}/>'
        )
        if tag:
            tag_w = max(92, 13 * len(tag))
            self.parts.append(
                f'<rect x="{box.x + 18}" y="{box.y + 14}" width="{tag_w}" '
                f'height="30" rx="15" fill="{stroke}"/>'
            )
            self.text(
                box.x + 18 + tag_w / 2,
                box.y + 36,
                tag,
                size=14,
                weight=700,
                fill="#FFFFFF",
                anchor="middle",
            )
            title_y = box.y + 75
        else:
            title_y = box.y + 42
        self.text(box.x + 20, title_y, title, size=title_size, weight=700)
        for index, line in enumerate(lines):
            self.text(
                box.x + 20,
                title_y + 31 + index * 25,
                line,
                size=body_size,
                fill=MUTED,
            )

    def arrow(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        label: str | None = None,
        dashed: bool = False,
        bend: float | None = None,
    ) -> None:
        marker = "arrow-dashed" if dashed else "arrow"
        dash = ' stroke-dasharray="9 7"' if dashed else ""
        if bend is None:
            path = f"M {start[0]} {start[1]} L {end[0]} {end[1]}"
            label_x = (start[0] + end[0]) / 2
            label_y = (start[1] + end[1]) / 2 - 10
        else:
            path = (
                f"M {start[0]} {start[1]} L {bend} {start[1]} "
                f"L {bend} {end[1]} L {end[0]} {end[1]}"
            )
            label_x = bend + 10
            label_y = (start[1] + end[1]) / 2
        self.parts.append(
            f'<path d="{path}" fill="none" stroke="{GRAY}" stroke-width="2.5" '
            f'marker-end="url(#{marker})"{dash}/>'
        )
        if label:
            self.text(label_x, label_y, label, size=15, fill=MUTED, anchor="middle")

    def line(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        stroke: str = LINE,
        width: float = 2,
        dashed: bool = False,
    ) -> None:
        dash = ' stroke-dasharray="8 7"' if dashed else ""
        self.parts.append(
            f'<line x1="{start[0]}" y1="{start[1]}" x2="{end[0]}" '
            f'y2="{end[1]}" stroke="{stroke}" stroke-width="{width}"{dash}/>'
        )

    def legend(self, y: float) -> None:
        self.box(
            Box(56, y, 220, 64),
            "Implemented",
            [],
            fill=BLUE_LIGHT,
            stroke=BLUE,
            title_size=18,
        )
        self.box(
            Box(300, y, 220, 64),
            "Demonstrated",
            [],
            fill=PURPLE_LIGHT,
            stroke=PURPLE,
            title_size=18,
        )
        self.box(
            Box(544, y, 220, 64),
            "Evidence / guardrail",
            [],
            fill=GREEN_LIGHT,
            stroke=GREEN,
            title_size=18,
        )
        self.box(
            Box(788, y, 220, 64),
            "Future only",
            [],
            fill=GRAY_LIGHT,
            stroke=GRAY,
            dashed=True,
            title_size=18,
        )

    def finish(self) -> str:
        return "\n".join([*self.parts, "</svg>", ""])


def escape(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def build_evaluation_governance() -> str:
    svg = Svg(
        1600,
        1120,
        "Evaluation governance",
        "A temporal, validation-only selection path freezes R4 before one-time locked-test access. Phase 3A uses train and validation evidence only, and Phase 5 only presents committed evidence.",
    )
    svg.header(
        "Evaluation governance",
        "Selection, confirmation, and robustness evidence are deliberately separated.",
    )

    contract = Box(80, 190, 300, 180)
    split = Box(455, 190, 300, 180)
    selection = Box(830, 190, 300, 180)
    frozen = Box(1205, 190, 300, 180)
    svg.box(
        contract,
        "Prediction contract",
        [
            "weekly visitor-cutoff",
            "7d + 30d history; 1d gap",
            "purchase in next 14 days",
        ],
        fill=GREEN_LIGHT,
        stroke=GREEN,
        tag="CONTRACT",
    )
    svg.box(
        split,
        "Temporal data policy",
        [
            "train → purge → validation",
            "future test kept inaccessible",
            "no random row split",
        ],
        fill=GREEN_LIGHT,
        stroke=GREEN,
        tag="GUARDRAIL",
    )
    svg.box(
        selection,
        "Validation-only selection",
        [
            "primary: average precision",
            "operational: Lift@1%",
            "raw probability representation",
        ],
        fill=BLUE_LIGHT,
        stroke=BLUE,
        tag="PHASE 3",
    )
    svg.box(
        frozen,
        "Frozen R4",
        [
            "LightGBM · seed 42 · 168 trees",
            "mixed 7d + 30d features",
            "selected before test access",
        ],
        fill=ORANGE_LIGHT,
        stroke=ORANGE,
        tag="DECISION",
    )
    svg.arrow(contract.right, split.left)
    svg.arrow(split.right, selection.left)
    svg.arrow(selection.right, frozen.left)

    locked = Box(245, 520, 460, 205)
    robustness = Box(895, 520, 460, 205)
    svg.box(
        locked,
        "One-time locked final test",
        [
            "confirmation only; no model change",
            "AP 0.053201 · Lift@1% 29.198",
            "weekly-min Lift@1% 20.146",
            "authorization consumed; test stays locked",
        ],
        fill=ORANGE_LIGHT,
        stroke=ORANGE,
        tag="CONSUMED",
    )
    svg.box(
        robustness,
        "Phase 3A robustness audits",
        [
            "rolling-origin temporal backtest",
            "seed stability · visitor bootstrap",
            "predefined validation slices",
            "train / validation only; test_accessed=false",
        ],
        fill=BLUE_LIGHT,
        stroke=BLUE,
        tag="NO TEST",
    )
    svg.arrow(frozen.bottom, locked.top, bend=475)
    svg.arrow(frozen.bottom, robustness.top, bend=1125)

    presentation = Box(450, 850, 700, 155)
    svg.box(
        presentation,
        "Phase 5: evidence presentation only",
        [
            "reuse committed metrics, uncertainty, limitations, and lineage",
            "no retraining · no rescoring · no threshold selection · no new claim",
        ],
        fill=GREEN_LIGHT,
        stroke=GREEN,
        tag="PORTFOLIO",
    )
    svg.arrow(locked.bottom, (650, 850), bend=475)
    svg.arrow(robustness.bottom, (950, 850), bend=1125)
    svg.text(
        800,
        1060,
        "The test result confirms one frozen decision; it does not reopen model selection.",
        size=20,
        weight=700,
        fill=RED,
        anchor="middle",
    )
    return svg.finish()


def build_batch_architecture() -> str:
    svg = Svg(
        1800,
        1280,
        "Production-style batch architecture",
        "Versioned configuration drives training and a unified preprocessing-plus-classifier artifact. Label-free weekly inputs are scored, ranked, written to versioned output, and checked by pre-label monitoring. Dashed components are future work.",
    )
    svg.header(
        "Production-style batch architecture",
        "Implemented Phase 4 flow, lineage controls, and explicit non-production boundaries.",
    )
    svg.text(56, 166, "MODEL BUILD", size=17, weight=700, fill=BLUE)
    svg.line((56, 177), (1744, 177))
    config = Box(70, 210, 315, 165)
    train = Box(465, 210, 315, 165)
    artifact = Box(860, 210, 365, 165)
    receipt = Box(1305, 210, 420, 165)
    svg.box(
        config,
        "Versioned training config",
        [
            "frozen R4 parameters",
            "feature contract + fit splits",
            "test_accessed=false",
        ],
        fill=GREEN_LIGHT,
        stroke=GREEN,
        tag="CONTROL",
    )
    svg.box(
        train,
        "Configuration-driven train",
        ["train + validation fit", "2,421,644 rows", "24 raw → 186 transformed"],
        fill=BLUE_LIGHT,
        stroke=BLUE,
        tag="IMPLEMENTED",
    )
    svg.box(
        artifact,
        "Unified model artifact",
        [
            "preprocessor + classifier",
            "format v1 · hash verified",
            "reload prediction parity = exact",
        ],
        fill=BLUE_LIGHT,
        stroke=BLUE,
        tag="IMPLEMENTED",
    )
    svg.box(
        receipt,
        "Build lineage",
        [
            "Git commit · MLflow run",
            "config + receipt + SHA-256",
            "runtime package versions",
        ],
        fill=GREEN_LIGHT,
        stroke=GREEN,
        tag="EVIDENCE",
    )
    svg.arrow(config.right, train.left)
    svg.arrow(train.right, artifact.left)
    svg.arrow(artifact.right, receipt.left)

    svg.text(56, 445, "WEEKLY BATCH SCORE", size=17, weight=700, fill=BLUE)
    svg.line((56, 456), (1744, 456))
    batch_input = Box(70, 490, 315, 180)
    scoring = Box(465, 490, 315, 180)
    ranking = Box(860, 490, 365, 180)
    output = Box(1305, 490, 420, 180)
    svg.box(
        batch_input,
        "Eligible visitor-cutoffs",
        [
            "one cutoff per batch",
            "24 contracted features",
            "labels and split forbidden",
        ],
        fill=GREEN_LIGHT,
        stroke=GREEN,
        tag="LABEL-FREE",
    )
    svg.box(
        scoring,
        "Load + validate + score",
        [
            "artifact hash checked first",
            "same bundled preprocessing",
            "raw purchase probability",
        ],
        fill=BLUE_LIGHT,
        stroke=BLUE,
        tag="IMPLEMENTED",
    )
    svg.box(
        ranking,
        "Deterministic rank",
        ["probability descending", "visitor ID tie-break", "Top 1% selection flag"],
        fill=BLUE_LIGHT,
        stroke=BLUE,
        tag="IMPLEMENTED",
    )
    svg.box(
        output,
        "Versioned prediction output",
        [
            "visitor · cutoff · probability",
            "rank · selection · model",
            "artifact hash · batch ID",
        ],
        fill=BLUE_LIGHT,
        stroke=BLUE,
        tag="SCHEMA V1",
    )
    svg.arrow(batch_input.right, scoring.left)
    svg.arrow(scoring.right, ranking.left)
    svg.arrow(ranking.right, output.left)
    svg.arrow((1042, 375), (622, 490), label="trusted artifact", bend=1042)

    svg.text(56, 745, "PUBLISH + OBSERVE", size=17, weight=700, fill=PURPLE)
    svg.line((56, 756), (1744, 756))
    bigquery = Box(130, 800, 470, 190)
    monitoring = Box(665, 800, 470, 190)
    pending = Box(1200, 800, 470, 190)
    svg.box(
        bigquery,
        "BigQuery predictions_v1",
        [
            "59,752-row demonstration write",
            "partition: scored_at_utc",
            "cluster: cutoff · model · batch · visitor",
            "idempotent retry verified",
        ],
        fill=PURPLE_LIGHT,
        stroke=PURPLE,
        tag="DEMONSTRATED",
    )
    svg.box(
        monitoring,
        "Pre-label monitoring",
        [
            "schema · rows · identifiers · missingness",
            "feature and prediction drift",
            "selection count + lineage",
            "50 checks · 0 warning · 0 failure",
        ],
        fill=BLUE_LIGHT,
        stroke=BLUE,
        tag="IMPLEMENTED",
    )
    svg.box(
        pending,
        "Delayed outcomes + operations",
        [
            "AP / Lift / log loss / Brier after labels",
            "alert routing · rollback · retraining",
            "campaign incrementality and ROI",
            "not available in this portfolio dataset",
        ],
        fill=GRAY_LIGHT,
        stroke=GRAY,
        tag="FUTURE ONLY",
        dashed=True,
    )
    svg.arrow(output.bottom, bigquery.top, bend=1530)
    svg.arrow(output.bottom, monitoring.top, bend=900)
    svg.arrow(monitoring.right, pending.left, dashed=True)

    svg.legend(1080)
    svg.text(
        56,
        1232,
        "Scope: a tested, reproducible batch pipeline—not real-time serving, enterprise orchestration, or a live campaign system.",
        size=20,
        weight=700,
        fill=RED,
    )
    return svg.finish()


def build_engineering_assurance() -> str:
    svg = Svg(
        1700,
        1130,
        "Engineering assurance layers",
        "Unit tests verify feature logic, a synthetic integration test verifies the train-to-score boundary, a shared quality gate runs locally and in read-only CI, and a non-editable wheel is reproduced in a clean Python 3.11 environment.",
    )
    svg.header(
        "Engineering assurance layers",
        "Each layer catches a different failure mode; none is a substitute for the others.",
    )

    rows = [205, 405, 605, 805]
    labels = [
        (
            "1",
            "Feature logic",
            "wrong window, gap, aggregation, category, or missing-value behavior",
        ),
        (
            "2",
            "Train-to-score integration",
            "incompatible contracts across package, reload, predict, rank, or Parquet I/O",
        ),
        (
            "3",
            "Shared local + CI gate",
            "lint, format, or regression failures that differ between environments",
        ),
        (
            "4",
            "Clean wheel reproduction",
            "editable-install assumptions, undeclared dependencies, or path coupling",
        ),
    ]
    inputs = [
        (
            "Reference feature rules",
            ["synthetic boundary cases", "no BigQuery or MLflow"],
        ),
        ("Synthetic dataset", ["no production snapshot", "no locked test"]),
        ("Repository source", ["ruff check + format", "full pytest suite"]),
        ("Fresh clone + Python 3.11", ["non-editable wheel", "sensitive env removed"]),
    ]
    checks = [
        ("Unit tests", ["window + availability gap", "contract and edge cases"]),
        (
            "End-to-end boundary",
            ["train → package → reload", "score → rank → write → reload"],
        ),
        (
            "scripts/quality_gate.sh",
            ["same command locally and CI", "GitHub token: contents read"],
        ),
        (
            "Isolated reproduction",
            ["quality gate + integration", "wheel and dependency freeze"],
        ),
    ]
    evidence = [
        (
            "Logic confidence",
            ["calculation behavior verified", "not a performance claim"],
        ),
        (
            "Interface confidence",
            ["software boundaries connect", "not a model-score test"],
        ),
        ("Change confidence", ["push / PR / manual trigger", "no cloud credentials"]),
        (
            "Portability evidence",
            ["218 repository tests", "wheel SHA + MLflow receipt"],
        ),
    ]

    for index, y in enumerate(rows):
        number, title, risk = labels[index]
        svg.parts.append(f'<circle cx="82" cy="{y + 70}" r="32" fill="{INK}"/>')
        svg.text(
            82, y + 80, number, size=24, weight=700, fill="#FFFFFF", anchor="middle"
        )
        svg.text(135, y + 40, title, size=24, weight=700)
        svg.text(135, y + 72, "Risk: " + risk, size=16, fill=MUTED)

        source_box = Box(135, y + 92, 380, 118)
        check_box = Box(660, y + 92, 380, 118)
        result_box = Box(1185, y + 92, 380, 118)
        svg.box(
            source_box,
            inputs[index][0],
            inputs[index][1],
            fill=GREEN_LIGHT,
            stroke=GREEN,
            title_size=20,
            body_size=16,
        )
        svg.box(
            check_box,
            checks[index][0],
            checks[index][1],
            fill=BLUE_LIGHT,
            stroke=BLUE,
            title_size=20,
            body_size=16,
        )
        svg.box(
            result_box,
            evidence[index][0],
            evidence[index][1],
            fill=PURPLE_LIGHT,
            stroke=PURPLE,
            title_size=20,
            body_size=16,
        )
        svg.arrow(source_box.right, check_box.left)
        svg.arrow(check_box.right, result_box.left)

    svg.text(
        850,
        1078,
        "Together: logic correctness + interface compatibility + change control + environment portability.",
        size=21,
        weight=700,
        fill=INK,
        anchor="middle",
    )
    return svg.finish()


def generated_files() -> dict[Path, str]:
    return {
        ASSET_DIR / "evaluation-governance.svg": build_evaluation_governance(),
        ASSET_DIR / "batch-system-architecture.svg": build_batch_architecture(),
        ASSET_DIR / "engineering-assurance.svg": build_engineering_assurance(),
        MANIFEST_PATH: json.dumps(manifest_data(), indent=2, sort_keys=True) + "\n",
    }


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_files(expected: dict[Path, str]) -> bool:
    mismatches: list[str] = []
    for path, content in expected.items():
        if not path.is_file():
            mismatches.append(f"missing: {path.relative_to(ROOT)}")
        elif path.read_text(encoding="utf-8") != content:
            mismatches.append(f"stale: {path.relative_to(ROOT)}")
    if mismatches:
        for mismatch in mismatches:
            print(mismatch)
        print("PHASE5_ARCHITECTURE_FIGURES=FAIL")
        return False
    print("PHASE5_ARCHITECTURE_FIGURES=PASS")
    return True


def write_files(expected: dict[Path, str]) -> None:
    for path, content in expected.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            handle.write(content)
            temporary = Path(handle.name)
        temporary.replace(path)
        print(f"wrote {path.relative_to(ROOT)} sha256={file_sha256(path)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build deterministic Phase 5 architecture artifacts."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if committed outputs differ from deterministic generation",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expected = generated_files()
    if args.check:
        raise SystemExit(0 if check_files(expected) else 1)
    write_files(expected)
    if not check_files(expected):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
