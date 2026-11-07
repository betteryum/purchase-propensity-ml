from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from google.cloud import bigquery
from mlflow import MlflowClient

from purchase_propensity.project_paths import project_root
from purchase_propensity.publishing.prediction_table import (
    OUTPUT_SCHEMA_VERSION,
    PUBLISHING_PROTOCOL,
    decide_write_action,
)
from purchase_propensity.publishing.publish_predictions import (
    full_table_id,
    query_batch_summary,
    read_config,
    validate_table_contract,
)
from purchase_propensity.tracking.mlflow_utils import sqlite_tracking_uri

ROOT = project_root()
DEFAULT_CONFIG = ROOT / "configs" / "phase4_prediction_table.yaml"
DEFAULT_RECEIPT = ROOT / "reports" / "phase4" / "prediction_table_receipt.json"


def validate_receipt(receipt: dict[str, Any], config: dict[str, Any]) -> None:
    expected = {
        "issue": 30,
        "protocol_version": PUBLISHING_PROTOCOL,
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "scoring_run_id": "8a3073a6ece44fd1ae764df3d3980f03",
        "batch_id": "9eadc9f80c5ab0058fdf4022",
        "cutoff_date": "2016-09-05",
        "table_id": full_table_id(config),
        "table_location": "US",
        "partition_field": "scored_at_utc",
        "require_partition_filter": True,
        "clustering_fields": [
            "cutoff_date",
            "model_name",
            "batch_id",
            "visitor_id",
        ],
        "published_rows": 59_752,
        "distinct_visitor_cutoffs": 59_752,
        "selected_top_1pct_rows": 598,
        "model_name": "lgbm_r4_stochastic_regularized",
        "artifact_sha256": (
            "4e82e81d67d856ca8fc14506c7fc8723caa96a4eb39e0ea2ef341b7f8478c704"
        ),
        "labels_included": False,
        "test_accessed": False,
        "evaluation_claim": False,
    }
    for key, expected_value in expected.items():
        if receipt.get(key) != expected_value:
            raise ValueError(
                f"Publishing receipt field {key!r} differs from the contract: "
                f"{receipt.get(key)!r} != {expected_value!r}"
            )
    if receipt.get("write_action") not in {"append", "already_present"}:
        raise ValueError("Publishing receipt has an invalid write action.")
    if receipt.get("git", {}).get("git.dirty") != "false":
        raise ValueError("Publishing evidence was generated from a dirty worktree.")
    if not receipt.get("publishing_run_id"):
        raise ValueError("Publishing receipt is missing its MLflow run ID.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the Issue #30 BigQuery prediction table."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--tracking-uri", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_config(args.config.resolve())
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    validate_receipt(receipt, config)
    destination = config["destination"]
    client = bigquery.Client(
        project=destination["project"],
        location=destination["location"],
    )
    table = client.get_table(receipt["table_id"])
    validate_table_contract(table, config)
    summary = query_batch_summary(
        client,
        table_id=receipt["table_id"],
        scored_at_utc=receipt["scored_at_utc"],
        cutoff_date=receipt["cutoff_date"],
        batch_id=receipt["batch_id"],
        location=receipt["table_location"],
    )
    action = decide_write_action(
        summary,
        expected_rows=receipt["published_rows"],
        expected_selected=receipt["selected_top_1pct_rows"],
        expected_model_name=receipt["model_name"],
        expected_artifact_sha256=receipt["artifact_sha256"],
        expected_scoring_run_id=receipt["scoring_run_id"],
        expected_input_sha256=receipt["input_sha256"],
        expected_local_output_sha256=receipt["local_output_sha256"],
        expected_schema_version=receipt["schema_version"],
    )
    if action != "already_present" or summary is None:
        raise ValueError("BigQuery does not contain the accepted batch.")

    mlflow_client = MlflowClient(
        tracking_uri=args.tracking_uri or sqlite_tracking_uri()
    )
    run = mlflow_client.get_run(receipt["publishing_run_id"])
    required_tags = {
        "phase": "phase-4",
        "issue": "30",
        "run_stage": "versioned_prediction_table_write",
        "table_id": receipt["table_id"],
        "schema_version": receipt["schema_version"],
        "batch_id": receipt["batch_id"],
        "scoring_run_id": receipt["scoring_run_id"],
        "test_accessed": "false",
        "evaluation_claim": "false",
        "git.dirty": "false",
    }
    for key, expected_value in required_tags.items():
        if run.data.tags.get(key) != expected_value:
            raise ValueError(f"MLflow tag {key!r} differs from the publishing receipt.")

    print("Issue #30 acceptance checks passed")
    print(f"Run ID: {receipt['publishing_run_id']}")
    print(f"Table: {receipt['table_id']}")
    print(f"Schema version: {receipt['schema_version']}")
    print(f"Partition field: {receipt['partition_field']}")
    print(f"Clustering: {', '.join(receipt['clustering_fields'])}")
    print(f"Batch ID: {receipt['batch_id']}")
    print(f"Rows: {summary.row_count:,}")
    print(f"Distinct visitor-cutoffs: {summary.distinct_visitor_cutoffs:,}")
    print(f"Selected top 1%: {summary.selected_count:,}")
    print("Idempotent retry state: already_present")
    print("Labels included: false")
    print("Test accessed: false")
    print("Evaluation claim: false")


if __name__ == "__main__":
    main()
