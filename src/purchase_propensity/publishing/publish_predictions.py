from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import yaml
from google.api_core.exceptions import Conflict, NotFound
from google.cloud import bigquery

from purchase_propensity.deployment.artifact import file_sha256
from purchase_propensity.project_paths import project_root
from purchase_propensity.publishing.prediction_table import (
    OUTPUT_SCHEMA_VERSION,
    PUBLISHING_PROTOCOL,
    BatchSummary,
    build_upload_frame,
    decide_write_action,
    prediction_table_schema,
    schema_signature,
    validate_scoring_receipt,
)
from purchase_propensity.tracking.mlflow_utils import (
    configure_tracking,
    git_metadata,
)

ROOT = project_root()
DEFAULT_CONFIG = ROOT / "configs" / "phase4_prediction_table.yaml"


def read_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if config.get("version") != PUBLISHING_PROTOCOL:
        raise ValueError("Prediction-table config has an unexpected protocol.")
    if config.get("issue") != 30:
        raise ValueError("Prediction-table config is not assigned to Issue #30.")
    if config["destination"]["schema_version"] != OUTPUT_SCHEMA_VERSION:
        raise ValueError("Prediction-table schema version is unsupported.")
    return config


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def full_table_id(config: dict[str, Any]) -> str:
    destination = config["destination"]
    return ".".join(
        [destination["project"], destination["dataset"], destination["table"]]
    )


def create_or_validate_table(
    client: bigquery.Client,
    config: dict[str, Any],
) -> bigquery.Table:
    destination = config["destination"]
    table_id = full_table_id(config)
    try:
        table = client.get_table(table_id)
    except NotFound:
        table = bigquery.Table(table_id, schema=prediction_table_schema())
        table.description = "Versioned batch purchase-propensity predictions"
        table.time_partitioning = bigquery.TimePartitioning(
            type_=bigquery.TimePartitioningType.DAY,
            field=destination["partition_field"],
        )
        table.require_partition_filter = bool(destination["require_partition_filter"])
        table.clustering_fields = destination["clustering_fields"]
        table.labels = {
            "project": "purchase-propensity-ml",
            "phase": "phase-4",
            "schema_version": "v1",
        }
        client.create_table(table)
        table = client.get_table(table_id)

    validate_table_contract(table, config)
    return table


def validate_table_contract(
    table: bigquery.Table,
    config: dict[str, Any],
) -> None:
    destination = config["destination"]
    if schema_signature(table.schema) != schema_signature(prediction_table_schema()):
        raise ValueError("Existing destination table schema differs from v1.")
    if table.time_partitioning is None:
        raise ValueError("Destination table is not partitioned.")
    if table.time_partitioning.field != destination["partition_field"]:
        raise ValueError("Destination partition field differs from config.")
    if bool(table.require_partition_filter) != bool(
        destination["require_partition_filter"]
    ):
        raise ValueError("Destination partition-filter requirement differs.")
    if list(table.clustering_fields or []) != list(destination["clustering_fields"]):
        raise ValueError("Destination clustering fields differ from config.")


def query_batch_summary(
    client: bigquery.Client,
    *,
    table_id: str,
    scored_at_utc: str,
    cutoff_date: str,
    batch_id: str,
    location: str,
) -> BatchSummary | None:
    scored_at = datetime.fromisoformat(scored_at_utc)
    if scored_at.tzinfo is None:
        raise ValueError("Scoring timestamp must include a timezone.")
    scored_start = scored_at.astimezone(UTC).replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    )
    scored_end = scored_start + timedelta(days=1)
    query = f"""
    SELECT
      COUNT(*) AS row_count,
      COUNT(DISTINCT FORMAT('%s|%s', visitor_id, CAST(cutoff_date AS STRING)))
        AS distinct_visitor_cutoffs,
      COUNTIF(selected_top_1pct) AS selected_count,
      ARRAY_AGG(DISTINCT model_name ORDER BY model_name) AS model_names,
      ARRAY_AGG(DISTINCT artifact_sha256 ORDER BY artifact_sha256)
        AS artifact_hashes,
      ARRAY_AGG(DISTINCT scoring_run_id ORDER BY scoring_run_id)
        AS scoring_run_ids,
      ARRAY_AGG(DISTINCT input_sha256 ORDER BY input_sha256) AS input_hashes,
      ARRAY_AGG(DISTINCT local_output_sha256 ORDER BY local_output_sha256)
        AS local_output_hashes,
      ARRAY_AGG(DISTINCT output_schema_version ORDER BY output_schema_version)
        AS schema_versions
    FROM `{table_id}`
    WHERE scored_at_utc >= @scored_start
      AND scored_at_utc < @scored_end
      AND cutoff_date = @cutoff_date
      AND batch_id = @batch_id
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("scored_start", "TIMESTAMP", scored_start),
            bigquery.ScalarQueryParameter("scored_end", "TIMESTAMP", scored_end),
            bigquery.ScalarQueryParameter(
                "cutoff_date", "DATE", date.fromisoformat(cutoff_date)
            ),
            bigquery.ScalarQueryParameter("batch_id", "STRING", batch_id),
        ]
    )
    row = next(
        iter(
            client.query(
                query,
                job_config=job_config,
                location=location,
            ).result()
        )
    )
    if int(row["row_count"]) == 0:
        return None
    return BatchSummary(
        row_count=int(row["row_count"]),
        distinct_visitor_cutoffs=int(row["distinct_visitor_cutoffs"]),
        selected_count=int(row["selected_count"]),
        model_names=tuple(row["model_names"]),
        artifact_hashes=tuple(row["artifact_hashes"]),
        scoring_run_ids=tuple(row["scoring_run_ids"]),
        input_hashes=tuple(row["input_hashes"]),
        local_output_hashes=tuple(row["local_output_hashes"]),
        schema_versions=tuple(row["schema_versions"]),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Publish one scored batch to the versioned BigQuery table."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = read_config(config_path)
    source = config["source"]
    destination = config["destination"]
    scoring_receipt_path = ROOT / source["scoring_receipt_path"]
    scoring_receipt = read_json(scoring_receipt_path)
    validate_scoring_receipt(scoring_receipt, config)
    predictions_path = ROOT / scoring_receipt["output_path"]
    if file_sha256(predictions_path) != scoring_receipt["output_sha256"]:
        raise ValueError("Local predictions SHA-256 differs from its receipt.")
    predictions = pd.read_parquet(predictions_path)
    upload = build_upload_frame(
        predictions,
        scoring_receipt,
        schema_version=destination["schema_version"],
    )

    client = bigquery.Client(
        project=destination["project"],
        location=destination["location"],
    )
    dataset_id = f"{destination['project']}.{destination['dataset']}"
    dataset = client.get_dataset(dataset_id)
    if dataset.location.upper() != destination["location"].upper():
        raise ValueError(
            f"Dataset location {dataset.location!r} differs from "
            f"{destination['location']!r}."
        )
    print("BigQuery publishing preflight passed")
    print(f"Project: {client.project}")
    print(f"Dataset: {dataset_id}")
    print(f"Dataset location: {dataset.location}")
    print(f"Destination: {full_table_id(config)}")
    print(f"Rows ready: {len(upload):,}")
    print(f"Batch ID: {scoring_receipt['batch_id']}")
    print("Test accessed: false")
    if args.preflight:
        print("Preflight-only mode completed; no table was created or written.")
        return

    git_tags = git_metadata(ROOT)
    if (
        config["tracking"]["require_clean_git"]
        and git_tags["git.dirty"] != "false"
        and not args.allow_dirty
    ):
        raise RuntimeError(
            "Final Issue #30 evidence requires a clean Git worktree. "
            "Commit the implementation before publishing."
        )

    table = create_or_validate_table(client, config)
    table_id = full_table_id(config)
    expected_selected = math.ceil(len(upload) * 0.01)
    summary = query_batch_summary(
        client,
        table_id=table_id,
        scored_at_utc=scoring_receipt["created_at_utc"],
        cutoff_date=scoring_receipt["cutoff_date"],
        batch_id=scoring_receipt["batch_id"],
        location=destination["location"],
    )
    action = decide_write_action(
        summary,
        expected_rows=len(upload),
        expected_selected=expected_selected,
        expected_model_name=scoring_receipt["model_name"],
        expected_artifact_sha256=scoring_receipt["artifact_sha256"],
        expected_scoring_run_id=scoring_receipt["scoring_run_id"],
        expected_input_sha256=scoring_receipt["input_sha256"],
        expected_local_output_sha256=scoring_receipt["output_sha256"],
        expected_schema_version=destination["schema_version"],
    )

    load_job_id: str | None = None
    if action == "append":
        load_job_id = f"phase4_predictions_v2_{scoring_receipt['batch_id']}"
        load_config = bigquery.LoadJobConfig(
            schema=prediction_table_schema(),
            write_disposition=bigquery.WriteDisposition.WRITE_APPEND,
        )
        try:
            job = client.load_table_from_dataframe(
                upload,
                table,
                job_config=load_config,
                job_id=load_job_id,
                location=destination["location"],
            )
        except Conflict:
            job = client.get_job(
                load_job_id,
                project=destination["project"],
                location=destination["location"],
            )
        job.result()

    final_summary = query_batch_summary(
        client,
        table_id=table_id,
        scored_at_utc=scoring_receipt["created_at_utc"],
        cutoff_date=scoring_receipt["cutoff_date"],
        batch_id=scoring_receipt["batch_id"],
        location=destination["location"],
    )
    final_action = decide_write_action(
        final_summary,
        expected_rows=len(upload),
        expected_selected=expected_selected,
        expected_model_name=scoring_receipt["model_name"],
        expected_artifact_sha256=scoring_receipt["artifact_sha256"],
        expected_scoring_run_id=scoring_receipt["scoring_run_id"],
        expected_input_sha256=scoring_receipt["input_sha256"],
        expected_local_output_sha256=scoring_receipt["output_sha256"],
        expected_schema_version=destination["schema_version"],
    )
    if final_action != "already_present" or final_summary is None:
        raise RuntimeError("Published batch failed post-write validation.")

    client_mlflow, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri,
        experiment_name=config["tracking"]["experiment_name"],
    )
    client_mlflow.set_experiment_tag(experiment_id, "stage", "pipeline")
    client_mlflow.set_experiment_tag(experiment_id, "issue", "30")
    tags = {
        "project": "purchase-propensity-ml",
        "phase": "phase-4",
        "issue": "30",
        "run_stage": "versioned_prediction_table_write",
        "table_id": table_id,
        "schema_version": destination["schema_version"],
        "batch_id": scoring_receipt["batch_id"],
        "scoring_run_id": scoring_receipt["scoring_run_id"],
        "write_action": action,
        "test_accessed": "false",
        "evaluation_claim": "false",
        **git_tags,
    }
    receipt_path = ROOT / config["outputs"]["receipt_path"]
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with mlflow.start_run(
        run_name="phase4_versioned_prediction_table_write",
        tags=tags,
    ) as run:
        receipt = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "issue": 30,
            "protocol_version": PUBLISHING_PROTOCOL,
            "schema_version": destination["schema_version"],
            "publishing_run_id": run.info.run_id,
            "scoring_run_id": scoring_receipt["scoring_run_id"],
            "batch_id": scoring_receipt["batch_id"],
            "scored_at_utc": scoring_receipt["created_at_utc"],
            "cutoff_date": scoring_receipt["cutoff_date"],
            "table_id": table_id,
            "table_location": destination["location"],
            "partition_field": destination["partition_field"],
            "require_partition_filter": destination["require_partition_filter"],
            "clustering_fields": destination["clustering_fields"],
            "write_action": action,
            "load_job_id": load_job_id,
            "published_rows": final_summary.row_count,
            "distinct_visitor_cutoffs": (final_summary.distinct_visitor_cutoffs),
            "selected_top_1pct_rows": final_summary.selected_count,
            "model_name": scoring_receipt["model_name"],
            "artifact_sha256": scoring_receipt["artifact_sha256"],
            "input_sha256": scoring_receipt["input_sha256"],
            "local_output_sha256": scoring_receipt["output_sha256"],
            "git": git_tags,
            "labels_included": False,
            "test_accessed": False,
            "evaluation_claim": False,
        }
        receipt_path.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        mlflow.log_params(
            {
                "table_id": table_id,
                "schema_version": destination["schema_version"],
                "batch_id": scoring_receipt["batch_id"],
                "cutoff_date": scoring_receipt["cutoff_date"],
                "write_action": action,
            }
        )
        mlflow.log_metrics(
            {
                "published_rows": float(final_summary.row_count),
                "distinct_visitor_cutoffs": float(
                    final_summary.distinct_visitor_cutoffs
                ),
                "selected_top_1pct_rows": float(final_summary.selected_count),
            }
        )
        mlflow.log_artifact(str(config_path), artifact_path="publishing")
        mlflow.log_artifact(str(receipt_path), artifact_path="publishing")

    print("Issue #30 versioned prediction-table write completed")
    print(f"MLflow run: {receipt['publishing_run_id']}")
    print(f"Destination: {table_id}")
    print(f"Schema version: {destination['schema_version']}")
    print(f"Write action: {action}")
    print(f"Batch ID: {scoring_receipt['batch_id']}")
    print(f"Published rows: {final_summary.row_count:,}")
    print(f"Distinct visitor-cutoffs: {final_summary.distinct_visitor_cutoffs:,}")
    print(f"Selected top 1%: {final_summary.selected_count:,}")
    print(f"Receipt: {receipt_path}")
    print("Labels included: false")
    print("Test accessed: false")
    print("Evaluation claim: false")


if __name__ == "__main__":
    main()
