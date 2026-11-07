from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from google.cloud import bigquery


PUBLISHING_PROTOCOL = "phase4-prediction-table-v1"
OUTPUT_SCHEMA_VERSION = "prediction-output-v1"
LOCAL_PREDICTION_COLUMNS = [
    "visitor_id",
    "cutoff_date",
    "purchase_probability",
    "score_rank",
    "score_rank_fraction",
    "selected_top_1pct",
    "model_name",
    "artifact_sha256",
    "batch_id",
]
PUBLISHED_COLUMNS = [
    *LOCAL_PREDICTION_COLUMNS,
    "scored_at_utc",
    "scoring_run_id",
    "scoring_protocol",
    "input_sha256",
    "local_output_sha256",
    "output_schema_version",
]


def prediction_table_schema() -> list[bigquery.SchemaField]:
    return [
        bigquery.SchemaField("visitor_id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("cutoff_date", "DATE", mode="REQUIRED"),
        bigquery.SchemaField(
            "purchase_probability", "FLOAT", mode="REQUIRED"
        ),
        bigquery.SchemaField("score_rank", "INTEGER", mode="REQUIRED"),
        bigquery.SchemaField(
            "score_rank_fraction", "FLOAT", mode="REQUIRED"
        ),
        bigquery.SchemaField(
            "selected_top_1pct", "BOOLEAN", mode="REQUIRED"
        ),
        bigquery.SchemaField("model_name", "STRING", mode="REQUIRED"),
        bigquery.SchemaField(
            "artifact_sha256", "STRING", mode="REQUIRED"
        ),
        bigquery.SchemaField("batch_id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField(
            "scored_at_utc", "TIMESTAMP", mode="REQUIRED"
        ),
        bigquery.SchemaField(
            "scoring_run_id", "STRING", mode="REQUIRED"
        ),
        bigquery.SchemaField(
            "scoring_protocol", "STRING", mode="REQUIRED"
        ),
        bigquery.SchemaField("input_sha256", "STRING", mode="REQUIRED"),
        bigquery.SchemaField(
            "local_output_sha256", "STRING", mode="REQUIRED"
        ),
        bigquery.SchemaField(
            "output_schema_version", "STRING", mode="REQUIRED"
        ),
    ]


def schema_signature(
    schema: list[bigquery.SchemaField] | tuple[bigquery.SchemaField, ...],
) -> list[tuple[str, str, str]]:
    return [(field.name, field.field_type, field.mode) for field in schema]


def validate_scoring_receipt(
    receipt: dict[str, Any],
    config: dict[str, Any],
) -> None:
    source = config["source"]
    expected = {
        "issue": 29,
        "protocol_version": "phase4-batch-scoring-v1",
        "scoring_run_id": source["expected_scoring_run_id"],
        "batch_id": source["expected_batch_id"],
        "output_sha256": source["expected_local_output_sha256"],
        "output_rows": int(source["expected_rows"]),
        "labels_included": False,
        "test_accessed": False,
        "evaluation_claim": False,
    }
    for key, expected_value in expected.items():
        if receipt.get(key) != expected_value:
            raise ValueError(
                f"Scoring receipt field {key!r} differs from the publishing "
                f"contract: {receipt.get(key)!r} != {expected_value!r}"
            )


def validate_local_predictions(
    frame: pd.DataFrame,
    receipt: dict[str, Any],
) -> None:
    if list(frame.columns) != LOCAL_PREDICTION_COLUMNS:
        raise ValueError("Local prediction schema differs from the contract.")
    if len(frame) != int(receipt["output_rows"]):
        raise ValueError("Local prediction row count differs from the receipt.")
    if frame[["visitor_id", "cutoff_date"]].duplicated().any():
        raise ValueError("Local predictions contain duplicate visitor-cutoffs.")
    probability = frame["purchase_probability"].to_numpy(dtype=float)
    if not np.isfinite(probability).all():
        raise ValueError("Local predictions contain nonfinite probabilities.")
    if ((probability < 0.0) | (probability > 1.0)).any():
        raise ValueError("Local probabilities fall outside [0, 1].")
    expected_constants = {
        "model_name": receipt["model_name"],
        "artifact_sha256": receipt["artifact_sha256"],
        "batch_id": receipt["batch_id"],
    }
    for column, expected_value in expected_constants.items():
        if set(frame[column]) != {expected_value}:
            raise ValueError(f"Local prediction column {column!r} is inconsistent.")


def build_upload_frame(
    predictions: pd.DataFrame,
    receipt: dict[str, Any],
    *,
    schema_version: str = OUTPUT_SCHEMA_VERSION,
) -> pd.DataFrame:
    validate_local_predictions(predictions, receipt)
    result = predictions.copy()
    result["visitor_id"] = result["visitor_id"].astype("string")
    result["cutoff_date"] = pd.to_datetime(result["cutoff_date"]).dt.date
    result["purchase_probability"] = result["purchase_probability"].astype(
        "float64"
    )
    result["score_rank"] = result["score_rank"].astype("int64")
    result["score_rank_fraction"] = result["score_rank_fraction"].astype(
        "float64"
    )
    result["selected_top_1pct"] = result["selected_top_1pct"].astype(bool)
    result["scored_at_utc"] = pd.to_datetime(
        receipt["created_at_utc"], utc=True
    )
    result["scoring_run_id"] = receipt["scoring_run_id"]
    result["scoring_protocol"] = receipt["protocol_version"]
    result["input_sha256"] = receipt["input_sha256"]
    result["local_output_sha256"] = receipt["output_sha256"]
    result["output_schema_version"] = schema_version
    return result.loc[:, PUBLISHED_COLUMNS]


@dataclass(frozen=True)
class BatchSummary:
    row_count: int
    distinct_visitor_cutoffs: int
    selected_count: int
    model_names: tuple[str, ...]
    artifact_hashes: tuple[str, ...]
    scoring_run_ids: tuple[str, ...]
    input_hashes: tuple[str, ...]
    local_output_hashes: tuple[str, ...]
    schema_versions: tuple[str, ...]


def decide_write_action(
    summary: BatchSummary | None,
    *,
    expected_rows: int,
    expected_selected: int,
    expected_model_name: str,
    expected_artifact_sha256: str,
    expected_scoring_run_id: str,
    expected_input_sha256: str,
    expected_local_output_sha256: str,
    expected_schema_version: str,
) -> str:
    if summary is None or summary.row_count == 0:
        return "append"
    expected = {
        "row_count": expected_rows,
        "distinct_visitor_cutoffs": expected_rows,
        "selected_count": expected_selected,
        "model_names": (expected_model_name,),
        "artifact_hashes": (expected_artifact_sha256,),
        "scoring_run_ids": (expected_scoring_run_id,),
        "input_hashes": (expected_input_sha256,),
        "local_output_hashes": (expected_local_output_sha256,),
        "schema_versions": (expected_schema_version,),
    }
    differences = {
        key: (getattr(summary, key), expected_value)
        for key, expected_value in expected.items()
        if getattr(summary, key) != expected_value
    }
    if differences:
        raise ValueError(
            "Destination contains a conflicting or partial batch: "
            f"{differences}"
        )
    return "already_present"
