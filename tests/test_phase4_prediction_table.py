from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from purchase_propensity.publishing.prediction_table import (
    LOCAL_PREDICTION_COLUMNS,
    OUTPUT_SCHEMA_VERSION,
    PUBLISHED_COLUMNS,
    BatchSummary,
    build_upload_frame,
    decide_write_action,
    prediction_table_schema,
    schema_signature,
    validate_scoring_receipt,
)


def config() -> dict:
    return {
        "source": {
            "expected_scoring_run_id": "scoring-run",
            "expected_batch_id": "batch-1",
            "expected_local_output_sha256": "a" * 64,
            "expected_rows": 3,
        }
    }


def receipt() -> dict:
    return {
        "issue": 29,
        "protocol_version": "phase4-batch-scoring-v1",
        "created_at_utc": "2026-11-06T16:00:00+00:00",
        "scoring_run_id": "scoring-run",
        "batch_id": "batch-1",
        "cutoff_date": "2017-01-02",
        "model_name": "model",
        "artifact_sha256": "b" * 64,
        "input_sha256": "c" * 64,
        "output_sha256": "a" * 64,
        "output_rows": 3,
        "labels_included": False,
        "test_accessed": False,
        "evaluation_claim": False,
    }


def predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "visitor_id": ["a", "b", "c"],
            "cutoff_date": ["2017-01-02"] * 3,
            "purchase_probability": [0.9, 0.5, 0.1],
            "score_rank": [1, 2, 3],
            "score_rank_fraction": [1 / 3, 2 / 3, 1.0],
            "selected_top_1pct": [True, False, False],
            "model_name": ["model"] * 3,
            "artifact_sha256": ["b" * 64] * 3,
            "batch_id": ["batch-1"] * 3,
        },
        columns=LOCAL_PREDICTION_COLUMNS,
    )


def matching_summary() -> BatchSummary:
    return BatchSummary(
        row_count=3,
        distinct_visitor_cutoffs=3,
        selected_count=1,
        model_names=("model",),
        artifact_hashes=("b" * 64,),
        scoring_run_ids=("scoring-run",),
        input_hashes=("c" * 64,),
        local_output_hashes=("a" * 64,),
        schema_versions=(OUTPUT_SCHEMA_VERSION,),
    )


def decision(summary: BatchSummary | None) -> str:
    return decide_write_action(
        summary,
        expected_rows=3,
        expected_selected=1,
        expected_model_name="model",
        expected_artifact_sha256="b" * 64,
        expected_scoring_run_id="scoring-run",
        expected_input_sha256="c" * 64,
        expected_local_output_sha256="a" * 64,
        expected_schema_version=OUTPUT_SCHEMA_VERSION,
    )


def test_schema_contract_is_explicit_and_required() -> None:
    signature = schema_signature(prediction_table_schema())
    assert [name for name, _, _ in signature] == PUBLISHED_COLUMNS
    assert all(mode == "REQUIRED" for _, _, mode in signature)
    types = {name: kind for name, kind, _ in signature}
    assert types["cutoff_date"] == "DATE"
    assert types["purchase_probability"] == "FLOAT"
    assert types["score_rank"] == "INTEGER"
    assert types["selected_top_1pct"] == "BOOLEAN"


def test_build_upload_frame_adds_lineage_columns() -> None:
    result = build_upload_frame(predictions(), receipt())
    assert list(result.columns) == PUBLISHED_COLUMNS
    assert len(result) == 3
    assert set(result["scoring_run_id"]) == {"scoring-run"}
    assert set(result["output_schema_version"]) == {
        OUTPUT_SCHEMA_VERSION
    }
    assert isinstance(result["scored_at_utc"].dtype, pd.DatetimeTZDtype)


def test_scoring_receipt_contract_passes() -> None:
    validate_scoring_receipt(receipt(), config())


def test_scoring_receipt_rejects_test_access() -> None:
    invalid = deepcopy(receipt())
    invalid["test_accessed"] = True
    with pytest.raises(ValueError, match="test_accessed"):
        validate_scoring_receipt(invalid, config())


def test_upload_frame_rejects_nonfinite_probability() -> None:
    invalid = predictions()
    invalid.loc[0, "purchase_probability"] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        build_upload_frame(invalid, receipt())


def test_new_batch_requests_append() -> None:
    assert decision(None) == "append"


def test_matching_batch_is_idempotent_noop() -> None:
    assert decision(matching_summary()) == "already_present"


def test_partial_batch_is_rejected() -> None:
    partial = replace(matching_summary(), row_count=2)
    with pytest.raises(ValueError, match="conflicting or partial"):
        decision(partial)


def test_conflicting_artifact_is_rejected() -> None:
    conflict = replace(matching_summary(), artifact_hashes=("x" * 64,))
    with pytest.raises(ValueError, match="conflicting or partial"):
        decision(conflict)
