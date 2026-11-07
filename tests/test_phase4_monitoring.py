from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from purchase_propensity.monitoring.checks import (
    build_reference_profile,
    evaluate_monitoring_batch,
    jensen_shannon_divergence,
    l_infinity_distance,
    validate_batch_contract,
)

NUMERIC = ("sessions_7d", "pageviews_30d")
CATEGORICAL = ("country",)
RAW = NUMERIC + CATEGORICAL
THRESHOLDS = {
    "row_count_ratio": {
        "warning_lower": 0.75,
        "failure_lower": 0.50,
        "warning_upper": 1.50,
        "failure_upper": 2.00,
    },
    "missing_rate_increase": {"warning": 0.01, "failure": 0.05},
    "numeric_js_divergence": {"warning": 0.10, "failure": 0.30},
    "categorical_l_infinity": {"warning": 0.10, "failure": 0.30},
    "prediction_js_divergence": {"warning": 0.10, "failure": 0.30},
    "top_fraction": 0.01,
}


def batch(rows: int = 100) -> tuple[pd.DataFrame, pd.DataFrame]:
    visitor = [f"visitor-{value:03d}" for value in range(rows)]
    inputs = pd.DataFrame(
        {
            "visitor_id": visitor,
            "cutoff_date": pd.to_datetime(["2017-05-15"] * rows),
            "sessions_7d": np.arange(rows, dtype=float) % 8,
            "pageviews_30d": np.arange(rows, dtype=float) % 17,
            "country": ["US" if value % 4 else "CA" for value in range(rows)],
        }
    )
    probability = np.linspace(0.8, 0.001, rows)
    rank = np.arange(1, rows + 1)
    predictions = pd.DataFrame(
        {
            "visitor_id": visitor,
            "cutoff_date": inputs["cutoff_date"],
            "purchase_probability": probability,
            "score_rank": rank,
            "score_rank_fraction": rank / rows,
            "selected_top_1pct": rank <= math.ceil(rows * 0.01),
            "model_name": ["model"] * rows,
            "artifact_sha256": ["a" * 64] * rows,
            "batch_id": ["batch"] * rows,
        }
    )
    return inputs, predictions


def reference(inputs: pd.DataFrame, predictions: pd.DataFrame) -> dict:
    return build_reference_profile(
        inputs,
        predictions,
        numeric_features=NUMERIC,
        categorical_features=CATEGORICAL,
        numeric_bins=10,
        categorical_top_n=10,
        identity={"model_name": "model"},
    )


def test_identical_batch_passes_without_warning() -> None:
    inputs, predictions = batch()
    validate_batch_contract(
        inputs,
        predictions,
        raw_features=RAW,
        numeric_features=NUMERIC,
        categorical_features=CATEGORICAL,
        top_fraction=0.01,
    )
    report = evaluate_monitoring_batch(
        reference(inputs, predictions),
        inputs,
        predictions,
        numeric_features=NUMERIC,
        categorical_features=CATEGORICAL,
        thresholds=THRESHOLDS,
        identity={"batch_id": "batch"},
    )
    assert report["status"] == "pass"
    assert report["check_counts"]["warning"] == 0
    assert report["check_counts"]["fail"] == 0
    assert report["delayed_performance"]["status"] == "pending_labels"
    assert report["test_accessed"] is False


def test_numeric_and_prediction_drift_can_fail() -> None:
    inputs, predictions = batch()
    baseline = reference(inputs, predictions)
    shifted_inputs = inputs.copy()
    shifted_inputs["sessions_7d"] = 1000.0
    shifted_predictions = predictions.copy()
    shifted_predictions["purchase_probability"] = np.linspace(1.0, 0.9, len(inputs))
    report = evaluate_monitoring_batch(
        baseline,
        shifted_inputs,
        shifted_predictions,
        numeric_features=NUMERIC,
        categorical_features=CATEGORICAL,
        thresholds=THRESHOLDS,
        identity={},
    )
    failed = {check["name"] for check in report["checks"] if check["status"] == "fail"}
    assert "sessions_7d.js_divergence" in failed
    assert "purchase_probability.js_divergence" in failed
    assert report["status"] == "fail"


def test_categorical_drift_can_fail() -> None:
    inputs, predictions = batch()
    baseline = reference(inputs, predictions)
    shifted = inputs.copy()
    shifted["country"] = "NEW"
    report = evaluate_monitoring_batch(
        baseline,
        shifted,
        predictions,
        numeric_features=NUMERIC,
        categorical_features=CATEGORICAL,
        thresholds=THRESHOLDS,
        identity={},
    )
    check = next(
        item for item in report["checks"] if item["name"] == "country.l_infinity"
    )
    assert check["status"] == "fail"


def test_missing_rate_increase_can_fail() -> None:
    inputs, predictions = batch()
    baseline = reference(inputs, predictions)
    shifted = inputs.copy()
    shifted.loc[:9, "pageviews_30d"] = np.nan
    report = evaluate_monitoring_batch(
        baseline,
        shifted,
        predictions,
        numeric_features=NUMERIC,
        categorical_features=CATEGORICAL,
        thresholds=THRESHOLDS,
        identity={},
    )
    check = next(
        item
        for item in report["checks"]
        if item["name"] == "pageviews_30d.missing_rate_increase"
    )
    assert check["status"] == "fail"


def test_contract_rejects_labels_and_duplicates() -> None:
    inputs, predictions = batch()
    labeled = inputs.assign(future_purchase_14d=0)
    with pytest.raises(ValueError, match="schema mismatch"):
        validate_batch_contract(
            labeled,
            predictions,
            raw_features=RAW,
            numeric_features=NUMERIC,
            categorical_features=CATEGORICAL,
            top_fraction=0.01,
        )
    duplicated = pd.concat([inputs, inputs.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate visitor-cutoffs"):
        validate_batch_contract(
            duplicated,
            pd.concat([predictions, predictions.iloc[[0]]], ignore_index=True),
            raw_features=RAW,
            numeric_features=NUMERIC,
            categorical_features=CATEGORICAL,
            top_fraction=0.01,
        )


def test_contract_rejects_wrong_selection_count() -> None:
    inputs, predictions = batch()
    predictions["selected_top_1pct"] = False
    with pytest.raises(ValueError, match="Selected rows"):
        validate_batch_contract(
            inputs,
            predictions,
            raw_features=RAW,
            numeric_features=NUMERIC,
            categorical_features=CATEGORICAL,
            top_fraction=0.01,
        )


def test_distribution_distances_have_expected_bounds() -> None:
    assert jensen_shannon_divergence([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    assert jensen_shannon_divergence([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0)
    assert l_infinity_distance([0.75, 0.25], [0.25, 0.75]) == pytest.approx(0.5)
