from __future__ import annotations

from copy import deepcopy

import pytest

from purchase_propensity.tracking.mlflow_utils import (
    build_run_metrics,
    registration_key,
    semantic_scorecard_fingerprint,
    validate_scorecard,
)


def synthetic_result() -> dict:
    return {
        "scoring_seconds": 1.5,
        "probability": {
            "validation_rows": 205112,
            "validation_positives": 403,
            "validation_positive_rate": 403 / 205112,
            "unique_score_count": 100,
            "average_precision": 0.04,
            "roc_auc": 0.90,
            "log_loss": 0.01,
            "brier_score": 0.002,
            "by_cutoff": [
                {
                    "cutoff_date": "2017-05-15",
                    "average_precision": 0.05,
                    "roc_auc": 0.91,
                    "log_loss": 0.01,
                    "brier_score": 0.002,
                }
            ],
        },
        "ranking": {
            "fractions": [
                {
                    "top_percent": 1.0,
                    "micro": {
                        "deterministic_precision": 0.05,
                        "deterministic_recall": 0.25,
                        "deterministic_lift": 25.0,
                        "tie_aware_expected_precision": 0.05,
                        "tie_aware_expected_recall": 0.25,
                        "tie_aware_expected_lift": 25.0,
                        "selected_count": 2053,
                    },
                    "macro": {"tie_aware_expected_lift": 24.5},
                    "by_cutoff": [
                        {"tie_aware_expected_lift": 23.0},
                        {"tie_aware_expected_lift": 27.0},
                    ],
                }
            ]
        },
    }


def synthetic_scorecard() -> dict:
    result = synthetic_result()
    return {
        "created_at_utc": "2026-10-30T00:00:00+00:00",
        "contract_version": "modeling_v1",
        "source_table": "project.dataset.modeling_dataset_v1",
        "evaluation_split": "validation",
        "test_accessed": False,
        "top_fractions": [0.01],
        "models": {
            "dummy_prior": {"model_path": "dummy.joblib", **deepcopy(result)},
            "logistic_baseline": {
                "model_path": "logistic.joblib",
                **deepcopy(result),
            },
            "lightgbm_baseline": {
                "model_path": "lightgbm.joblib",
                **deepcopy(result),
            },
        },
    }


def test_metric_names_include_probability_topk_and_stability() -> None:
    metrics = build_run_metrics(synthetic_result())
    assert metrics["validation_average_precision"] == 0.04
    assert metrics["validation_expected_lift_at_1pct"] == 25.0
    assert metrics["weekly_min_expected_lift_at_1pct"] == 23.0
    assert metrics["weekly_max_expected_lift_at_1pct"] == 27.0


def test_registration_key_is_stable_and_model_specific() -> None:
    first = registration_key("logistic", "abc123")
    second = registration_key("logistic", "abc123")
    other = registration_key("lightgbm", "abc123")
    assert first == second
    assert first != other


def test_semantic_fingerprint_ignores_runtime_only_fields() -> None:
    first = synthetic_scorecard()
    second = deepcopy(first)
    second["created_at_utc"] = "2026-10-31T00:00:00+00:00"
    for result in second["models"].values():
        result["scoring_seconds"] = 999.0
    assert semantic_scorecard_fingerprint(first) == (
        semantic_scorecard_fingerprint(second)
    )


def test_scorecard_validation_rejects_test_access() -> None:
    payload = synthetic_scorecard()
    payload["test_accessed"] = True
    with pytest.raises(ValueError, match="accessed test"):
        validate_scorecard(payload)


def test_scorecard_validation_requires_aligned_validation_rows() -> None:
    payload = synthetic_scorecard()
    payload["models"]["dummy_prior"]["probability"]["validation_rows"] = 1
    with pytest.raises(ValueError, match="not aligned"):
        validate_scorecard(payload)
