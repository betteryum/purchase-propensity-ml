from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from purchase_propensity.experiments.run_validation_slice_audit import (
    build_audit_frame,
    experiment_fingerprint,
    load_yaml,
    validate_protocol,
)
from purchase_propensity.experiments.validate_validation_slice_audit import (
    _assert_frames_equal,
)
from purchase_propensity.experiments.validation_slices import (
    FAMILY_ORDER,
    METRIC_NAMES,
    SLICE_ORDER,
    assign_predefined_slices,
    assignment_identity_sha256,
    build_slice_differences,
    build_slice_scorecard,
    evaluate_slice_model,
    validate_slice_partitions,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "phase3a_validation_slices.yaml"


def source_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "visitor_id": [f"v{index}" for index in range(9)],
            "cutoff_date": pd.to_datetime(
                [
                    "2017-05-15",
                    "2017-05-15",
                    "2017-05-22",
                    "2017-05-22",
                    "2017-05-29",
                    "2017-05-29",
                    "2017-06-05",
                    "2017-06-05",
                    "2017-06-05",
                ]
            ),
            "data_split": ["validation"] * 9,
            "future_purchase_14d": [0, 1, 0, 1, 0, 0, 1, 0, 0],
            "prior_purchase_sessions_30d": [0, 1, 0, 2, 0, 0, 1, 0, 3],
            "last_device_category": [
                "desktop",
                "mobile",
                "tablet",
                None,
                "DESKTOP",
                " mobile ",
                "console",
                "tablet",
                "",
            ],
            "sessions_30d": [1, 2, 4, 1, 3, 5, 1, 2, 4],
        }
    )


def prediction_frame() -> pd.DataFrame:
    source = source_frame()
    return pd.DataFrame(
        {
            "visitor_id": source["visitor_id"],
            "cutoff_date": source["cutoff_date"],
            "target": source["future_purchase_14d"].astype("int8"),
            "r4_score": [0.01, 0.80, 0.02, 0.72, 0.03, 0.04, 0.68, 0.05, 0.06],
            "logistic_score": [
                0.02,
                0.70,
                0.03,
                0.62,
                0.04,
                0.05,
                0.58,
                0.06,
                0.07,
            ],
        }
    )


def audit_frame() -> pd.DataFrame:
    return build_audit_frame(source_frame(), prediction_frame())


def model_specs() -> dict[str, dict[str, str]]:
    return {
        "r4": {
            "model_name": "lgbm_r4_stochastic_regularized",
            "score_column": "r4_score",
        },
        "logistic": {
            "model_name": "logistic_baseline",
            "score_column": "logistic_score",
        },
    }


def test_frozen_protocol_is_valid() -> None:
    validate_protocol(load_yaml(CONFIG))


def test_protocol_rejects_performance_gate() -> None:
    config = load_yaml(CONFIG)
    config["evaluation"]["performance_gate"] = "r4_must_win"
    with pytest.raises(ValueError, match="performance gate"):
        validate_protocol(config)


def test_predefined_assignments_capture_unknown_devices() -> None:
    assignments = assign_predefined_slices(source_frame())
    assert assignments.loc[3, "last_device_category"] == "unknown_other"
    assert assignments.loc[6, "last_device_category"] == "unknown_other"
    assert assignments.loc[8, "last_device_category"] == "unknown_other"
    assert assignments.loc[4, "last_device_category"] == "desktop"
    assert assignments.loc[5, "last_device_category"] == "mobile"


def test_each_family_partitions_every_row_exactly_once() -> None:
    assignments = assign_predefined_slices(source_frame())
    validate_slice_partitions(assignments, expected_rows=len(assignments))
    for family in FAMILY_ORDER:
        assert sum(
            assignments[family].eq(group).sum() for group in SLICE_ORDER[family]
        ) == len(assignments)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("prior_purchase_sessions_30d", np.nan, "missing or non-finite"),
        ("prior_purchase_sessions_30d", -1, "below 0"),
        ("prior_purchase_sessions_30d", 0.5, "integer counts"),
        ("sessions_30d", np.nan, "missing or non-finite"),
        ("sessions_30d", 0, "below 1"),
        ("sessions_30d", 1.5, "integer counts"),
    ],
)
def test_invalid_numeric_slice_values_fail_closed(
    column: str, value: float, message: str
) -> None:
    frame = source_frame()
    frame[column] = frame[column].astype("float64")
    frame.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        assign_predefined_slices(frame)


def test_build_audit_frame_requires_target_alignment() -> None:
    predictions = prediction_frame()
    predictions.loc[0, "target"] = 1
    with pytest.raises(ValueError, match="targets differ"):
        build_audit_frame(source_frame(), predictions)


def test_build_audit_frame_requires_one_to_one_keys() -> None:
    predictions = prediction_frame()
    predictions.loc[0, "visitor_id"] = "not-present"
    with pytest.raises(ValueError, match="do not align one-to-one"):
        build_audit_frame(source_frame(), predictions)


def test_no_positive_slice_preserves_undefined_reasons() -> None:
    frame = audit_frame().iloc[[0, 2, 4, 5, 7, 8]].copy()
    assert frame["target"].sum() == 0
    result = evaluate_slice_model(
        frame,
        score_column="r4_score",
        model_role="r4",
        model_name="r4",
    )
    assert result["average_precision"] is None
    assert result["average_precision_undefined_reason"] == "no_positive_examples"
    assert result["roc_auc"] is None
    assert result["roc_auc_undefined_reason"] == "single_class_target"
    assert result["recall_at_1pct"] is None
    assert result["lift_at_1pct"] is None
    assert result["precision_at_1pct"] is not None


def test_scorecard_retains_all_models_and_slices() -> None:
    scorecard = build_slice_scorecard(audit_frame(), model_specs=model_specs())
    assert len(scorecard) == 18
    assert set(scorecard["model_role"]) == {"r4", "logistic"}
    observed = set(zip(scorecard["slice_family"], scorecard["slice_name"], strict=True))
    expected = {
        (family, slice_name)
        for family in FAMILY_ORDER
        for slice_name in SLICE_ORDER[family]
    }
    assert observed == expected
    assert scorecard["support_status"].eq("insufficient_positive_support").all()


def test_empty_predefined_slice_is_retained_with_explicit_reasons() -> None:
    frame = audit_frame().copy()
    frame = frame.loc[frame["last_device_category"].ne("unknown_other")].copy()
    scorecard = build_slice_scorecard(frame, model_specs=model_specs())
    empty = scorecard.loc[
        scorecard["slice_family"].eq("last_device_category")
        & scorecard["slice_name"].eq("unknown_other")
    ]
    assert len(empty) == 2
    assert empty["rows"].eq(0).all()
    assert empty["positives"].eq(0).all()
    assert empty["prevalence"].isna().all()
    assert empty["support_status"].eq("insufficient_positive_support").all()
    for metric in METRIC_NAMES:
        assert empty[metric].isna().all()
        assert empty[f"{metric}_undefined_reason"].eq("empty_slice").all()
    differences = build_slice_differences(scorecard)
    empty_difference = differences.loc[
        differences["slice_family"].eq("last_device_category")
        & differences["slice_name"].eq("unknown_other")
    ].iloc[0]
    assert empty_difference["rows"] == 0
    for metric in METRIC_NAMES:
        assert pd.isna(empty_difference[f"delta_{metric}"])
        assert (
            empty_difference[f"delta_{metric}_undefined_reason"]
            == "undefined_in_one_or_both_models"
        )


def test_differences_are_r4_minus_logistic_on_identical_rows() -> None:
    scorecard = build_slice_scorecard(audit_frame(), model_specs=model_specs())
    differences = build_slice_differences(scorecard)
    assert len(differences) == 9
    for row in differences.itertuples(index=False):
        for metric in METRIC_NAMES:
            r4 = getattr(row, f"r4_{metric}")
            logistic = getattr(row, f"logistic_{metric}")
            delta = getattr(row, f"delta_{metric}")
            if pd.isna(r4) or pd.isna(logistic):
                assert pd.isna(delta)
            else:
                assert delta == pytest.approx(r4 - logistic)


def test_assignment_identity_is_order_sensitive_and_repeatable() -> None:
    frame = audit_frame()
    identity = assignment_identity_sha256(frame)
    assert assignment_identity_sha256(frame.copy()) == identity
    reversed_frame = frame.iloc[::-1].reset_index(drop=True)
    assert assignment_identity_sha256(reversed_frame) != identity


def test_fingerprint_changes_with_prediction_identity() -> None:
    identities = {
        "config_sha256": "a",
        "contract_sha256": "b",
        "manifest_sha256": "c",
        "source_registry_sha256": "d",
        "source_observed_sha256": "e",
    }
    left = experiment_fingerprint(
        identities,
        prediction_run_id="run",
        prediction_identity="one",
    )
    right = experiment_fingerprint(
        identities,
        prediction_run_id="run",
        prediction_identity="two",
    )
    assert left != right


def test_runner_contains_no_model_fit_call() -> None:
    runner = (
        ROOT
        / "src"
        / "purchase_propensity"
        / "experiments"
        / "run_validation_slice_audit.py"
    ).read_text(encoding="utf-8")
    assert ".fit(" not in runner


def test_validator_normalizes_empty_cutoff_list_after_csv_roundtrip() -> None:
    actual = pd.DataFrame(
        {
            "cutoff_dates": [np.nan],
            "average_precision": [np.nan],
            "average_precision_undefined_reason": ["empty_slice"],
        }
    )
    expected = pd.DataFrame(
        {
            "cutoff_dates": [""],
            "average_precision": [None],
            "average_precision_undefined_reason": ["empty_slice"],
        }
    )
    _assert_frames_equal(actual, expected, label="CSV roundtrip")
