from __future__ import annotations

import numpy as np
import pandas as pd

from purchase_propensity.evaluation.classification import evaluate_probability_scores
from purchase_propensity.evaluation.evaluate_saved_models import (
    ROOT,
    portable_model_path,
)
from purchase_propensity.evaluation.ranking import evaluate_ranking_scores


def make_metadata(rows: int = 100) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "visitor_id": [f"visitor-{index}" for index in range(rows)],
            "cutoff_date": pd.to_datetime(["2017-05-15"] * rows),
            "data_split": ["validation"] * rows,
        }
    )


def test_model_path_inside_repository_is_portable() -> None:
    model_path = ROOT / "artifacts" / "models" / "example.joblib"
    assert portable_model_path(model_path) == (
        "artifacts/models/example.joblib"
    )


def test_model_path_outside_repository_does_not_expose_parent_path(
    tmp_path,
) -> None:
    external_model = tmp_path / "external.joblib"
    assert portable_model_path(external_model) == "external.joblib"


def test_probability_metrics_for_perfect_scores() -> None:
    metadata = make_metadata(100)
    target = pd.Series([1] * 10 + [0] * 90, dtype="int8")
    scores = np.array([0.9] * 10 + [0.1] * 90)
    metrics = evaluate_probability_scores(metadata, target, scores)
    assert metrics["average_precision"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["confusion_matrix_at_threshold"] == {
        "true_negative": 90,
        "false_positive": 0,
        "false_negative": 0,
        "true_positive": 10,
    }


def test_perfect_top_ten_percent_ranking() -> None:
    metadata = make_metadata(100)
    target = pd.Series([1] * 10 + [0] * 90, dtype="int8")
    scores = np.array([1.0] * 10 + list(np.linspace(0.8, 0.0, 90)))
    result = evaluate_ranking_scores(
        metadata, target, scores, top_fractions=[0.10]
    )["fractions"][0]["micro"]
    assert result["selected_count"] == 10
    assert result["deterministic_precision"] == 1.0
    assert result["deterministic_recall"] == 1.0
    assert result["deterministic_lift"] == 10.0


def test_all_tied_scores_have_expected_lift_one() -> None:
    metadata = make_metadata(100)
    target = pd.Series([1] * 10 + [0] * 90, dtype="int8")
    ranking = evaluate_ranking_scores(
        metadata,
        target,
        np.full(100, 0.1),
        top_fractions=[0.01, 0.10],
    )
    for result in ranking["fractions"]:
        micro = result["micro"]
        assert np.isclose(micro["tie_aware_expected_lift"], 1.0)
        assert np.isclose(micro["tie_aware_expected_precision"], target.mean())


def test_all_tied_micro_lift_is_one_with_different_weekly_prevalence() -> None:
    first = make_metadata(100)
    second = make_metadata(50).assign(cutoff_date="2017-05-22")
    second["visitor_id"] = [f"second-{i}" for i in range(50)]
    metadata = pd.concat([first, second], ignore_index=True)
    target = pd.Series(
        [1] * 10 + [0] * 90 + [1] * 10 + [0] * 40,
        dtype="int8",
    )
    ranking = evaluate_ranking_scores(
        metadata,
        target,
        np.full(150, 0.1),
        top_fractions=[0.10],
    )
    micro = ranking["fractions"][0]["micro"]
    assert np.isclose(micro["tie_aware_expected_lift"], 1.0)
    assert np.isclose(
        micro["tie_aware_expected_true_positives"],
        micro["random_baseline_expected_true_positives"],
    )


def test_deterministic_ties_do_not_depend_on_input_order() -> None:
    metadata = make_metadata(100)
    target = pd.Series([1] * 10 + [0] * 90, dtype="int8")
    scores = np.full(100, 0.1)
    first = evaluate_ranking_scores(
        metadata, target, scores, top_fractions=[0.10]
    )
    order = np.random.default_rng(42).permutation(100)
    second = evaluate_ranking_scores(
        metadata.iloc[order].reset_index(drop=True),
        target.iloc[order].reset_index(drop=True),
        scores[order],
        top_fractions=[0.10],
    )
    assert first["fractions"][0]["micro"][
        "deterministic_true_positives"
    ] == second["fractions"][0]["micro"]["deterministic_true_positives"]


def test_cutoffs_rank_independently_and_use_ceiling_capacity() -> None:
    metadata = pd.concat(
        [make_metadata(11), make_metadata(13).assign(cutoff_date="2017-05-22")],
        ignore_index=True,
    )
    metadata.loc[11:, "visitor_id"] = [f"second-{i}" for i in range(13)]
    target = pd.Series([1] + [0] * 10 + [1] + [0] * 12, dtype="int8")
    scores = np.array([1.0] + [0.0] * 10 + [1.0] + [0.0] * 12)
    ranking = evaluate_ranking_scores(
        metadata, target, scores, top_fractions=[0.10]
    )
    weekly = ranking["fractions"][0]["by_cutoff"]
    assert [row["selected_count"] for row in weekly] == [2, 2]
    assert ranking["fractions"][0]["micro"]["selected_count"] == 4

