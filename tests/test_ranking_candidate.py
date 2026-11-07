from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

pytest.importorskip("lightgbm")

from purchase_propensity.experiments.run_ranking import (
    evaluate_ordering_scores,
    group_sizes,
    load_config,
    make_weekly_ndcg_metric,
    mean_weekly_ndcg_at_1pct,
    ndcg_at_fraction,
    query_group_sizes,
    query_ordered_inputs,
    ranker_from_spec,
)
from purchase_propensity.features.preprocessing import ModelInputs

CONFIG = Path("configs/phase3_ranking.yaml")


def test_cutoff_rows_become_contiguous_query_sizes() -> None:
    metadata = pd.DataFrame(
        {
            "cutoff_date": ["2017-01-02"] * 3 + ["2017-01-09"] * 2,
            "visitor_id": ["a", "b", "c", "a", "d"],
        }
    )
    assert group_sizes(metadata).tolist() == [3, 2]


def test_group_sizes_reject_unsorted_cutoffs() -> None:
    metadata = pd.DataFrame(
        {"cutoff_date": ["2017-01-09", "2017-01-02"], "visitor_id": ["a", "b"]}
    )
    with pytest.raises(ValueError, match="ordered"):
        group_sizes(metadata)


def test_large_cutoff_is_split_without_using_labels() -> None:
    metadata = pd.DataFrame(
        {
            "cutoff_date": ["2017-01-02"] * 25001,
            "visitor_id": [f"v-{i}" for i in range(25001)],
        }
    )
    assert query_group_sizes(metadata, max_query_rows=10000).tolist() == [
        10000,
        10000,
        5001,
    ]


def test_query_order_is_deterministic_and_label_independent() -> None:
    metadata = pd.DataFrame(
        {
            "visitor_id": ["c", "a", "b"],
            "cutoff_date": ["2017-01-02"] * 3,
            "data_split": ["train"] * 3,
        }
    )
    first = query_ordered_inputs(
        ModelInputs(pd.DataFrame({"x": [3, 1, 2]}), pd.Series([0, 1, 0]), metadata)
    )
    second = query_ordered_inputs(
        ModelInputs(pd.DataFrame({"x": [3, 1, 2]}), pd.Series([1, 0, 1]), metadata)
    )
    assert (
        first.metadata["visitor_id"].tolist() == second.metadata["visitor_id"].tolist()
    )


def test_weekly_fractional_ndcg_rewards_correct_top_order() -> None:
    labels = np.array([1, 0, 0, 0, 1, 0, 0, 0], dtype=np.int8)
    groups = np.array([4, 4], dtype=np.int32)
    perfect = np.array([4, 3, 2, 1, 4, 3, 2, 1], dtype=float)
    reverse = -perfect
    assert ndcg_at_fraction(
        labels, perfect, groups, top_fraction=0.25
    ) == pytest.approx(1.0)
    assert ndcg_at_fraction(
        labels, reverse, groups, top_fraction=0.25
    ) == pytest.approx(0.0)
    name, value, maximize = mean_weekly_ndcg_at_1pct(labels, perfect, None, groups)
    assert name == "mean_weekly_ndcg_at_1pct"
    assert 0 <= value <= 1
    assert maximize is True
    metric = make_weekly_ndcg_metric(groups)
    assert metric(labels, perfect, None, np.array([2, 2, 2, 2]))[0] == name


def test_ranking_margin_evaluation_does_not_claim_probability_metrics() -> None:
    metadata = pd.DataFrame(
        {
            "visitor_id": ["a", "b", "c", "d"],
            "cutoff_date": ["2017-01-02"] * 4,
        }
    )
    result = evaluate_ordering_scores(
        metadata, pd.Series([1, 0, 0, 0]), np.array([3.0, -2.0, 0.5, 0.1])
    )
    assert result["score_semantics"] == "ranking_margin_not_probability"
    assert result["probability_metrics_available"] is False
    assert "log_loss" not in result
    assert "brier_score" not in result
    assert result["average_precision"] == pytest.approx(1.0)
    assert result["macro_weekly_average_precision"] == pytest.approx(1.0)


def test_candidate_chain_uses_business_group_and_r4_capacity_controls() -> None:
    config = load_config(CONFIG)
    assert config["business_target"]["group_column"] == "cutoff_date"
    assert config["business_target"]["top_fraction"] == 0.01
    assert config["query_construction"]["max_query_rows"] == 10000
    assert config["query_construction"]["uses_target"] is False
    assert [row["objective"] for row in config["candidates"]] == [
        "lambdarank",
        "rank_xendcg",
    ]
    for row in config["candidates"]:
        assert row["num_leaves"] == 15
        assert row["max_depth"] == 5
        assert row["min_child_samples"] == 500
        assert row["subsample"] == 0.8
        assert row["colsample_bytree"] == 0.8


def test_lambdarank_configuration_focuses_on_top_of_each_query() -> None:
    spec = load_config(CONFIG)["candidates"][0]
    ranker = ranker_from_spec(spec, n_estimators=123, n_jobs=1, verbosity=-1)
    params = ranker.get_params()
    assert params["objective"] == "lambdarank"
    assert params["label_gain"] == [0, 1]
    assert params["lambdarank_truncation_level"] == 110
    assert params["n_estimators"] == 123
    assert params["deterministic"] is True


def test_ranker_accepts_one_sparse_validation_matrix() -> None:
    spec = load_config(CONFIG)["candidates"][0]
    ranker = ranker_from_spec(spec, n_estimators=2, n_jobs=1, verbosity=-1)
    X = sparse.csr_matrix(
        np.array(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.2, 0.8],
                [0.0, 1.0],
                [1.0, 0.0],
                [0.8, 0.2],
                [0.1, 0.9],
                [0.0, 1.0],
            ]
        )
    )
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0], dtype=np.int8)
    groups = np.array([4, 4], dtype=np.int32)
    ranker.fit(
        X,
        y,
        group=groups,
        eval_X=X,
        eval_y=y,
        eval_group=[groups],
        eval_metric=make_weekly_ndcg_metric(groups),
    )
    assert ranker.booster_ is not None
