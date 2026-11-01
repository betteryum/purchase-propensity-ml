from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


pytest.importorskip("catboost")

from purchase_propensity.experiments.run_catboost import (
    CatBoostInputAdapter,
    classifier_from_spec,
    load_config,
    sorted_inputs,
)
from purchase_propensity.features.preprocessing import ModelInputs


CONFIG = Path("configs/phase3_catboost.yaml")


def test_adapter_learns_numeric_median_and_preserves_named_categories() -> None:
    train = pd.DataFrame(
        {
            "numeric": [1.0, np.nan, 3.0],
            "category": ["desktop", pd.NA, "mobile"],
        }
    )
    adapter = CatBoostInputAdapter(("numeric",), ("category",))
    transformed = adapter.fit_transform(train)
    assert list(transformed.columns) == ["numeric", "category"]
    assert transformed["numeric"].tolist() == [1.0, 2.0, 3.0]
    assert transformed["category"].tolist() == [
        "desktop",
        "__MISSING__",
        "mobile",
    ]
    assert adapter.get_feature_names_out().tolist() == ["numeric", "category"]


def test_adapter_reuses_train_median_on_future_rows() -> None:
    adapter = CatBoostInputAdapter(("numeric",), ("category",))
    adapter.fit(pd.DataFrame({"numeric": [1.0, 3.0], "category": ["a", "b"]}))
    future = adapter.transform(
        pd.DataFrame({"numeric": [np.nan, 100.0], "category": ["new", "a"]})
    )
    assert future["numeric"].tolist() == [2.0, 100.0]
    assert future["category"].tolist() == ["new", "a"]


def test_sorted_inputs_never_places_later_cutoff_before_earlier_cutoff() -> None:
    inputs = ModelInputs(
        X=pd.DataFrame({"x": [30, 10, 20]}),
        y=pd.Series([0, 1, 0]),
        metadata=pd.DataFrame(
            {
                "visitor_id": ["b", "z", "a"],
                "cutoff_date": ["2017-01-09", "2017-01-02", "2017-01-09"],
                "data_split": ["train"] * 3,
            }
        ),
    )
    result = sorted_inputs(inputs)
    assert result.X["x"].tolist() == [10, 20, 30]
    assert result.y.tolist() == [1, 0, 0]
    dates = pd.to_datetime(result.metadata["cutoff_date"])
    assert dates.is_monotonic_increasing


def test_candidate_chain_and_native_categorical_contract() -> None:
    config = load_config(CONFIG)
    assert config["representation"]["expected_raw_features"] == 24
    assert config["representation"]["expected_numeric_features"] == 18
    assert config["representation"]["expected_categorical_features"] == 6
    assert config["representation"]["native_categorical"] is True
    assert config["ordering"]["has_time"] is True
    assert [row["name"] for row in config["candidates"]] == [
        "catboost_c0_native_time_baseline",
        "catboost_c1_depth_regularized",
        "catboost_c2_bernoulli_stochastic",
    ]
    assert config["candidates"][1]["depth"] == 5
    assert config["candidates"][2]["subsample"] == 0.8


def test_classifier_uses_time_order_and_named_categorical_features() -> None:
    spec = load_config(CONFIG)["candidates"][2]
    model = classifier_from_spec(
        spec,
        iterations=123,
        categorical_features=("category_a", "category_b"),
        thread_count=1,
        verbose=0,
        use_best_model=False,
    )
    params = model.get_params()
    assert params["iterations"] == 123
    assert params["has_time"] is True
    assert params["cat_features"] == ["category_a", "category_b"]
    assert params["bootstrap_type"] == "Bernoulli"
    assert params["subsample"] == 0.8
    assert params["task_type"] == "CPU"
    assert "class_weights" not in params
    assert "scale_pos_weight" not in params
