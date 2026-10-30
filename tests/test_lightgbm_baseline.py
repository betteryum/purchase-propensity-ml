from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


pytest.importorskip("lightgbm")

from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.features.preprocessing import split_model_inputs
from purchase_propensity.models.train_lightgbm import (
    build_lightgbm_pipeline,
    feature_importance_table,
)


CONTRACT_PATH = Path("configs/feature_contract.yaml")


def make_frame(rows: int = 200) -> pd.DataFrame:
    contract = load_feature_contract(CONTRACT_PATH)
    rng = np.random.default_rng(42)
    target = (np.arange(rows) % 10 == 0).astype("int8")
    data: dict[str, object] = {
        "visitor_id": [f"visitor-{i}" for i in range(rows)],
        "cutoff_date": pd.to_datetime(
            ["2017-05-15"] * (rows // 2)
            + ["2017-05-22"] * (rows - rows // 2)
        ),
        "data_split": ["train"] * rows,
        "future_purchase_14d": target,
    }
    for index, column in enumerate(contract.numeric_features):
        signal = target * 3.0 if index == 0 else target * 0.2
        data[column] = rng.normal(index, 1, size=rows) + signal
    for index, column in enumerate(contract.categorical_features):
        data[column] = np.where(
            np.arange(rows) % 2 == 0,
            f"category-a-{index}",
            f"category-b-{index}",
        )
    return pd.DataFrame(data)


def test_pipeline_has_fixed_default_candidate_configuration() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    pipeline = build_lightgbm_pipeline(contract)
    classifier = pipeline.named_steps["classifier"]

    assert list(pipeline.named_steps) == ["preprocessor", "classifier"]
    assert classifier.boosting_type == "gbdt"
    assert classifier.n_estimators == 100
    assert classifier.learning_rate == 0.1
    assert classifier.num_leaves == 31
    assert classifier.class_weight is None
    assert classifier.random_state == 42
    assert classifier.deterministic is True
    assert classifier.force_col_wise is True


def test_pipeline_fits_and_produces_nonconstant_probabilities() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    inputs = split_model_inputs(make_frame(), contract, expected_split="train")
    pipeline = build_lightgbm_pipeline(contract, n_jobs=1)

    pipeline.fit(inputs.X, inputs.y)
    scores = pipeline.predict_proba(inputs.X)[:, 1]

    assert len(scores) == len(inputs.y)
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()
    assert np.unique(scores).size > 1
    assert pipeline.named_steps["classifier"].n_estimators_ == 100


def test_feature_importance_aligns_with_transformed_features() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    inputs = split_model_inputs(make_frame(), contract, expected_split="train")
    pipeline = build_lightgbm_pipeline(contract, n_jobs=1)
    pipeline.fit(inputs.X, inputs.y)

    importance = feature_importance_table(pipeline)
    transformed_count = len(
        pipeline.named_steps["preprocessor"].get_feature_names_out()
    )

    assert len(importance) == transformed_count
    assert importance["feature"].is_unique
    assert np.isfinite(importance["gain"]).all()
    assert np.isclose(importance["gain_fraction"].sum(), 1.0)
