from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.features.preprocessing import split_model_inputs
from purchase_propensity.models.train_logistic import (
    build_logistic_pipeline,
    coefficient_table,
    evaluate_scores,
)


CONTRACT_PATH = Path("configs/feature_contract.yaml")


def make_frame(rows: int = 40) -> pd.DataFrame:
    contract = load_feature_contract(CONTRACT_PATH)
    rng = np.random.default_rng(42)
    target = (np.arange(rows) % 5 == 0).astype("int8")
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
        data[column] = rng.normal(index, 1, size=rows) + target * 0.5
    for index, column in enumerate(contract.categorical_features):
        data[column] = np.where(
            np.arange(rows) % 2 == 0,
            f"category-a-{index}",
            f"category-b-{index}",
        )
    return pd.DataFrame(data)


def test_pipeline_has_fixed_baseline_configuration() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    pipeline = build_logistic_pipeline(contract)
    classifier = pipeline.named_steps["classifier"]

    assert list(pipeline.named_steps) == ["preprocessor", "classifier"]
    assert classifier.solver == "newton-cholesky"
    assert classifier.C == 1.0
    assert classifier.l1_ratio == 0.0
    assert classifier.class_weight is None
    assert classifier.tol == 1e-4
    assert classifier.max_iter == 100


def test_pipeline_fits_and_produces_nonconstant_finite_probabilities() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    inputs = split_model_inputs(make_frame(), contract, expected_split="train")
    pipeline = build_logistic_pipeline(contract)

    pipeline.fit(inputs.X, inputs.y)
    scores = pipeline.predict_proba(inputs.X)[:, 1]

    assert len(scores) == len(inputs.y)
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()
    assert np.unique(scores).size > 1
    assert pipeline.named_steps["classifier"].n_iter_[0] < 100


def test_evaluation_and_coefficients_align_with_pipeline_output() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    inputs = split_model_inputs(make_frame(), contract, expected_split="train")
    pipeline = build_logistic_pipeline(contract)
    pipeline.fit(inputs.X, inputs.y)
    scores = pipeline.predict_proba(inputs.X)[:, 1]

    metrics = evaluate_scores(inputs.metadata, inputs.y, scores)
    coefficients = coefficient_table(pipeline)

    assert metrics["validation_rows"] == len(inputs.y)
    assert metrics["unique_score_count"] > 1
    assert len(metrics["by_cutoff"]) == 2
    assert np.isfinite(metrics["average_precision"])
    assert len(coefficients) == len(
        pipeline.named_steps["preprocessor"].get_feature_names_out()
    )
    assert coefficients["feature"].is_unique
