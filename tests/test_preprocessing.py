from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.features.preprocessing import (
    assert_transformed_matrix,
    build_linear_preprocessor,
    split_model_inputs,
)


CONTRACT_PATH = Path("configs/feature_contract.yaml")


def make_frame() -> pd.DataFrame:
    contract = load_feature_contract(CONTRACT_PATH)
    rows = 4
    data: dict[str, object] = {
        "visitor_id": ["a", "b", "c", "d"],
        "cutoff_date": pd.to_datetime(["2017-01-02"] * rows),
        "data_split": ["train"] * rows,
        "future_purchase_14d": [0, 1, 0, 0],
    }
    for index, column in enumerate(contract.numeric_features):
        data[column] = [1.0 + index, 2.0 + index, np.nan, 4.0 + index]
    for index, column in enumerate(contract.categorical_features):
        data[column] = [f"a{index}", f"b{index}", None, f"a{index}"]
    return pd.DataFrame(data)


def test_model_input_separation_excludes_ids_split_and_target() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    inputs = split_model_inputs(make_frame(), contract, expected_split="train")

    assert tuple(inputs.X.columns) == contract.model_features
    assert set(inputs.X.columns).isdisjoint(contract.forbidden_model_columns)
    assert list(inputs.metadata.columns) == [
        *contract.identifier_columns,
        contract.split_column,
    ]
    assert inputs.y.dtype == "int8"


def test_preprocessor_returns_sparse_finite_matrix_and_preserves_rows() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    inputs = split_model_inputs(make_frame(), contract)
    preprocessor = build_linear_preprocessor(contract)

    matrix = preprocessor.fit_transform(inputs.X)
    assert_transformed_matrix(matrix, expected_rows=len(inputs.X))

    assert sparse.issparse(matrix)
    assert np.isfinite(matrix.data).all()
    assert matrix.shape[1] == len(preprocessor.get_feature_names_out())


def test_numeric_imputer_learns_training_medians_only() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    inputs = split_model_inputs(make_frame(), contract)
    preprocessor = build_linear_preprocessor(contract)
    preprocessor.fit(inputs.X)

    numeric = preprocessor.named_transformers_["numeric"]
    learned = numeric.named_steps["imputer"].statistics_
    expected_first_median = 2.0
    assert learned[0] == expected_first_median


def test_unseen_validation_categories_do_not_refit_or_change_shape() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    train_inputs = split_model_inputs(make_frame(), contract)
    preprocessor = build_linear_preprocessor(contract)
    train_matrix = preprocessor.fit_transform(train_inputs.X)

    validation = make_frame().iloc[[0]].copy()
    validation["visitor_id"] = "new-user"
    validation["data_split"] = "validation"
    for column in contract.categorical_features:
        validation[column] = "never-seen-in-train"
    validation_inputs = split_model_inputs(
        validation,
        contract,
        expected_split="validation",
    )
    validation_matrix = preprocessor.transform(validation_inputs.X)

    assert validation_matrix.shape[0] == 1
    assert validation_matrix.shape[1] == train_matrix.shape[1]
    assert np.isfinite(validation_matrix.data).all()


def test_duplicate_visitor_cutoff_is_rejected() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    frame = make_frame()
    frame.loc[1, ["visitor_id", "cutoff_date"]] = frame.loc[
        0, ["visitor_id", "cutoff_date"]
    ]

    with pytest.raises(ValueError, match="duplicate visitor-cutoff"):
        split_model_inputs(frame, contract)


def test_schema_drift_is_rejected() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    frame = make_frame().drop(columns=[contract.numeric_features[0]])

    with pytest.raises(ValueError, match="schema mismatch"):
        split_model_inputs(frame, contract)
