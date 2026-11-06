from __future__ import annotations

from copy import deepcopy
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from purchase_propensity.scoring.score_batch import (
    build_batch_id,
    build_ranked_predictions,
    validate_scoring_input,
)


class FakeArtifact:
    raw_features = ("sessions_7d", "country")
    categorical_features = ("country",)
    metadata: ClassVar[dict[str, list[str]]] = {
        "numeric_features": ["sessions_7d"],
        "categorical_features": ["country"],
    }


def config() -> dict:
    return {
        "input_contract": {
            "identifier_column": "visitor_id",
            "cutoff_column": "cutoff_date",
            "forbidden_columns": ["future_purchase_14d", "data_split"],
        }
    }


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "visitor_id": ["b", "a", "c"],
            "cutoff_date": ["2017-01-02"] * 3,
            "sessions_7d": [1.0, 2.0, np.nan],
            "country": ["US", "CA", "US"],
        }
    )


def test_validate_scoring_input_accepts_contract() -> None:
    result = validate_scoring_input(
        frame(),
        FakeArtifact(),
        config(),
        expected_cutoff="2017-01-02",
    )
    assert len(result) == 3
    assert list(result.columns) == [
        "visitor_id",
        "cutoff_date",
        "sessions_7d",
        "country",
    ]


def test_validate_scoring_input_refuses_label() -> None:
    invalid = frame().assign(future_purchase_14d=0)
    with pytest.raises(ValueError, match="schema mismatch"):
        validate_scoring_input(
            invalid,
            FakeArtifact(),
            config(),
            expected_cutoff="2017-01-02",
        )


def test_validate_scoring_input_refuses_missing_feature() -> None:
    invalid = frame().drop(columns="country")
    with pytest.raises(ValueError, match="schema mismatch"):
        validate_scoring_input(
            invalid,
            FakeArtifact(),
            config(),
            expected_cutoff="2017-01-02",
        )


def test_validate_scoring_input_refuses_duplicate_visitor_cutoff() -> None:
    invalid = pd.concat([frame(), frame().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_scoring_input(
            invalid,
            FakeArtifact(),
            config(),
            expected_cutoff="2017-01-02",
        )


def test_validate_scoring_input_refuses_wrong_cutoff() -> None:
    invalid = deepcopy(frame())
    invalid.loc[0, "cutoff_date"] = "2017-01-09"
    with pytest.raises(ValueError, match="requested cutoff"):
        validate_scoring_input(
            invalid,
            FakeArtifact(),
            config(),
            expected_cutoff="2017-01-02",
        )


def test_validate_scoring_input_refuses_infinity() -> None:
    invalid = deepcopy(frame())
    invalid.loc[0, "sessions_7d"] = np.inf
    with pytest.raises(ValueError, match="infinity"):
        validate_scoring_input(
            invalid,
            FakeArtifact(),
            config(),
            expected_cutoff="2017-01-02",
        )


def test_build_ranked_predictions_is_deterministic() -> None:
    prepared = validate_scoring_input(
        frame(),
        FakeArtifact(),
        config(),
        expected_cutoff="2017-01-02",
    )
    probabilities = np.array([0.8, 0.8, 0.1])
    result = build_ranked_predictions(
        prepared,
        probabilities,
        model_name="model",
        artifact_sha256="a" * 64,
        batch_id="batch",
        top_fraction=0.34,
    )
    assert result["visitor_id"].tolist() == ["a", "b", "c"]
    assert result["score_rank"].tolist() == [1, 2, 3]
    assert result["selected_top_1pct"].tolist() == [True, True, False]


def test_build_ranked_predictions_refuses_wrong_shape() -> None:
    with pytest.raises(ValueError, match="does not match"):
        build_ranked_predictions(
            frame(),
            np.array([0.1]),
            model_name="model",
            artifact_sha256="a" * 64,
            batch_id="batch",
            top_fraction=0.01,
        )


def test_batch_id_is_stable_and_content_addressed() -> None:
    first = build_batch_id(
        input_sha256="a" * 64,
        artifact_sha256="b" * 64,
        cutoff_date="2017-01-02",
    )
    second = build_batch_id(
        input_sha256="a" * 64,
        artifact_sha256="b" * 64,
        cutoff_date="2017-01-02",
    )
    changed = build_batch_id(
        input_sha256="c" * 64,
        artifact_sha256="b" * 64,
        cutoff_date="2017-01-02",
    )
    assert first == second
    assert first != changed
    assert len(first) == 24
