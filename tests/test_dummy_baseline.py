from __future__ import annotations

import numpy as np
import pandas as pd

from purchase_propensity.models.train_dummy import (
    evaluate_dummy,
    fit_dummy_prior,
    positive_probabilities,
)


def test_prior_probability_is_learned_from_training_labels() -> None:
    y_train = pd.Series([0, 0, 0, 1], dtype="int8")
    model = fit_dummy_prior(y_train)

    scores = positive_probabilities(model, rows=3)

    np.testing.assert_allclose(scores, [0.25, 0.25, 0.25])
    assert model.strategy == "prior"


def test_validation_features_cannot_change_dummy_scores() -> None:
    y_train = pd.Series([0, 0, 0, 1], dtype="int8")
    model = fit_dummy_prior(y_train)

    one_score = positive_probabilities(model, rows=1)
    many_scores = positive_probabilities(model, rows=100)

    assert one_score[0] == many_scores[0]
    assert np.unique(many_scores).size == 1


def test_dummy_metrics_have_expected_no_information_values() -> None:
    y_train = pd.Series([0, 0, 0, 1], dtype="int8")
    model = fit_dummy_prior(y_train)
    validation = pd.DataFrame(
        {
            "cutoff_date": pd.to_datetime(
                ["2017-01-02"] * 4 + ["2017-01-09"] * 4
            ),
            "future_purchase_14d": [0, 0, 0, 1, 0, 0, 1, 1],
        }
    )

    metrics = evaluate_dummy(
        model,
        validation,
        target="future_purchase_14d",
    )

    assert metrics["unique_score_count"] == 1
    assert metrics["predicted_positive_probability"] == 0.25
    assert metrics["average_precision"] == validation[
        "future_purchase_14d"
    ].mean()
    assert metrics["roc_auc"] == 0.5
    assert metrics["confusion_matrix_at_0_5"] == {
        "true_negative": 5,
        "false_positive": 0,
        "false_negative": 3,
        "true_positive": 0,
    }
    assert len(metrics["by_cutoff"]) == 2
