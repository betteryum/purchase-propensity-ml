from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


pytest.importorskip("lightgbm")

from purchase_propensity.experiments.run_regularized_lightgbm import (
    classifier_from_spec,
    load_config,
    modeling_contract,
    resolve_scale_pos_weight,
    temporal_inner_split,
)
from purchase_propensity.features.contract import load_feature_contract


CONTRACT = Path("configs/feature_contract.yaml")
CONFIG = Path("configs/phase3_regularized_lightgbm.yaml")


def test_representation_drops_constant_and_uses_rare_threshold() -> None:
    contract = load_feature_contract(CONTRACT)
    config = load_config(CONFIG)
    variant = modeling_contract(
        contract, config["representation"]["drop_features"]
    )
    assert "distinct_device_categories_30d" not in variant.model_features
    assert len(variant.model_features) == 24
    assert config["representation"]["categorical_min_frequency"] == 500


def test_temporal_inner_split_has_fit_purge_and_future_holdout() -> None:
    cutoffs = pd.date_range("2017-01-02", periods=10, freq="7D")
    metadata = pd.DataFrame(
        {
            "visitor_id": [f"v-{i}" for i in range(20)],
            "cutoff_date": np.repeat(cutoffs, 2),
        }
    )
    split = temporal_inner_split(
        metadata, early_stopping_cutoffs=4, purge_cutoffs=1
    )
    assert len(split.fit_cutoffs) == 5
    assert len(split.purge_cutoffs) == 1
    assert len(split.early_stopping_cutoffs) == 4
    assert split.fit_cutoffs[-1] < split.purge_cutoffs[0]
    assert split.purge_cutoffs[-1] < split.early_stopping_cutoffs[0]
    assert not set(split.fit_indices) & set(split.early_stopping_indices)


def test_candidate_chain_changes_one_major_factor_at_a_time() -> None:
    candidates = load_config(CONFIG)["candidates"]
    assert [row["name"] for row in candidates] == [
        "lgbm_r0_rare_fixed_100",
        "lgbm_r1_internal_early_stopping",
        "lgbm_r2_leaf_constrained",
        "lgbm_r3_l1_l2_regularized",
        "lgbm_r4_stochastic_regularized",
        "lgbm_r5_weighted_sensitivity",
    ]
    assert candidates[2]["min_child_samples"] == 500
    assert candidates[3]["reg_lambda"] == 5.0
    assert candidates[4]["subsample_freq"] == 1
    assert candidates[5]["scale_pos_weight"] == "sqrt_imbalance"


def test_classifier_applies_reproducible_regularized_parameters() -> None:
    spec = load_config(CONFIG)["candidates"][4]
    classifier = classifier_from_spec(
        spec,
        n_estimators=321,
        scale_pos_weight=1.0,
        n_jobs=1,
        verbosity=-1,
    )
    assert classifier.n_estimators == 321
    assert classifier.num_leaves == 15
    assert classifier.max_depth == 5
    assert classifier.min_child_samples == 500
    assert classifier.reg_alpha == 0.5
    assert classifier.reg_lambda == 5.0
    assert classifier.subsample == 0.8
    assert classifier.subsample_freq == 1
    assert classifier.colsample_bytree == 0.8
    assert classifier.deterministic is True
    assert classifier.force_col_wise is True


def test_sqrt_imbalance_weight_is_derived_from_train_labels() -> None:
    y = pd.Series([0] * 99 + [1])
    assert resolve_scale_pos_weight("sqrt_imbalance", y) == pytest.approx(
        np.sqrt(99)
    )
