from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from purchase_propensity.experiments.run_rolling_origin_backtest import (
    LOCKED_FOLDS,
    SCORE_METRICS,
    build_fold_plans,
    difference_rows,
    experiment_fingerprint,
    load_r4_spec,
    load_yaml,
    run_model_fold,
    summary_rows,
    validate_protocol,
    validate_train_only_manifest,
)
from purchase_propensity.features.contract import load_feature_contract

CONFIG = Path("configs/phase3a_rolling_origin.yaml")
CONTRACT = Path("configs/feature_contract.yaml")
MANIFEST = Path("data/manifests/modeling_v1_train_only.json")


def inputs() -> tuple[dict, dict]:
    config = load_yaml(CONFIG)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return config, manifest


def test_protocol_exactly_matches_the_four_predeclared_folds() -> None:
    config, _ = inputs()
    validate_protocol(config)
    assert config["folds"] == list(LOCKED_FOLDS)
    assert [row["fold_id"] for row in config["folds"]] == [1, 2, 3, 4]


def test_protocol_rejects_post_result_fold_changes() -> None:
    config, _ = inputs()
    changed = deepcopy(config)
    changed["folds"][0]["evaluation_cutoffs"][-1] = "2017-01-02"
    with pytest.raises(ValueError, match="Fold definitions differ"):
        validate_protocol(changed)


def test_train_only_manifest_exposes_no_other_split_records() -> None:
    _, manifest = inputs()
    contract = load_feature_contract(CONTRACT)
    validate_train_only_manifest(manifest, contract)
    assert manifest["downloaded_splits"] == ["train"]
    assert {row["split"] for row in manifest["files"]} == {"train"}
    assert len(manifest["files"]) == 34
    assert sum(row["rows"] for row in manifest["files"]) == 2_216_532
    assert sum(row["positives"] for row in manifest["files"]) == 3_635


def test_each_fold_has_expanding_train_two_cutoff_purge_and_four_weeks() -> None:
    config, manifest = inputs()
    plans = build_fold_plans(config, manifest)
    previous_training: set[str] = set()
    for plan in plans:
        training = set(plan["training_cutoffs"])
        purge = set(plan["purged_cutoffs"])
        evaluation = set(plan["evaluation_cutoffs"])
        assert len(purge) == 2
        assert len(evaluation) == 4
        assert training.isdisjoint(purge)
        assert training.isdisjoint(evaluation)
        assert purge.isdisjoint(evaluation)
        assert previous_training <= training
        assert plan["training_cutoffs"][-1] == plan["last_training_cutoff"]
        assert plan["last_training_cutoff"] < plan["purged_cutoffs"][0]
        assert plan["purged_cutoffs"][-1] < plan["evaluation_cutoffs"][0]
        previous_training = training


def test_r4_spec_resolves_the_frozen_selected_candidate() -> None:
    config, _ = inputs()
    spec = load_r4_spec(config)
    assert spec["name"] == "lgbm_r4_stochastic_regularized"
    assert config["models"]["r4"]["selected_tree_count"] == 168
    assert config["models"]["r4"]["random_state"] == 42
    assert spec["num_leaves"] == 15
    assert spec["min_child_samples"] == 500
    assert spec["subsample"] == 0.8
    assert spec["subsample_freq"] == 1
    assert spec["colsample_bytree"] == 0.8


def test_experiment_fingerprint_is_stable_and_model_fold_specific() -> None:
    kwargs = {
        "config_sha256": "a" * 64,
        "contract_sha256": "b" * 64,
        "manifest_sha256": "c" * 64,
        "fold_id": 1,
        "model_key": "logistic",
    }
    first = experiment_fingerprint(**kwargs)
    assert first == experiment_fingerprint(**kwargs)
    assert first != experiment_fingerprint(**{**kwargs, "fold_id": 2})
    assert first != experiment_fingerprint(**{**kwargs, "model_key": "r4"})


def synthetic_result(fold_id: int, model_key: str, value: float) -> dict:
    return {
        "fold_id": fold_id,
        "model_key": model_key,
        "evaluation_identity_sha256": f"fold-{fold_id}",
        **{name: value for name in SCORE_METRICS},
    }


def test_paired_differences_allow_r4_to_lose_without_failing() -> None:
    results = []
    for fold_id in range(1, 5):
        results.extend(
            [
                synthetic_result(fold_id, "logistic", 0.2),
                synthetic_result(fold_id, "r4", 0.1),
            ]
        )
    differences = difference_rows(results)
    assert len(differences) == 4
    assert all(row["average_precision"] == pytest.approx(-0.1) for row in differences)


def test_summary_uses_sample_standard_deviation() -> None:
    scorecard = pd.DataFrame(
        {
            "model_key": ["logistic"] * 4,
            "evaluation_rows": [10, 20, 30, 40],
            "evaluation_positives": [1, 2, 3, 4],
            "evaluation_prevalence": [0.1] * 4,
            **{name: [0.1, 0.2, 0.3, 0.4] for name in SCORE_METRICS},
        }
    )
    differences = pd.DataFrame(
        {
            "fold_id": [1, 2, 3, 4],
            "direction": ["r4_minus_logistic"] * 4,
            **{name: [-0.2, -0.1, 0.0, 0.1] for name in SCORE_METRICS},
        }
    )
    summaries = summary_rows(scorecard, differences)
    ap = next(
        row
        for row in summaries
        if row["subject"] == "logistic" and row["metric"] == "average_precision"
    )
    assert ap["sample_sd"] == pytest.approx(pd.Series([0.1, 0.2, 0.3, 0.4]).std(ddof=1))


def test_small_model_fold_smoke_uses_identical_evaluation_identity() -> None:
    config, _ = inputs()
    contract = load_feature_contract(CONTRACT)
    cutoffs = pd.date_range("2016-09-05", periods=10, freq="7D")
    rows = []
    for cutoff_index, cutoff in enumerate(cutoffs):
        for visitor_index in range(8):
            row = {
                "visitor_id": f"visitor-{visitor_index}",
                "cutoff_date": cutoff.date().isoformat(),
                "data_split": "train",
                contract.target: int(visitor_index == cutoff_index % 8),
            }
            for feature_index, feature in enumerate(contract.numeric_features):
                row[feature] = float(visitor_index + cutoff_index + feature_index)
            for feature in contract.categorical_features:
                row[feature] = "category-a" if visitor_index % 2 else "category-b"
            rows.append(row)
    frame = pd.DataFrame(rows).loc[:, list(contract.download_columns)]
    dates = pd.to_datetime(frame["cutoff_date"]).dt.date.astype("string")
    plan = {
        "fold_id": 99,
        "last_training_cutoff": cutoffs[3].date().isoformat(),
        "training_cutoffs": [value.date().isoformat() for value in cutoffs[:4]],
        "purged_cutoffs": [value.date().isoformat() for value in cutoffs[4:6]],
        "evaluation_cutoffs": [value.date().isoformat() for value in cutoffs[6:10]],
        "train_rows": 32,
        "train_positives": 4,
        "purged_rows": 16,
        "purged_positives": 2,
        "evaluation_rows": 32,
        "evaluation_positives": 4,
    }
    r4_spec = load_r4_spec(config)
    logistic, _ = run_model_fold(
        frame,
        dates,
        contract,
        config,
        r4_spec,
        plan,
        "logistic",
        fingerprint="a" * 64,
        n_jobs=1,
        verbosity=-1,
    )
    r4, _ = run_model_fold(
        frame,
        dates,
        contract,
        config,
        r4_spec,
        plan,
        "r4",
        fingerprint="b" * 64,
        n_jobs=1,
        verbosity=-1,
    )
    assert logistic["evaluation_identity_sha256"] == r4["evaluation_identity_sha256"]
    assert logistic["preprocessor_fit_rows"] == 32
    assert r4["preprocessor_fit_rows"] == 32
    assert logistic["raw_feature_count"] == 25
    assert r4["raw_feature_count"] == 24
