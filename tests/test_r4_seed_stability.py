from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from purchase_propensity.experiments.run_r4_seed_stability import (
    LOCKED_PARAMETERS,
    LOCKED_SEEDS,
    SCORE_METRICS,
    build_r4_classifier,
    experiment_fingerprint,
    load_r4_source_spec,
    load_yaml,
    logistic_comparison_rows,
    nonseed_parameter_fingerprint,
    resolved_model_parameters,
    seed_42_reproduction,
    summary_rows,
    validate_protocol,
    validate_train_validation_manifest,
)
from purchase_propensity.features.contract import load_feature_contract

CONFIG = Path("configs/phase3a_r4_seed_stability.yaml")
CONTRACT = Path("configs/feature_contract.yaml")
MANIFEST = Path("data/manifests/modeling_v1_train_validation_only.json")


def inputs() -> tuple[dict, dict]:
    config = load_yaml(CONFIG)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return config, manifest


def test_protocol_freezes_exactly_five_seeds_including_selected_seed() -> None:
    config, _ = inputs()
    validate_protocol(config)
    assert tuple(config["seeds"]) == LOCKED_SEEDS
    assert config["seeds"][0] == 42
    assert config["governance"]["selected_seed_remains"] == 42


def test_protocol_rejects_seed_changes_after_registration() -> None:
    config, _ = inputs()
    changed = deepcopy(config)
    changed["seeds"][-1] = 9999
    with pytest.raises(ValueError, match="Seed list or order differs"):
        validate_protocol(changed)


def test_safe_manifest_contains_only_train_and_validation() -> None:
    _, manifest = inputs()
    contract = load_feature_contract(CONTRACT)
    validate_train_validation_manifest(manifest, contract)
    assert manifest["downloaded_splits"] == ["train", "validation"]
    assert {row["split"] for row in manifest["files"]} == {
        "train",
        "validation",
    }
    assert len(manifest["files"]) == 38
    assert sum(row["rows"] for row in manifest["files"]) == 2_421_644
    assert sum(row["positives"] for row in manifest["files"]) == 4_038


def test_source_spec_and_fixed_tree_count_match_selected_r4() -> None:
    config, _ = inputs()
    spec = load_r4_source_spec(config)
    assert spec["name"] == "lgbm_r4_stochastic_regularized"
    assert config["model"]["selected_tree_count"] == 168
    assert spec["learning_rate"] == 0.05
    assert spec["num_leaves"] == 15
    assert spec["min_child_samples"] == 500
    assert spec["subsample"] == 0.8
    assert spec["subsample_freq"] == 1
    assert spec["colsample_bytree"] == 0.8


def test_only_random_state_changes_between_classifiers() -> None:
    config, _ = inputs()
    spec = load_r4_source_spec(config)
    classifiers = [
        build_r4_classifier(
            spec,
            seed=seed,
            n_estimators=168,
            n_jobs=1,
            verbosity=-1,
        )
        for seed in LOCKED_SEEDS
    ]
    parameters = [resolved_model_parameters(model) for model in classifiers]
    assert [row["random_state"] for row in parameters] == list(LOCKED_SEEDS)
    assert len({nonseed_parameter_fingerprint(row) for row in parameters}) == 1
    for name, expected in LOCKED_PARAMETERS.items():
        assert all(row[name] == expected for row in parameters)
    assert all(row["n_estimators"] == 168 for row in parameters)


def test_fingerprint_is_stable_and_seed_specific() -> None:
    kwargs = {
        "config_sha256": "a" * 64,
        "contract_sha256": "b" * 64,
        "manifest_sha256": "c" * 64,
        "source_run_id": "source",
        "logistic_scorecard_sha256": "d" * 64,
        "seed": 42,
    }
    first = experiment_fingerprint(**kwargs)
    assert first == experiment_fingerprint(**kwargs)
    assert first != experiment_fingerprint(**{**kwargs, "seed": 628})


def synthetic_result(seed: int, value: float) -> dict:
    return {
        "seed": seed,
        "fit_seconds": value * 100,
        "transformed_feature_count": 182,
        **{metric: value for metric in SCORE_METRICS},
    }


def test_summary_uses_sample_sd_and_absolute_mean_cv() -> None:
    scorecard = pd.DataFrame(
        [
            synthetic_result(seed, value)
            for seed, value in zip(
                LOCKED_SEEDS,
                [0.04, 0.05, 0.06, 0.07, 0.08],
                strict=True,
            )
        ]
    )
    summary = summary_rows(scorecard)
    ap = next(row for row in summary if row["metric"] == "average_precision")
    expected = pd.Series([0.04, 0.05, 0.06, 0.07, 0.08])
    assert ap["mean"] == pytest.approx(expected.mean())
    assert ap["sample_sd"] == pytest.approx(expected.std(ddof=1))
    assert ap["coefficient_of_variation"] == pytest.approx(
        expected.std(ddof=1) / abs(expected.mean())
    )


def test_logistic_counts_are_descriptive_and_do_not_select_a_seed() -> None:
    results = [
        synthetic_result(seed, value)
        for seed, value in zip(
            LOCKED_SEEDS,
            [0.04, 0.05, 0.06, 0.07, 0.08],
            strict=True,
        )
    ]
    logistic = {metric: 0.055 for metric in SCORE_METRICS}
    comparisons = logistic_comparison_rows(results, logistic)
    ap = next(row for row in comparisons if row["metric"] == "average_precision")
    loss = next(row for row in comparisons if row["metric"] == "log_loss")
    assert ap["r4_seeds_better"] == 3
    assert loss["r4_seeds_better"] == 2
    assert all(row["descriptive_only"] is True for row in comparisons)


def test_seed_42_reproduction_uses_source_run_and_tolerance() -> None:
    config, _ = inputs()
    result = synthetic_result(42, 0.06)
    result["mlflow_run_id"] = "new-seed-42-run"
    reference = {
        "run_id": config["reference"]["selected_source_run_id"],
        "metrics": {metric: 0.06000001 for metric in SCORE_METRICS},
    }
    comparison = seed_42_reproduction(result, reference, config)
    assert comparison["source_run_id"] == ("85a0150d05bf4961a892b1379bdc88b0")
    assert comparison["new_seed_42_run_id"] == "new-seed-42-run"
    assert comparison["all_metrics_within_tolerance"] is True


def test_seed_42_reproduction_detects_material_drift() -> None:
    config, _ = inputs()
    result = synthetic_result(42, 0.06)
    result["mlflow_run_id"] = "new-seed-42-run"
    reference = {
        "run_id": config["reference"]["selected_source_run_id"],
        "metrics": {metric: 0.07 for metric in SCORE_METRICS},
    }
    comparison = seed_42_reproduction(result, reference, config)
    assert comparison["all_metrics_within_tolerance"] is False
