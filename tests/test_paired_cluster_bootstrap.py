from __future__ import annotations

import ast
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from purchase_propensity.evaluation.ranking import evaluate_ranking_scores
from purchase_propensity.experiments.cluster_bootstrap import (
    DELTA_COLUMNS,
    bootstrap_distribution,
    build_bootstrap_plans,
    cluster_multiplicities,
    metrics_from_row_weights,
    multiplicity_sha256,
    summarize_distribution,
    weighted_average_precision,
)
from purchase_propensity.experiments.run_paired_cluster_bootstrap import (
    _existing_run,
    load_yaml,
    validate_protocol,
)
from purchase_propensity.experiments.run_r4_seed_stability import (
    validate_train_validation_manifest,
)
from purchase_propensity.features.contract import load_feature_contract

CONFIG = Path("configs/phase3a_paired_cluster_bootstrap.yaml")
CONTRACT = Path("configs/feature_contract.yaml")
MANIFEST = Path("data/manifests/modeling_v1_train_validation_only.json")
RUNNER = Path("src/purchase_propensity/experiments/run_paired_cluster_bootstrap.py")


def synthetic_predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "visitor_id": ["a", "a", "b", "b", "c", "c", "d", "d"],
            "cutoff_date": [
                "2017-05-15",
                "2017-05-22",
                "2017-05-15",
                "2017-05-22",
                "2017-05-15",
                "2017-05-22",
                "2017-05-15",
                "2017-05-22",
            ],
            "target": [1, 0, 0, 1, 0, 0, 1, 0],
            "r4_score": [0.9, 0.3, 0.4, 0.8, 0.2, 0.1, 0.7, 0.4],
            "logistic_score": [0.8, 0.4, 0.5, 0.7, 0.3, 0.2, 0.6, 0.5],
        }
    )


def bootstrap_safe_predictions() -> pd.DataFrame:
    rows = []
    for index in range(40):
        for cutoff_index, cutoff in enumerate(("2017-05-15", "2017-05-22")):
            target = (index + cutoff_index) % 2
            rows.append(
                {
                    "visitor_id": f"v-{index:02d}",
                    "cutoff_date": cutoff,
                    "target": target,
                    "r4_score": 0.7 if target else 0.2 + index / 1000,
                    "logistic_score": 0.65 if target else 0.25 + index / 1000,
                }
            )
    return pd.DataFrame(rows)


def physically_expand(
    frame: pd.DataFrame, multiplicities: dict[str, int]
) -> pd.DataFrame:
    rows = []
    for row in frame.itertuples(index=False):
        for occurrence in range(multiplicities[row.visitor_id]):
            payload = row._asdict()
            payload["visitor_id"] = f"{row.visitor_id}__draw_{occurrence}"
            rows.append(payload)
    return pd.DataFrame(rows)


def test_protocol_is_exactly_frozen() -> None:
    config = load_yaml(CONFIG)
    validate_protocol(config)
    assert config["bootstrap"]["n_resamples"] == 2000
    assert config["bootstrap"]["seed"] == 2026
    assert config["data"]["resampling_unit"] == "visitor_id"
    assert config["models"]["r4"]["selected_seed"] == 42
    assert config["governance"]["test_accessed"] is False


def test_protocol_rejects_row_bootstrap_or_seed_change() -> None:
    config = load_yaml(CONFIG)
    changed = deepcopy(config)
    changed["data"]["resampling_unit"] = "visitor_cutoff_row"
    with pytest.raises(ValueError, match="visitor_id"):
        validate_protocol(changed)
    changed = deepcopy(config)
    changed["bootstrap"]["seed"] = 999
    with pytest.raises(ValueError, match="protocol drift"):
        validate_protocol(changed)


def test_safe_manifest_exposes_only_train_and_validation() -> None:
    contract = load_feature_contract(CONTRACT)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    validate_train_validation_manifest(manifest, contract)
    assert manifest["downloaded_splits"] == ["train", "validation"]
    assert {row["split"] for row in manifest["files"]} == {
        "train",
        "validation",
    }


def test_cluster_codes_keep_all_cutoff_rows_together() -> None:
    plans = build_bootstrap_plans(synthetic_predictions())
    assert len(plans.visitor_ids) == 4
    for visitor in plans.visitor_ids:
        indices = np.flatnonzero(
            synthetic_predictions()["visitor_id"].to_numpy() == visitor
        )
        assert len(set(plans.visitor_codes[indices].tolist())) == 1
        assert len(indices) == 2


def test_integer_multiplicity_matches_physical_cluster_expansion() -> None:
    frame = synthetic_predictions()
    plans = build_bootstrap_plans(frame)
    multiplicity_by_visitor = {"a": 2, "b": 2, "c": 1, "d": 1}
    multiplicities = np.array(
        [multiplicity_by_visitor[name] for name in plans.visitor_ids],
        dtype="int64",
    )
    row_weights = multiplicities[plans.visitor_codes]
    weighted = metrics_from_row_weights(plans, row_weights)
    expanded = physically_expand(frame, multiplicity_by_visitor)

    for role, column in (("r4", "r4_score"), ("logistic", "logistic_score")):
        target = expanded["target"].to_numpy()
        score = expanded[column].to_numpy()
        ranking = evaluate_ranking_scores(
            expanded[["visitor_id", "cutoff_date"]],
            target,
            score,
            top_fractions=(0.01,),
        )["fractions"][0]
        assert weighted[role]["average_precision"] == pytest.approx(
            average_precision_score(target, score)
        )
        assert weighted[role]["log_loss"] == pytest.approx(
            log_loss(target, score, labels=[0, 1])
        )
        assert weighted[role]["brier_score"] == pytest.approx(
            brier_score_loss(target, score, pos_label=1)
        )
        assert weighted[role]["lift_at_1pct"] == pytest.approx(
            ranking["micro"]["tie_aware_expected_lift"]
        )
        assert weighted[role]["weekly_min_lift_at_1pct"] == pytest.approx(
            min(row["tie_aware_expected_lift"] for row in ranking["by_cutoff"])
        )


def test_weighted_average_precision_matches_sklearn_sample_weight() -> None:
    frame = synthetic_predictions()
    plans = build_bootstrap_plans(frame)
    weights = np.array([2, 2, 3, 3, 1, 1, 4, 4], dtype="int64")
    assert weighted_average_precision(plans.r4_ap, weights) == pytest.approx(
        average_precision_score(
            frame["target"], frame["r4_score"], sample_weight=weights
        )
    )


def test_weighted_average_precision_ignores_unselected_leading_score_groups() -> None:
    frame = synthetic_predictions()
    plans = build_bootstrap_plans(frame)
    weights = np.array([0, 1, 1, 1, 1, 1, 1, 1], dtype="int64")
    assert weighted_average_precision(plans.r4_ap, weights) == pytest.approx(
        average_precision_score(
            frame["target"], frame["r4_score"], sample_weight=weights
        )
    )


def test_both_models_use_the_same_cluster_sample() -> None:
    frame = bootstrap_safe_predictions()
    frame["logistic_score"] = frame["r4_score"]
    plans = build_bootstrap_plans(frame)
    distribution = bootstrap_distribution(plans, n_resamples=8, seed=2026)
    for column in DELTA_COLUMNS.values():
        assert np.allclose(distribution[column], 0.0)
    assert distribution["sampled_cluster_draws"].eq(40).all()


def test_bootstrap_distribution_is_reproducible_and_complete() -> None:
    plans = build_bootstrap_plans(bootstrap_safe_predictions())
    first = bootstrap_distribution(plans, n_resamples=12, seed=2026)
    second = bootstrap_distribution(plans, n_resamples=12, seed=2026)
    pd.testing.assert_frame_equal(first, second)
    assert first["replicate"].tolist() == list(range(12))
    assert first["sample_sha256"].nunique() > 1
    assert first["represented_cutoffs"].eq(2).all()


def test_cluster_sample_hash_replays_from_rng() -> None:
    rng = np.random.default_rng(2026)
    first = cluster_multiplicities(rng, 10)
    rng = np.random.default_rng(2026)
    second = cluster_multiplicities(rng, 10)
    assert np.array_equal(first, second)
    assert first.sum() == 10
    assert multiplicity_sha256(first) == multiplicity_sha256(second)


def test_summary_uses_percentiles_and_direction_aware_fraction() -> None:
    observed = {
        role: {name: 0.0 for name in DELTA_COLUMNS}
        for role in ("r4", "logistic", "delta")
    }
    distribution = pd.DataFrame(
        {column: [-2.0, -1.0, 1.0, 2.0] for column in DELTA_COLUMNS.values()}
    )
    rows = {
        row["metric"]: row for row in summarize_distribution(distribution, observed)
    }
    assert rows["average_precision"]["fraction_delta_gt_zero"] == 0.5
    assert rows["average_precision"]["favorable_fraction"] == 0.5
    assert rows["log_loss"]["favorable_direction"] == "negative"
    assert rows["log_loss"]["favorable_fraction"] == 0.5
    assert rows["weekly_min_lift_at_1pct"]["exploratory"] is True
    assert rows["average_precision"]["percentile_2_5"] == pytest.approx(-1.925)
    assert rows["average_precision"]["percentile_97_5"] == pytest.approx(1.925)


def test_runner_contains_no_fit_call() -> None:
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    fit_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "fit"
    ]
    assert fit_calls == []


def test_prediction_snapshot_rejects_duplicate_visitor_cutoff() -> None:
    frame = synthetic_predictions()
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        build_bootstrap_plans(duplicated)


def test_replicate_with_missing_cutoff_positives_fails_instead_of_dropping() -> None:
    frame = synthetic_predictions()
    plans = build_bootstrap_plans(frame)
    weights = np.array([0, 0, 1, 0, 1, 0, 0, 0], dtype="int64")
    with pytest.raises(ValueError, match="positives"):
        metrics_from_row_weights(plans, weights)


def test_failed_current_mlflow_attempt_is_superseded_for_safe_retry() -> None:
    run = SimpleNamespace(
        info=SimpleNamespace(run_id="failed-run", status="FAILED"),
        data=SimpleNamespace(tags={"record_status": "current"}),
    )

    class Client:
        def __init__(self) -> None:
            self.tags: list[tuple[str, str, str]] = []

        def search_runs(self, **_: object) -> list[object]:
            return [run]

        def set_tag(self, run_id: str, name: str, value: str) -> None:
            self.tags.append((run_id, name, value))

    client = Client()
    assert _existing_run(client, "experiment", "fingerprint") is None
    assert client.tags == [
        ("failed-run", "record_status", "superseded"),
        ("failed-run", "selection_eligible", "false"),
    ]
