from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from purchase_propensity.data.observation_windows import (
    download_columns,
    load_window_config,
    load_window_split,
)


CONFIG = Path("configs/phase3_observation_windows.yaml")
R4_CONFIG = Path("configs/phase3_regularized_lightgbm.yaml")
BUILD_SQL = Path("sql/08_build_observation_window_dataset.sql")
VALIDATE_SQL = Path("sql/09_validate_observation_window_dataset.sql")
DOWNLOAD_SQL = Path("sql/10_select_observation_window_input.sql")
DOWNLOADER = Path(
    "src/purchase_propensity/data/download_observation_windows.py"
)


def test_protocol_has_three_symmetric_preregistered_windows() -> None:
    config = load_window_config(CONFIG)
    assert config["windows_days"] == [7, 14, 30]
    assert len(config["numeric_features"]) == 17
    assert len(config["categorical_features"]) == 6
    assert len(download_columns(config)) == 28
    assert config["source"]["expected_rows"] == 2_841_748
    assert config["source"]["expected_columns"] == 37
    assert config["source"]["expected_sessions_rows"] == 903_653
    assert config["materialized_output"]["expected_rows"] == 2_841_748 * 3
    assert config["materialized_output"]["requires_billing"] is True


def test_r4_learner_is_held_fixed() -> None:
    experiment = load_window_config(CONFIG)["r4_model"]
    regularized = yaml.safe_load(R4_CONFIG.read_text(encoding="utf-8"))
    r4 = next(
        row
        for row in regularized["candidates"]
        if row["name"] == "lgbm_r4_stochastic_regularized"
    )
    compared = set(r4) - {"name", "hypothesis"}
    assert {key: experiment[key] for key in compared} == {
        key: r4[key] for key in compared
    }


def test_sql_uses_the_existing_audited_spine_and_strict_past_join() -> None:
    sql = DOWNLOAD_SQL.read_text(encoding="utf-8")
    assert "INSERT INTO" not in sql
    assert "CREATE OR REPLACE" not in sql
    assert "data_split = @data_split" in sql
    assert "cutoff_date = @cutoff_date" in sql
    assert "modeling_dataset_v1" in sql
    assert "sessions_v1" in sql
    assert "feature_window_end_exclusive" in sql
    assert "s.session_date >= e.feature_window_start" in sql
    assert "s.session_date < e.feature_window_end_exclusive" in sql
    assert "UNNEST([7, 14, 30])" in sql
    assert "label_window" not in sql
    assert "future_first_purchase" not in sql


def test_optional_materialization_is_explicitly_billing_only() -> None:
    config = load_window_config(CONFIG)
    sql = BUILD_SQL.read_text(encoding="utf-8")
    assert config["materialized_output"]["requires_billing"] is True
    assert "INSERT INTO" in sql


def test_validation_sql_covers_identity_time_domains_and_nesting() -> None:
    sql = VALIDATE_SQL.read_text(encoding="utf-8")
    for phrase in (
        "Duplicate visitor-cutoff-window",
        "Point-in-time window violation",
        "Required modeling values contain NULL",
        "Window rows do not share one label and split",
        "Nested-window monotonicity violation",
        "Split/window row or positive totals changed",
    ):
        assert phrase in sql


def test_test_and_purged_splits_cannot_be_loaded() -> None:
    with pytest.raises(ValueError, match="locked split"):
        load_window_split("test", 30, config_path=CONFIG)
    with pytest.raises(ValueError, match="locked split"):
        load_window_split("purged", 30, config_path=CONFIG)
    downloader = DOWNLOADER.read_text(encoding="utf-8")
    assert 'choices=["train", "validation"]' in downloader
    assert "allow-test" not in downloader


def test_adoption_rule_is_material_and_not_score_chasing() -> None:
    rule = load_window_config(CONFIG)["adoption_rule"]
    assert rule == {
        "minimum_ap_improvement": 0.001,
        "maximum_lift_at_1pct_drop": 0.5,
        "maximum_weekly_min_lift_drop": 1.0,
        "tie_tolerance_ap": 0.0005,
        "test_policy": "locked",
    }
