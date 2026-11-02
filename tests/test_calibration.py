from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from purchase_propensity.experiments.calibration import (
    IsotonicCalibrator,
    SigmoidCalibrator,
    calibration_diagnostics,
    reliability_table,
    temporal_calibration_split,
)
from purchase_propensity.experiments.run_calibration import main as run_main
from purchase_propensity.experiments.validate_calibration import passes_adoption


CONFIG = Path("configs/phase3_calibration.yaml")


def config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_protocol_shortlists_two_models_two_methods_and_locks_test() -> None:
    protocol = config()
    assert protocol["base_candidates"] == [
        "lgbm_r2_leaf_constrained",
        "lgbm_r4_stochastic_regularized",
    ]
    assert protocol["methods"] == ["sigmoid", "isotonic"]
    assert protocol["adoption_rule"]["test_policy"] == "locked"


def test_temporal_calibration_split_is_ordered_disjoint_and_purged() -> None:
    cutoffs = pd.date_range("2017-01-02", periods=10, freq="7D")
    metadata = pd.DataFrame(
        {
            "visitor_id": [f"v-{index}" for index in range(20)],
            "cutoff_date": np.repeat(cutoffs, 2),
        }
    )
    split = temporal_calibration_split(
        metadata, calibration_cutoffs=4, purge_cutoffs=1
    )
    assert len(split.fit_cutoffs) == 5
    assert len(split.purge_cutoffs) == 1
    assert len(split.calibration_cutoffs) == 4
    assert split.fit_cutoffs[-1] < split.purge_cutoffs[0]
    assert split.purge_cutoffs[-1] < split.calibration_cutoffs[0]
    assert not set(split.fit_indices) & set(split.calibration_indices)


def test_sigmoid_calibrator_is_finite_bounded_and_monotone() -> None:
    margin = np.linspace(-5.0, 5.0, 200)
    target = (margin + np.sin(margin) > 0.3).astype("int8")
    calibrated = SigmoidCalibrator().fit(margin, target).predict(margin)
    assert np.isfinite(calibrated).all()
    assert ((0.0 <= calibrated) & (calibrated <= 1.0)).all()
    assert np.all(np.diff(calibrated) >= 0.0)


def test_isotonic_calibrator_is_finite_bounded_and_monotone() -> None:
    probability = np.linspace(0.001, 0.999, 200)
    target = (probability + 0.08 * np.sin(probability * 20) > 0.55).astype("int8")
    calibrated = (
        IsotonicCalibrator().fit(probability, target).predict(probability)
    )
    assert np.isfinite(calibrated).all()
    assert ((0.0 <= calibrated) & (calibrated <= 1.0)).all()
    assert np.all(np.diff(calibrated) >= 0.0)


def test_reliability_table_preserves_rows_and_diagnostics_are_bounded() -> None:
    probability = np.linspace(0.0001, 0.2, 100)
    target = np.array([0] * 90 + [1] * 10, dtype="int8")
    table = reliability_table(target, probability, bins=10)
    diagnostics = calibration_diagnostics(table)
    assert table["rows"].sum() == 100
    assert table["positives"].sum() == 10
    assert len(table) == 10
    assert 0.0 <= diagnostics["expected_calibration_error"] <= 1.0
    assert 0.0 <= diagnostics["maximum_calibration_error"] <= 1.0


def test_adoption_gate_requires_calibration_and_ranking_guardrails() -> None:
    rule = config()["adoption_rule"]
    raw = {
        "log_loss": 0.010,
        "brier": 0.002,
        "ece": 0.001,
        "average_precision": 0.063,
        "lift_at_1pct": 30.0,
        "weekly_min_lift": 24.7,
    }
    improved = {
        "log_loss": 0.0099,
        "brier": 0.002,
        "ece": 0.0009,
        "average_precision": 0.063,
        "lift_at_1pct": 30.0,
        "weekly_min_lift": 24.7,
    }
    adopted, checks = passes_adoption(improved, raw, rule)
    assert adopted
    assert all(checks.values())
    degraded = dict(improved, lift_at_1pct=29.0)
    adopted, checks = passes_adoption(degraded, raw, rule)
    assert not adopted
    assert checks["lift_at_1pct"] is False


def test_runner_never_loads_test_split() -> None:
    source = inspect.getsource(run_main)
    assert 'load_local_split(\n        "train"' in source
    assert 'load_local_split(\n        "validation"' in source
    assert 'load_local_split("test"' not in source


def test_calibration_tail_requires_positive_support() -> None:
    source = inspect.getsource(run_main)
    assert "Calibration tail has too few positive examples" in source
    assert config()["calibration_split"] == {
        "calibration_cutoffs": 4,
        "purge_cutoffs": 1,
    }
