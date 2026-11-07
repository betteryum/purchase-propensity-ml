from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import yaml

from purchase_propensity.experiments.select_final_model import main, select_shortlist

CONFIG = Path("configs/phase3_final_selection.yaml")


def config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def row(
    name: str, ap: float, lift: float, weekly: float, log_loss: float, brier: float
) -> dict:
    return {
        "model_name": name,
        "average_precision": ap,
        "lift_at_1pct": lift,
        "weekly_min_lift": weekly,
        "log_loss": log_loss,
        "brier": brier,
    }


def test_protocol_locks_test_and_freezes_representation() -> None:
    protocol = config()
    assert protocol["test_policy"] == "locked"
    assert (
        protocol["selected_representation_contract"]["feature_windows"]
        == "mixed_7d_30d"
    )
    assert (
        protocol["selected_representation_contract"]["probability_representation"]
        == "raw"
    )


def test_selection_prefers_ap_after_business_guardrails() -> None:
    logistic = row("logistic", 0.048, 25.3, 23.6, 0.0106, 0.00192)
    r2 = row("r2", 0.0552, 29.0, 25.8, 0.0103, 0.00191)
    r4 = row("r4", 0.0634, 30.0, 24.7, 0.0102, 0.00190)
    selected, thresholds = select_shortlist(
        [r2, r4], logistic, config()["selection_rule"]
    )
    assert selected["model_name"] == "r4"
    assert r4["passes_guardrails"] is True
    assert thresholds["minimum_weekly_min_lift"] == pytest.approx(25.8 * 0.95)


def test_weekly_stability_guardrail_can_reject_high_ap_model() -> None:
    logistic = row("logistic", 0.048, 25.3, 23.6, 0.0106, 0.00192)
    stable = row("stable", 0.060, 30.0, 25.0, 0.0102, 0.00190)
    unstable = row("unstable", 0.070, 30.0, 20.0, 0.0102, 0.00190)
    selected, _ = select_shortlist(
        [stable, unstable], logistic, config()["selection_rule"]
    )
    assert selected["model_name"] == "stable"
    assert unstable["guardrail_checks"]["weekly_stability"] is False


def test_issue25_runner_does_not_load_local_data_or_test() -> None:
    source = inspect.getsource(main)
    assert "load_local_split" not in source
    assert '"test"' not in source
