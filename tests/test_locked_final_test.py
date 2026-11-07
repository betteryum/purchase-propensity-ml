from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest
import yaml

from purchase_propensity.evaluation.run_locked_final_test import (
    claim_once,
    degradation,
    main,
)

CONFIG = Path("configs/phase3_final_test.yaml")


def config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_protocol_freezes_exact_model_and_disallows_refit() -> None:
    protocol = config()
    assert (
        protocol["frozen_model"]["source_run_id"] == "85a0150d05bf4961a892b1379bdc88b0"
    )
    assert (
        protocol["frozen_model"]["selection_decision_run_id"]
        == "6975f1898cd94aeaae9b142b3defc623"
    )
    assert (
        protocol["frozen_model"]["evaluation_mode"]
        == "frozen_train_only_artifact_no_refit"
    )
    assert protocol["reporting"]["post_test_tuning_allowed"] is False


def test_one_time_claim_refuses_second_attempt(tmp_path: Path) -> None:
    receipt = tmp_path / "receipt.json"
    claim_once(receipt, {"attempt": 1, "status": "started"})
    assert json.loads(receipt.read_text())["attempt"] == 1
    with pytest.raises(RuntimeError, match="already claimed"):
        claim_once(receipt, {"attempt": 2, "status": "started"})


def test_degradation_is_descriptive_not_a_pass_fail_gate() -> None:
    validation = {
        "average_precision": 0.06,
        "roc_auc": 0.94,
        "log_loss": 0.01,
        "brier_score": 0.002,
        "expected_lift_at_1pct": 30.0,
        "weekly_min_expected_lift_at_1pct": 24.0,
    }
    test = {
        "validation_average_precision": 0.03,
        "validation_roc_auc": 0.90,
        "validation_log_loss": 0.02,
        "validation_brier_score": 0.003,
        "validation_expected_lift_at_1pct": 20.0,
        "weekly_min_expected_lift_at_1pct": 15.0,
    }
    result = degradation(test, validation)
    assert result["average_precision_test_minus_validation"] == pytest.approx(-0.03)
    assert result["log_loss_test_to_validation_ratio"] == pytest.approx(2.0)


def test_runner_never_refits_or_loads_train_validation() -> None:
    source = inspect.getsource(main)
    assert ".fit(" not in source
    assert 'expected_split="test"' in source
    assert 'expected_split="train"' not in source
    assert 'expected_split="validation"' not in source
    assert "mlflow.log_artifact(str(args.receipt)" in source


def test_expected_test_contract_is_frozen() -> None:
    expected = config()["expected_test"]
    assert expected["rows"] == 259007
    assert expected["positives"] == 551
    assert expected["cutoff_count"] == 5
