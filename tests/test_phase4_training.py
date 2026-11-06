from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

pytest.importorskip("lightgbm")

from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.training.config import load_phase4_training_config
from purchase_propensity.training.train import build_classifier, modeling_contract
from purchase_propensity.training.validate import validate_receipt_payload

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "phase4_training.yaml"


def load_raw() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def write_config(tmp_path: Path, raw: dict) -> Path:
    path = tmp_path / "training.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def test_frozen_training_configuration_is_valid() -> None:
    config = load_phase4_training_config(CONFIG, repository_root=ROOT)
    assert config.fit_splits == ("train", "validation")
    assert config.raw["data"]["expected_rows"] == 2_421_644
    assert config.raw["data"]["expected_positives"] == 4_038
    assert config.raw["evaluation_claim"] is False
    assert config.raw["test_accessed"] is False


def test_locked_test_split_is_rejected(tmp_path: Path) -> None:
    raw = deepcopy(load_raw())
    raw["data"]["fit_splits"] = ["train", "validation", "test"]
    path = write_config(tmp_path, raw)
    with pytest.raises(ValueError, match=r"exactly train \+ validation"):
        load_phase4_training_config(path, repository_root=ROOT)


def test_frozen_r4_parameters_cannot_drift(tmp_path: Path) -> None:
    raw = deepcopy(load_raw())
    raw["model"]["n_estimators"] = 200
    path = write_config(tmp_path, raw)
    with pytest.raises(ValueError, match="n_estimators"):
        load_phase4_training_config(path, repository_root=ROOT)


def test_absolute_output_path_is_rejected(tmp_path: Path) -> None:
    raw = deepcopy(load_raw())
    raw["outputs"]["model_path"] = "/tmp/model.joblib"
    path = write_config(tmp_path, raw)
    with pytest.raises(ValueError, match="repository-relative"):
        load_phase4_training_config(path, repository_root=ROOT)


def test_selected_representation_is_frozen() -> None:
    config = load_phase4_training_config(CONFIG, repository_root=ROOT)
    contract = load_feature_contract(ROOT / "configs" / "feature_contract.yaml")
    model_contract = modeling_contract(
        contract,
        config.raw["representation"]["drop_features"],
    )
    assert "distinct_device_categories_30d" not in model_contract.model_features
    assert len(model_contract.model_features) == 24


def test_classifier_matches_selected_r4() -> None:
    config = load_phase4_training_config(CONFIG, repository_root=ROOT)
    classifier = build_classifier(
        config.model_parameters,
        n_jobs=1,
        verbosity=-1,
    )
    assert classifier.n_estimators == 168
    assert classifier.random_state == 42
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


def test_config_fingerprint_is_deterministic() -> None:
    left = load_phase4_training_config(CONFIG, repository_root=ROOT)
    right = load_phase4_training_config(CONFIG, repository_root=ROOT)
    assert left.fingerprint == right.fingerprint
    assert len(left.fingerprint) == 64


def test_receipt_validator_rejects_evaluation_claim(tmp_path: Path) -> None:
    from purchase_propensity.tracking.mlflow_utils import file_sha256

    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"model-bytes")
    config = load_phase4_training_config(CONFIG, repository_root=ROOT)
    receipt = {
        "issue": 27,
        "protocol_version": "phase4-training-v1",
        "purpose": "deployment_candidate",
        "model_name": "lgbm_r4_stochastic_regularized",
        "source_run_id": "85a0150d05bf4961a892b1379bdc88b0",
        "fit_splits": ["train", "validation"],
        "fit_rows": 2_421_644,
        "fit_positives": 4_038,
        "raw_feature_count": 24,
        "transformed_feature_count": 182,
        "test_accessed": False,
        "evaluation_claim": True,
        "config_fingerprint": config.fingerprint,
        "git": {"git.dirty": "false"},
        "phase4_run_id": "run-1",
        "model_sha256": file_sha256(model_path),
    }
    with pytest.raises(ValueError, match="evaluation_claim"):
        validate_receipt_payload(
            receipt,
            config_fingerprint=config.fingerprint,
            model_path=model_path,
        )
