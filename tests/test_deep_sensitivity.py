from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "phase3_deep_sensitivity.yaml"


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_screening_candidate_set_is_preregistered() -> None:
    candidates = load_config()["candidates"]
    assert {candidate["candidate_id"] for candidate in candidates} == {
        "ft_reference_seed_628",
        "ft_reference_seed_2026",
        "ft_small_regularized_seed_42",
        "resnet_reference_seed_42",
    }


def test_reference_ft_changes_only_seed() -> None:
    candidates = {
        candidate["candidate_id"]: candidate
        for candidate in load_config()["candidates"]
    }
    first = candidates["ft_reference_seed_628"].copy()
    second = candidates["ft_reference_seed_2026"].copy()
    first.pop("candidate_id")
    second.pop("candidate_id")
    assert first.pop("seed") == 628
    assert second.pop("seed") == 2026
    assert first == second


def test_regularized_ft_is_smaller_and_more_regularized() -> None:
    candidates = {
        candidate["candidate_id"]: candidate
        for candidate in load_config()["candidates"]
    }
    reference = candidates["ft_reference_seed_628"]
    challenger = candidates["ft_small_regularized_seed_42"]
    assert (
        challenger["architecture"]["n_blocks"] < reference["architecture"]["n_blocks"]
    )
    assert challenger["architecture"]["d_block"] < reference["architecture"]["d_block"]
    assert (
        challenger["architecture"]["attention_dropout"]
        > reference["architecture"]["attention_dropout"]
    )
    assert (
        challenger["architecture"]["ffn_dropout"]
        > reference["architecture"]["ffn_dropout"]
    )
    assert challenger["weight_decay"] > reference["weight_decay"]


def test_resnet_uses_official_backbone_with_one_hot_categories() -> None:
    candidate = next(
        candidate
        for candidate in load_config()["candidates"]
        if candidate["candidate_id"] == "resnet_reference_seed_42"
    )
    assert candidate["family"] == "tabular_resnet"
    assert candidate["architecture"]["categorical_encoding"] == "one_hot"


def test_budget_and_test_lock_are_explicit() -> None:
    config = load_config()
    assert len(config["candidates"]) == 4
    assert config["screening_gate"]["maximum_followup_candidates"] == 1
    assert config["screening_gate"]["followup_seeds"] == [628, 2026]
    assert config["promotion_rule"]["test_policy"] == "locked"


def test_kaggle_script_never_packages_raw_inputs_as_evidence() -> None:
    script = (
        ROOT / "kaggle" / "deep_sensitivity" / "deep_sensitivity_gpu.py"
    ).read_text(encoding="utf-8")
    assert 'set(manifest["files"]) != {"train", "validation"}' in script
    assert '"test_accessed": False' in script
    assert "make_archive" in script
    assert "EVIDENCE_ROOT" in script


def test_kaggle_config_is_embedded_and_hash_checked() -> None:
    kernel = (
        ROOT / "kaggle" / "deep_sensitivity" / "deep_sensitivity_gpu.py"
    ).read_text(encoding="utf-8")
    preparation = (
        ROOT / "src" / "purchase_propensity" / "gpu" / "prepare_kaggle_sensitivity.py"
    ).read_text(encoding="utf-8")
    assert 'EMBEDDED_CONFIG_JSON = "__ISSUE54_CONFIG_JSON__"' in kernel
    assert 'manifest["experiment_config_sha256"]' in kernel
    assert "CONFIG_PLACEHOLDER" in preparation
    assert "experiment_config_sha256" in preparation
    assert "rendered_kernel" in preparation
