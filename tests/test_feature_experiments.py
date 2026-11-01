from __future__ import annotations

import pandas as pd

from purchase_propensity.experiments.feature_quality import (
    feature_quality_table,
    time_on_site_audit,
)
from purchase_propensity.experiments.run_feature_experiments import (
    contract_without,
    experiment_specs,
    validate_feature_groups,
)
from purchase_propensity.features.contract import FeatureContract


def contract() -> FeatureContract:
    return FeatureContract(
        version="test-v1",
        source={"project": "p", "dataset": "d", "table": "t", "expected_columns": 10},
        target="target",
        split_column="split",
        identifier_columns=("visitor_id", "cutoff_date"),
        numeric_features=(
            "constant",
            "time_on_site_seconds_30d",
            "hits_30d",
            "pageviews_30d",
            "sessions_30d",
        ),
        categorical_features=("country",),
        audit_columns=(),
        forbidden_model_columns=("visitor_id", "cutoff_date", "target", "split"),
        allowed_download_splits=("train", "validation"),
        locked_splits=("test",),
        expected_split_rows={"train": 4, "validation": 2},
        expected_split_positives={"train": 1, "validation": 1},
    )


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "constant": [1, 1, 1, 1],
            "time_on_site_seconds_30d": [0, 10, 20, 100],
            "hits_30d": [1, 2, 3, 4],
            "pageviews_30d": [1, 2, 2, 3],
            "sessions_30d": [1, 1, 2, 2],
            "country": ["A", "A", "B", "C"],
            "target": [0, 0, 0, 1],
        }
    )


def test_quality_audit_detects_constant_and_rare_levels() -> None:
    result = feature_quality_table(frame(), contract(), rare_threshold=2)
    constant = result.set_index("feature").loc["constant"]
    country = result.set_index("feature").loc["country"]
    assert bool(constant["is_zero_variance"])
    assert country["rare_level_count"] == 2
    assert country["rows_in_rare_levels"] == 2


def test_time_audit_preserves_measurement_caveat() -> None:
    result = time_on_site_audit(frame(), "target")
    assert result["all_train"]["zero_count"] == 1
    assert "IFNULL" in result["known_provenance_caveat"]
    assert result["positive_class"]["maximum"] == 100.0


def test_contract_without_drops_feature_from_correct_group() -> None:
    variant = contract_without(contract(), ["constant", "country"])
    assert "constant" not in variant.numeric_features
    assert "country" not in variant.categorical_features


def test_feature_groups_must_be_exact_partition() -> None:
    groups = {
        "numeric": list(contract().numeric_features),
        "categorical": list(contract().categorical_features),
    }
    validate_feature_groups(contract(), groups)


def test_specs_keep_zero_variance_drop_in_every_variant() -> None:
    config = {
        "rare_category_min_frequency": 500,
        "feature_groups": {"activity": ["hits_30d"]},
    }
    specs = experiment_specs(
        stage="all", zero_variance=["constant"], config=config
    )
    assert specs
    assert all("constant" in spec.dropped_features for spec in specs)
    rare = next(spec for spec in specs if spec.family == "rare_category")
    assert rare.categorical_min_frequency == 500
