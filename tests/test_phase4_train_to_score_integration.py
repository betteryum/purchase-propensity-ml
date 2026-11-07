from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from purchase_propensity.deployment.artifact import (
    ARTIFACT_FORMAT,
    file_sha256,
    load_unified_artifact,
)
from purchase_propensity.deployment.package_model import atomic_joblib_dump
from purchase_propensity.features.contract import FeatureContract, load_feature_contract
from purchase_propensity.features.preprocessing import (
    build_linear_preprocessor,
    split_model_inputs,
)
from purchase_propensity.scoring.score_batch import (
    atomic_parquet_write,
    build_batch_id,
    build_ranked_predictions,
    validate_scoring_input,
)
from purchase_propensity.training.train import build_classifier, modeling_contract


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "lgbm_r4_stochastic_regularized"
CUTOFF_DATE = "2017-05-15"


def synthetic_training_frame(
    rows: int = 48,
) -> tuple[pd.DataFrame, FeatureContract]:
    """Create deterministic contract-shaped rows without production data."""

    contract = modeling_contract(
        load_feature_contract(ROOT / "configs" / "feature_contract.yaml"),
        ["distinct_device_categories_30d"],
    )
    index = np.arange(rows)
    frame: dict[str, object] = {
        "visitor_id": [f"synthetic-{value:03d}" for value in index],
        "cutoff_date": pd.to_datetime([CUTOFF_DATE] * rows),
        "data_split": ["train"] * rows,
        "future_purchase_14d": (index % 7 == 0).astype("int8"),
    }
    for offset, feature in enumerate(contract.numeric_features, start=1):
        frame[feature] = ((index * offset) % (11 + offset)).astype(float)
    for offset, feature in enumerate(contract.categorical_features):
        values = np.array(["alpha", "beta", "gamma"], dtype=object)
        frame[feature] = values[(index + offset) % len(values)]
    return pd.DataFrame(frame), contract


def tiny_lightgbm_parameters() -> dict[str, object]:
    """Keep the production model family while making CI execution inexpensive."""

    return {
        "family": "lightgbm",
        "objective": "binary",
        "boosting_type": "gbdt",
        "metric": "average_precision",
        "n_estimators": 12,
        "learning_rate": 0.1,
        "num_leaves": 7,
        "max_depth": -1,
        "min_child_samples": 2,
        "min_child_weight": 0.001,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
        "subsample": 1.0,
        "subsample_freq": 0,
        "colsample_bytree": 1.0,
        "scale_pos_weight": 1.0,
        "random_state": 42,
        "deterministic": True,
        "force_col_wise": True,
    }


def test_synthetic_train_package_reload_score_and_persist(tmp_path: Path) -> None:
    """Exercise the real Phase 4 boundary from model inputs to scored output."""

    frame, contract = synthetic_training_frame()
    inputs = split_model_inputs(frame, contract, expected_split="train")
    pipeline = Pipeline(
        [
            (
                "preprocessor",
                build_linear_preprocessor(
                    contract,
                    categorical_min_frequency=2,
                ),
            ),
            (
                "classifier",
                build_classifier(
                    tiny_lightgbm_parameters(),
                    n_jobs=1,
                    verbosity=-1,
                ),
            ),
        ]
    ).fit(inputs.X, inputs.y)

    payload = {
        "format_version": ARTIFACT_FORMAT,
        "metadata": {
            "model_name": MODEL_NAME,
            "contract_version": contract.version,
            "raw_features": list(contract.model_features),
            "numeric_features": list(contract.numeric_features),
            "categorical_features": list(contract.categorical_features),
            "source_model_sha256": "0" * 64,
            "source_training_run_id": "synthetic-integration-run",
            "package_versions": {"scope": "synthetic-integration"},
            "test_accessed": False,
        },
        "pipeline": pipeline,
    }
    artifact_path = tmp_path / "unified_model.joblib"
    atomic_joblib_dump(payload, artifact_path)
    artifact_sha256 = file_sha256(artifact_path)
    artifact = load_unified_artifact(
        artifact_path,
        expected_sha256=artifact_sha256,
    )

    scoring_frame = frame.loc[
        :15,
        ["visitor_id", "cutoff_date", *contract.model_features],
    ].copy()
    scoring_path = tmp_path / "scoring_input.parquet"
    scoring_frame.to_parquet(scoring_path, index=False)
    reloaded_input = pd.read_parquet(scoring_path)
    prepared = validate_scoring_input(
        reloaded_input,
        artifact,
        {
            "input_contract": {
                "identifier_column": "visitor_id",
                "cutoff_column": "cutoff_date",
                "forbidden_columns": ["future_purchase_14d", "data_split"],
            }
        },
        expected_cutoff=CUTOFF_DATE,
    )

    direct_probabilities = pipeline.predict_proba(inputs.X.iloc[:16])[:, 1]
    artifact_probabilities = artifact.predict_proba(prepared)
    np.testing.assert_allclose(
        artifact_probabilities,
        direct_probabilities,
        rtol=0.0,
        atol=0.0,
    )

    batch_id = build_batch_id(
        input_sha256=file_sha256(scoring_path),
        artifact_sha256=artifact_sha256,
        cutoff_date=CUTOFF_DATE,
    )
    predictions = build_ranked_predictions(
        prepared,
        artifact_probabilities,
        model_name=MODEL_NAME,
        artifact_sha256=artifact_sha256,
        batch_id=batch_id,
        top_fraction=0.01,
    )
    output_path = tmp_path / "predictions.parquet"
    atomic_parquet_write(predictions, output_path)
    output = pd.read_parquet(output_path)

    assert len(output) == len(scoring_frame)
    assert output[["visitor_id", "cutoff_date"]].drop_duplicates().shape[0] == len(
        output
    )
    assert output["score_rank"].tolist() == list(range(1, len(output) + 1))
    assert output["purchase_probability"].between(0.0, 1.0).all()
    assert output["purchase_probability"].is_monotonic_decreasing
    assert int(output["selected_top_1pct"].sum()) == math.ceil(len(output) * 0.01)
    assert set(output["model_name"]) == {MODEL_NAME}
    assert set(output["artifact_sha256"]) == {artifact_sha256}
    assert set(output["batch_id"]) == {batch_id}
    assert "future_purchase_14d" not in output
    assert "data_split" not in output
