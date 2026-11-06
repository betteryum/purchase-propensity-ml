from __future__ import annotations

from copy import deepcopy

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from purchase_propensity.deployment.artifact import (
    ARTIFACT_FORMAT,
    file_sha256,
    load_unified_artifact,
    validate_payload,
)


RAW_FEATURES = ["amount", "country"]


def fitted_payload() -> dict:
    frame = pd.DataFrame(
        {
            "amount": [0.0, 1.0, 2.0, 3.0],
            "country": pd.Series(["US", "CA", "US", "GB"], dtype="string"),
        }
    )
    target = np.array([0, 0, 1, 1])
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                ["amount"],
            ),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="most_frequent",
                                missing_values=pd.NA,
                            ),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore"),
                        ),
                    ]
                ),
                ["country"],
            ),
        ]
    )
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression()),
        ]
    ).fit(frame, target)
    return {
        "format_version": ARTIFACT_FORMAT,
        "metadata": {
            "model_name": "test-model",
            "contract_version": "test-v1",
            "raw_features": RAW_FEATURES,
            "numeric_features": ["amount"],
            "categorical_features": ["country"],
            "source_model_sha256": "a" * 64,
            "source_training_run_id": "run-1",
            "package_versions": {},
            "test_accessed": False,
        },
        "pipeline": pipeline,
    }


def test_load_roundtrip_and_predict(tmp_path) -> None:
    path = tmp_path / "artifact.joblib"
    joblib.dump(fitted_payload(), path)
    artifact = load_unified_artifact(path, expected_sha256=file_sha256(path))
    frame = pd.DataFrame(
        {
            "visitor_id": ["a", "b"],
            "country": ["US", "UNSEEN"],
            "amount": [1.5, 4.0],
        }
    )
    probabilities = artifact.predict_proba(frame)
    assert probabilities.shape == (2,)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all()
    assert artifact.raw_features == ("amount", "country")


def test_loader_refuses_hash_mismatch_before_deserialization(tmp_path) -> None:
    path = tmp_path / "artifact.joblib"
    joblib.dump(fitted_payload(), path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_unified_artifact(path, expected_sha256="0" * 64)


def test_predict_refuses_missing_required_feature(tmp_path) -> None:
    path = tmp_path / "artifact.joblib"
    joblib.dump(fitted_payload(), path)
    artifact = load_unified_artifact(path, expected_sha256=file_sha256(path))
    with pytest.raises(ValueError, match="missing required features"):
        artifact.predict_proba(pd.DataFrame({"amount": [1.0]}))


def test_predict_refuses_empty_frame(tmp_path) -> None:
    path = tmp_path / "artifact.joblib"
    joblib.dump(fitted_payload(), path)
    artifact = load_unified_artifact(path, expected_sha256=file_sha256(path))
    with pytest.raises(ValueError, match="cannot be empty"):
        artifact.predict_proba(pd.DataFrame(columns=RAW_FEATURES))


def test_payload_refuses_wrong_pipeline_step_order() -> None:
    payload = fitted_payload()
    payload["pipeline"] = Pipeline(
        [("classifier", LogisticRegression().fit([[0], [1]], [0, 1]))]
    )
    with pytest.raises(ValueError, match="Pipeline steps must be exactly"):
        validate_payload(payload)


def test_payload_refuses_test_access() -> None:
    payload = deepcopy(fitted_payload())
    payload["metadata"]["test_accessed"] = True
    with pytest.raises(ValueError, match="accessed test"):
        validate_payload(payload)


def test_payload_refuses_feature_order_mismatch() -> None:
    payload = deepcopy(fitted_payload())
    payload["metadata"]["raw_features"] = ["country", "amount"]
    with pytest.raises(ValueError, match="Raw feature order"):
        validate_payload(payload)
