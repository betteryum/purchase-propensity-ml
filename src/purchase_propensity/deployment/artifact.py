from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


ARTIFACT_FORMAT = "phase4-unified-artifact-v1"
REQUIRED_PIPELINE_STEPS = ("preprocessor", "classifier")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_fitted_pipeline(pipeline: Any) -> Pipeline:
    if not isinstance(pipeline, Pipeline):
        raise TypeError("The unified artifact must contain an sklearn Pipeline.")
    if tuple(pipeline.named_steps) != REQUIRED_PIPELINE_STEPS:
        raise ValueError(
            "Pipeline steps must be exactly "
            f"{REQUIRED_PIPELINE_STEPS}; found {tuple(pipeline.named_steps)}."
        )
    if not hasattr(pipeline, "predict_proba"):
        raise TypeError("The fitted pipeline must implement predict_proba.")
    check_is_fitted(pipeline.named_steps["preprocessor"])
    check_is_fitted(pipeline.named_steps["classifier"])
    return pipeline


def validate_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise TypeError("Unified artifact payload must be a dictionary.")
    required = {"format_version", "metadata", "pipeline"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"Unified artifact is missing keys: {sorted(missing)}")
    if payload["format_version"] != ARTIFACT_FORMAT:
        raise ValueError(
            "Unsupported unified artifact format: "
            f"{payload['format_version']!r}."
        )
    metadata = payload["metadata"]
    if not isinstance(metadata, dict):
        raise TypeError("Unified artifact metadata must be a dictionary.")
    required_metadata = {
        "model_name",
        "contract_version",
        "raw_features",
        "numeric_features",
        "categorical_features",
        "source_model_sha256",
        "source_training_run_id",
        "package_versions",
        "test_accessed",
    }
    missing_metadata = required_metadata - set(metadata)
    if missing_metadata:
        raise ValueError(
            "Unified artifact metadata is missing fields: "
            f"{sorted(missing_metadata)}"
        )
    raw_features = tuple(metadata["raw_features"])
    numeric_features = tuple(metadata["numeric_features"])
    categorical_features = tuple(metadata["categorical_features"])
    if not raw_features:
        raise ValueError("Unified artifact contains no raw features.")
    if len(raw_features) != len(set(raw_features)):
        raise ValueError("Unified artifact raw features contain duplicates.")
    if raw_features != numeric_features + categorical_features:
        raise ValueError(
            "Raw feature order must equal numeric features followed by "
            "categorical features."
        )
    if metadata["test_accessed"] is not False:
        raise ValueError("Refusing an artifact whose packaging accessed test.")
    validate_fitted_pipeline(payload["pipeline"])
    return payload


@dataclass(frozen=True)
class UnifiedModelArtifact:
    """Validated deployment interface over one fitted preprocessing/model file."""

    payload: Mapping[str, Any]
    artifact_sha256: str

    @property
    def metadata(self) -> Mapping[str, Any]:
        return self.payload["metadata"]

    @property
    def pipeline(self) -> Pipeline:
        return self.payload["pipeline"]

    @property
    def raw_features(self) -> tuple[str, ...]:
        return tuple(self.metadata["raw_features"])

    @property
    def categorical_features(self) -> tuple[str, ...]:
        return tuple(self.metadata["categorical_features"])

    def prepare_inputs(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Model input must be a pandas DataFrame.")
        if frame.empty:
            raise ValueError("Model input cannot be empty.")
        missing = set(self.raw_features) - set(frame.columns)
        if missing:
            raise ValueError(
                f"Model input is missing required features: {sorted(missing)}"
            )
        prepared = frame.loc[:, list(self.raw_features)].copy()
        for column in self.categorical_features:
            prepared[column] = prepared[column].astype("string")
        return prepared

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        prepared = self.prepare_inputs(frame)
        probabilities = np.asarray(self.pipeline.predict_proba(prepared))
        if probabilities.shape != (len(prepared), 2):
            raise ValueError(
                "Binary classifier returned an unexpected probability shape: "
                f"{probabilities.shape}."
            )
        positive = probabilities[:, 1].astype(float, copy=False)
        if not np.isfinite(positive).all():
            raise ValueError("Predicted probabilities contain NaN or infinity.")
        if ((positive < 0.0) | (positive > 1.0)).any():
            raise ValueError("Predicted probabilities fall outside [0, 1].")
        return positive


def load_unified_artifact(
    path: str | Path,
    *,
    expected_sha256: str,
) -> UnifiedModelArtifact:
    """Load a trusted local artifact only after its external hash matches."""

    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise FileNotFoundError(artifact_path)
    actual_sha256 = file_sha256(artifact_path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "Artifact SHA-256 mismatch; refusing to deserialize the file. "
            f"expected={expected_sha256}, actual={actual_sha256}"
        )
    payload = validate_payload(joblib.load(artifact_path))
    return UnifiedModelArtifact(
        payload=payload,
        artifact_sha256=actual_sha256,
    )
