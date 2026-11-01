from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from purchase_propensity.features.contract import FeatureContract


@dataclass(frozen=True)
class ModelInputs:
    """The three objects that must remain separate during modeling."""

    X: pd.DataFrame
    y: pd.Series
    metadata: pd.DataFrame


def validate_downloaded_frame(
    frame: pd.DataFrame,
    contract: FeatureContract,
    *,
    expected_split: str | None = None,
) -> None:
    """Fail fast when the local snapshot violates the feature contract."""

    expected = set(contract.download_columns)
    actual = set(frame.columns)
    missing = expected - actual
    unexpected = actual - expected
    if missing or unexpected:
        raise ValueError(
            f"Local schema mismatch. Missing={sorted(missing)}; "
            f"unexpected={sorted(unexpected)}"
        )

    if frame.empty:
        raise ValueError("The downloaded frame is empty.")

    if frame[list(contract.identifier_columns)].isna().any().any():
        raise ValueError("Identifier columns contain missing values.")

    duplicate_count = int(
        frame.duplicated(list(contract.identifier_columns)).sum()
    )
    if duplicate_count:
        raise ValueError(
            f"Found {duplicate_count} duplicate visitor-cutoff rows."
        )

    target_values = set(frame[contract.target].dropna().unique().tolist())
    if not target_values <= {0, 1, False, True}:
        raise ValueError(f"Target is not binary: {sorted(target_values)}")
    if frame[contract.target].isna().any():
        raise ValueError("Target contains missing values.")

    non_numeric = [
        column
        for column in contract.numeric_features
        if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    if non_numeric:
        raise TypeError(f"Numeric feature columns have invalid dtypes: {non_numeric}")

    split_values = set(frame[contract.split_column].dropna().unique().tolist())
    if expected_split is not None and split_values != {expected_split}:
        raise ValueError(
            f"Expected only split={expected_split!r}; found {sorted(split_values)}"
        )


def split_model_inputs(
    frame: pd.DataFrame,
    contract: FeatureContract,
    *,
    expected_split: str | None = None,
) -> ModelInputs:
    """Separate predictors, target, and row identity before fitting anything."""

    validate_downloaded_frame(
        frame,
        contract,
        expected_split=expected_split,
    )
    X = frame.loc[:, list(contract.model_features)].copy()
    for column in contract.categorical_features:
        X[column] = X[column].astype("string")

    return ModelInputs(
        X=X,
        y=frame.loc[:, contract.target].astype("int8").copy(),
        metadata=frame.loc[
            :, [*contract.identifier_columns, contract.split_column]
        ].copy(),
    )


def build_linear_preprocessor(
    contract: FeatureContract,
    *,
    categorical_min_frequency: int | float | None = None,
) -> ColumnTransformer:
    """Build the fixed preprocessing baseline for linear estimators.

    Fit this object on training rows only. Use transform, never fit, on
    validation and test rows.
    """

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                    missing_values=pd.NA,
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown=(
                        "infrequent_if_exist"
                        if categorical_min_frequency is not None
                        else "ignore"
                    ),
                    min_frequency=categorical_min_frequency,
                    sparse_output=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(contract.numeric_features)),
            (
                "categorical",
                categorical_pipeline,
                list(contract.categorical_features),
            ),
        ],
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=True,
    )


def assert_transformed_matrix(
    matrix: sparse.spmatrix,
    *,
    expected_rows: int,
) -> None:
    """Check properties required before an estimator may consume the matrix."""

    if not sparse.issparse(matrix):
        raise TypeError("Expected a sparse transformed matrix.")
    if matrix.shape[0] != expected_rows:
        raise ValueError(
            f"Row count changed during preprocessing: "
            f"{matrix.shape[0]} != {expected_rows}"
        )
    if matrix.shape[1] < 1:
        raise ValueError("Preprocessing produced zero columns.")
    if not np.isfinite(matrix.data).all():
        raise ValueError("Transformed matrix contains NaN or infinite values.")
