from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from purchase_propensity.features.preprocessing import ModelInputs


@dataclass(frozen=True)
class TemporalCalibrationSplit:
    fit_indices: np.ndarray
    purge_indices: np.ndarray
    calibration_indices: np.ndarray
    fit_cutoffs: tuple[str, ...]
    purge_cutoffs: tuple[str, ...]
    calibration_cutoffs: tuple[str, ...]


def temporal_calibration_split(
    metadata: pd.DataFrame,
    *,
    calibration_cutoffs: int,
    purge_cutoffs: int,
) -> TemporalCalibrationSplit:
    dates = pd.to_datetime(metadata["cutoff_date"]).dt.normalize()
    unique = tuple(sorted(pd.Timestamp(value) for value in dates.unique()))
    required = calibration_cutoffs + purge_cutoffs + 1
    if len(unique) < required:
        raise ValueError(f"Need at least {required} cutoffs for calibration.")
    calibration_dates = unique[-calibration_cutoffs:]
    purge_dates = (
        unique[-(calibration_cutoffs + purge_cutoffs) : -calibration_cutoffs]
        if purge_cutoffs
        else ()
    )
    fit_dates = unique[: -(calibration_cutoffs + purge_cutoffs)]
    fit = dates.isin(fit_dates).to_numpy()
    purge = dates.isin(purge_dates).to_numpy()
    calibration = dates.isin(calibration_dates).to_numpy()
    if (fit & purge).any() or (fit & calibration).any() or (purge & calibration).any():
        raise ValueError("Temporal calibration partitions overlap.")
    if not fit.any() or not calibration.any():
        raise ValueError("Temporal fit or calibration partition is empty.")

    def labels(values: tuple[pd.Timestamp, ...]) -> tuple[str, ...]:
        return tuple(value.date().isoformat() for value in values)

    return TemporalCalibrationSplit(
        fit_indices=np.flatnonzero(fit),
        purge_indices=np.flatnonzero(purge),
        calibration_indices=np.flatnonzero(calibration),
        fit_cutoffs=labels(fit_dates),
        purge_cutoffs=labels(purge_dates),
        calibration_cutoffs=labels(calibration_dates),
    )


def subset_inputs(inputs: ModelInputs, indices: np.ndarray) -> ModelInputs:
    return ModelInputs(
        X=inputs.X.iloc[indices].reset_index(drop=True),
        y=inputs.y.iloc[indices].reset_index(drop=True),
        metadata=inputs.metadata.iloc[indices].reset_index(drop=True),
    )


def lightgbm_margin(pipeline: object, X: pd.DataFrame) -> np.ndarray:
    transformed = pipeline.named_steps["preprocessor"].transform(X)
    margin = pipeline.named_steps["classifier"].predict(
        transformed, raw_score=True
    )
    return np.asarray(margin, dtype="float64")


@dataclass
class SigmoidCalibrator:
    model: LogisticRegression | None = None

    def fit(self, margin: np.ndarray, y: pd.Series | np.ndarray) -> "SigmoidCalibrator":
        self.model = LogisticRegression(
            solver="lbfgs",
            C=np.inf,
            max_iter=1000,
            random_state=628,
        )
        self.model.fit(np.asarray(margin).reshape(-1, 1), np.asarray(y))
        return self

    def predict(self, margin: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError("Sigmoid calibrator is not fitted.")
        return self.model.predict_proba(np.asarray(margin).reshape(-1, 1))[:, 1]


@dataclass
class IsotonicCalibrator:
    model: IsotonicRegression | None = None

    def fit(
        self, probability: np.ndarray, y: pd.Series | np.ndarray
    ) -> "IsotonicCalibrator":
        self.model = IsotonicRegression(
            y_min=0.0,
            y_max=1.0,
            out_of_bounds="clip",
        )
        self.model.fit(np.asarray(probability), np.asarray(y))
        return self

    def predict(self, probability: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError("Isotonic calibrator is not fitted.")
        return np.asarray(self.model.predict(np.asarray(probability)), dtype="float64")


def reliability_table(
    y_true: pd.Series | np.ndarray,
    probability: np.ndarray,
    *,
    bins: int,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "target": np.asarray(y_true, dtype="int8"),
            "probability": np.asarray(probability, dtype="float64"),
        }
    )
    if frame.empty or not np.isfinite(frame["probability"]).all():
        raise ValueError("Reliability inputs must be nonempty and finite.")
    frame["bin"] = pd.qcut(
        frame["probability"], q=bins, labels=False, duplicates="drop"
    )
    grouped = (
        frame.groupby("bin", observed=True)
        .agg(
            rows=("target", "size"),
            positives=("target", "sum"),
            mean_predicted_probability=("probability", "mean"),
            observed_event_rate=("target", "mean"),
            min_probability=("probability", "min"),
            max_probability=("probability", "max"),
        )
        .reset_index()
    )
    grouped["absolute_calibration_error"] = (
        grouped["mean_predicted_probability"] - grouped["observed_event_rate"]
    ).abs()
    return grouped


def calibration_diagnostics(table: pd.DataFrame) -> dict[str, float]:
    total = float(table["rows"].sum())
    return {
        "expected_calibration_error": float(
            (table["rows"] * table["absolute_calibration_error"]).sum() / total
        ),
        "maximum_calibration_error": float(
            table["absolute_calibration_error"].max()
        ),
    }

