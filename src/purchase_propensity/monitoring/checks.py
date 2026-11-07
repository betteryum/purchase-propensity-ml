from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

REFERENCE_PROTOCOL = "phase4-monitoring-reference-v1"
REPORT_PROTOCOL = "phase4-monitoring-report-v1"
MISSING_TOKEN = "__MISSING__"
OTHER_TOKEN = "__OTHER__"
EPSILON = 1e-12


def _numeric_values(series: pd.Series, name: str) -> np.ndarray:
    if not pd.api.types.is_numeric_dtype(series):
        raise TypeError(f"Numeric feature {name!r} has a nonnumeric dtype.")
    values = series.dropna().to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Numeric feature {name!r} contains infinity.")
    return values


def _numeric_distribution(values: np.ndarray, cut_points: list[float]) -> list[float]:
    if values.size == 0:
        return [0.0] * (len(cut_points) + 1)
    bins = np.searchsorted(np.asarray(cut_points), values, side="right")
    counts = np.bincount(bins, minlength=len(cut_points) + 1)
    return (counts / counts.sum()).astype(float).tolist()


def _categorical_values(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna(MISSING_TOKEN)


def _categorical_distribution(
    values: pd.Series,
    levels: list[str],
) -> list[float]:
    mapped = values.where(values.isin(levels), OTHER_TOKEN)
    categories = [*levels, OTHER_TOKEN]
    proportions = mapped.value_counts(normalize=True)
    return [float(proportions.get(category, 0.0)) for category in categories]


def jensen_shannon_divergence(
    reference: list[float],
    current: list[float],
) -> float:
    """Return base-2 Jensen-Shannon divergence in the interval [0, 1]."""

    left = np.asarray(reference, dtype=float)
    right = np.asarray(current, dtype=float)
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("Distribution shapes must match.")
    if np.any(left < 0) or np.any(right < 0):
        raise ValueError("Distribution probabilities cannot be negative.")
    if left.sum() <= 0 or right.sum() <= 0:
        raise ValueError("Distribution probabilities must have positive mass.")
    left = left / left.sum()
    right = right / right.sum()
    middle = (left + right) / 2.0

    def divergence(values: np.ndarray) -> float:
        mask = values > 0
        return float(np.sum(values[mask] * np.log2(values[mask] / middle[mask])))

    result = 0.5 * divergence(left) + 0.5 * divergence(right)
    return float(np.clip(result, 0.0, 1.0))


def l_infinity_distance(reference: list[float], current: list[float]) -> float:
    left = np.asarray(reference, dtype=float)
    right = np.asarray(current, dtype=float)
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("Distribution shapes must match.")
    return float(np.max(np.abs(left - right)))


def validate_batch_contract(
    inputs: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    raw_features: tuple[str, ...],
    numeric_features: tuple[str, ...],
    categorical_features: tuple[str, ...],
    top_fraction: float,
) -> dict[str, Any]:
    expected_input_columns = {"visitor_id", "cutoff_date", *raw_features}
    actual_input_columns = set(inputs.columns)
    if actual_input_columns != expected_input_columns:
        raise ValueError(
            "Monitoring input schema mismatch. "
            f"Missing={sorted(expected_input_columns - actual_input_columns)}; "
            f"unexpected={sorted(actual_input_columns - expected_input_columns)}"
        )
    forbidden = {"data_split", "future_purchase_14d"} & actual_input_columns
    if forbidden:
        raise ValueError(f"Monitoring input contains labels: {sorted(forbidden)}")
    if inputs.empty:
        raise ValueError("Monitoring input cannot be empty.")
    if inputs[["visitor_id", "cutoff_date"]].isna().any().any():
        raise ValueError("Monitoring input identity contains missing values.")
    if inputs[["visitor_id", "cutoff_date"]].duplicated().any():
        raise ValueError("Monitoring input contains duplicate visitor-cutoffs.")
    for feature in numeric_features:
        _numeric_values(inputs[feature], feature)
    for feature in categorical_features:
        if feature not in inputs:
            raise ValueError(f"Missing categorical feature: {feature}")

    required_prediction_columns = {
        "visitor_id",
        "cutoff_date",
        "purchase_probability",
        "score_rank",
        "score_rank_fraction",
        "selected_top_1pct",
        "model_name",
        "artifact_sha256",
        "batch_id",
    }
    if set(predictions.columns) != required_prediction_columns:
        raise ValueError("Prediction schema differs from the monitoring contract.")
    if len(predictions) != len(inputs):
        raise ValueError("Input and prediction row counts differ.")
    if predictions[["visitor_id", "cutoff_date"]].duplicated().any():
        raise ValueError("Predictions contain duplicate visitor-cutoffs.")

    input_identity = set(
        zip(
            inputs["visitor_id"].astype("string"),
            pd.to_datetime(inputs["cutoff_date"]).dt.date,
            strict=True,
        )
    )
    prediction_identity = set(
        zip(
            predictions["visitor_id"].astype("string"),
            pd.to_datetime(predictions["cutoff_date"]).dt.date,
            strict=True,
        )
    )
    if input_identity != prediction_identity:
        raise ValueError("Input and prediction visitor-cutoff identities differ.")

    scores = predictions["purchase_probability"].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Prediction probabilities must be finite and within [0, 1].")
    expected_rank = np.arange(1, len(predictions) + 1)
    if not np.array_equal(predictions["score_rank"].to_numpy(), expected_rank):
        raise ValueError("Prediction ranks must be consecutive from one.")
    if not predictions["purchase_probability"].is_monotonic_decreasing:
        raise ValueError("Predictions must be sorted by descending probability.")
    expected_selected = math.ceil(len(predictions) * top_fraction)
    actual_selected = int(predictions["selected_top_1pct"].sum())
    if actual_selected != expected_selected:
        raise ValueError(
            f"Selected rows differ from top-fraction contract: "
            f"{actual_selected} != {expected_selected}"
        )
    return {
        "rows": len(inputs),
        "selected_rows": actual_selected,
        "selection_rate": actual_selected / len(inputs),
        "cutoff_dates": sorted(
            {
                value.isoformat()
                for value in pd.to_datetime(inputs["cutoff_date"]).dt.date
            }
        ),
    }


def build_reference_profile(
    inputs: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    numeric_features: tuple[str, ...],
    categorical_features: tuple[str, ...],
    numeric_bins: int,
    categorical_top_n: int,
    identity: dict[str, Any],
) -> dict[str, Any]:
    if numeric_bins < 2:
        raise ValueError("numeric_bins must be at least two.")
    if categorical_top_n < 1:
        raise ValueError("categorical_top_n must be positive.")

    numeric: dict[str, Any] = {}
    quantiles = np.linspace(0.0, 1.0, numeric_bins + 1)[1:-1]
    for feature in numeric_features:
        values = _numeric_values(inputs[feature], feature)
        if values.size == 0:
            raise ValueError(f"Reference numeric feature {feature!r} is all missing.")
        cut_points = np.unique(np.quantile(values, quantiles)).astype(float).tolist()
        numeric[feature] = {
            "missing_rate": float(inputs[feature].isna().mean()),
            "cut_points": cut_points,
            "probabilities": _numeric_distribution(values, cut_points),
        }

    categorical: dict[str, Any] = {}
    for feature in categorical_features:
        values = _categorical_values(inputs[feature])
        levels = (
            values.value_counts().head(categorical_top_n).index.astype(str).tolist()
        )
        categorical[feature] = {
            "missing_rate": float(inputs[feature].isna().mean()),
            "levels": levels,
            "probabilities": _categorical_distribution(values, levels),
        }

    scores = predictions["purchase_probability"].to_numpy(dtype=float)
    score_cuts = np.unique(np.quantile(scores, quantiles)).astype(float).tolist()
    return {
        "protocol_version": REFERENCE_PROTOCOL,
        **identity,
        "rows": len(inputs),
        "numeric_features": numeric,
        "categorical_features": categorical,
        "prediction": {
            "cut_points": score_cuts,
            "probabilities": _numeric_distribution(scores, score_cuts),
            "minimum": float(scores.min()),
            "maximum": float(scores.max()),
            "mean": float(scores.mean()),
        },
    }


def _upper_status(value: float, warning: float, failure: float) -> str:
    if not 0 <= warning <= failure:
        raise ValueError("Upper thresholds must satisfy 0 <= warning <= failure.")
    if value >= failure:
        return "fail"
    if value >= warning:
        return "warning"
    return "pass"


def _ratio_status(value: float, thresholds: dict[str, float]) -> str:
    if value < thresholds["failure_lower"] or value > thresholds["failure_upper"]:
        return "fail"
    if value < thresholds["warning_lower"] or value > thresholds["warning_upper"]:
        return "warning"
    return "pass"


def evaluate_monitoring_batch(
    reference: dict[str, Any],
    inputs: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    numeric_features: tuple[str, ...],
    categorical_features: tuple[str, ...],
    thresholds: dict[str, Any],
    identity: dict[str, Any],
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    row_ratio = len(inputs) / int(reference["rows"])
    checks.append(
        {
            "name": "batch_row_count_ratio",
            "kind": "operational",
            "value": row_ratio,
            "status": _ratio_status(row_ratio, thresholds["row_count_ratio"]),
        }
    )

    for feature in numeric_features:
        current_missing = float(inputs[feature].isna().mean())
        baseline = reference["numeric_features"][feature]
        missing_increase = max(0.0, current_missing - baseline["missing_rate"])
        missing_threshold = thresholds["missing_rate_increase"]
        checks.append(
            {
                "name": f"{feature}.missing_rate_increase",
                "kind": "data_quality",
                "value": missing_increase,
                "status": _upper_status(
                    missing_increase,
                    missing_threshold["warning"],
                    missing_threshold["failure"],
                ),
            }
        )
        distribution = _numeric_distribution(
            _numeric_values(inputs[feature], feature),
            baseline["cut_points"],
        )
        drift = jensen_shannon_divergence(baseline["probabilities"], distribution)
        drift_threshold = thresholds["numeric_js_divergence"]
        checks.append(
            {
                "name": f"{feature}.js_divergence",
                "kind": "feature_drift",
                "value": drift,
                "status": _upper_status(
                    drift,
                    drift_threshold["warning"],
                    drift_threshold["failure"],
                ),
            }
        )

    for feature in categorical_features:
        current_missing = float(inputs[feature].isna().mean())
        baseline = reference["categorical_features"][feature]
        missing_increase = max(0.0, current_missing - baseline["missing_rate"])
        missing_threshold = thresholds["missing_rate_increase"]
        checks.append(
            {
                "name": f"{feature}.missing_rate_increase",
                "kind": "data_quality",
                "value": missing_increase,
                "status": _upper_status(
                    missing_increase,
                    missing_threshold["warning"],
                    missing_threshold["failure"],
                ),
            }
        )
        distribution = _categorical_distribution(
            _categorical_values(inputs[feature]), baseline["levels"]
        )
        drift = l_infinity_distance(baseline["probabilities"], distribution)
        drift_threshold = thresholds["categorical_l_infinity"]
        checks.append(
            {
                "name": f"{feature}.l_infinity",
                "kind": "feature_drift",
                "value": drift,
                "status": _upper_status(
                    drift,
                    drift_threshold["warning"],
                    drift_threshold["failure"],
                ),
            }
        )

    scores = predictions["purchase_probability"].to_numpy(dtype=float)
    score_distribution = _numeric_distribution(
        scores, reference["prediction"]["cut_points"]
    )
    score_drift = jensen_shannon_divergence(
        reference["prediction"]["probabilities"], score_distribution
    )
    score_threshold = thresholds["prediction_js_divergence"]
    checks.append(
        {
            "name": "purchase_probability.js_divergence",
            "kind": "model_output_drift",
            "value": score_drift,
            "status": _upper_status(
                score_drift,
                score_threshold["warning"],
                score_threshold["failure"],
            ),
        }
    )

    counts = {
        status: sum(check["status"] == status for check in checks)
        for status in ("pass", "warning", "fail")
    }
    overall = "fail" if counts["fail"] else "warning" if counts["warning"] else "pass"
    return {
        "protocol_version": REPORT_PROTOCOL,
        **identity,
        "status": overall,
        "check_counts": counts,
        "checks": checks,
        "current": {
            "rows": len(inputs),
            "selected_rows": int(predictions["selected_top_1pct"].sum()),
            "probability_minimum": float(scores.min()),
            "probability_maximum": float(scores.max()),
            "probability_mean": float(scores.mean()),
            "unique_probability_count": int(np.unique(scores).size),
        },
        "delayed_performance": {
            "status": "pending_labels",
            "evaluation_performed": False,
        },
        "labels_included": False,
        "test_accessed": False,
        "evaluation_claim": False,
    }
