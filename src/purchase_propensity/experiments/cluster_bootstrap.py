from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

METRIC_NAMES = (
    "average_precision",
    "lift_at_1pct",
    "log_loss",
    "brier_score",
    "weekly_min_lift_at_1pct",
)

DELTA_COLUMNS = {
    "average_precision": "delta_average_precision",
    "lift_at_1pct": "delta_lift_at_1pct",
    "log_loss": "delta_log_loss",
    "brier_score": "delta_brier_score",
    "weekly_min_lift_at_1pct": "delta_weekly_min_lift_at_1pct",
}

FAVORABLE_DIRECTIONS = {
    "average_precision": "positive",
    "lift_at_1pct": "positive",
    "log_loss": "negative",
    "brier_score": "negative",
    "weekly_min_lift_at_1pct": "positive",
}


@dataclass(frozen=True)
class GroupedScorePlan:
    order: np.ndarray
    group_starts: np.ndarray
    sorted_target: np.ndarray


@dataclass(frozen=True)
class CutoffPlan:
    indices: np.ndarray
    r4: GroupedScorePlan
    logistic: GroupedScorePlan


@dataclass(frozen=True)
class BootstrapPlans:
    visitor_codes: np.ndarray
    visitor_ids: np.ndarray
    cluster_row_counts: np.ndarray
    cluster_positive_counts: np.ndarray
    target: np.ndarray
    r4_score: np.ndarray
    logistic_score: np.ndarray
    r4_ap: GroupedScorePlan
    logistic_ap: GroupedScorePlan
    cutoffs: tuple[CutoffPlan, ...]
    r4_log_loss: np.ndarray
    logistic_log_loss: np.ndarray
    r4_brier: np.ndarray
    logistic_brier: np.ndarray


def _require_binary(target: np.ndarray) -> None:
    values = set(np.unique(target).tolist())
    if values - {0, 1}:
        raise ValueError("Bootstrap target must be binary.")


def grouped_score_plan(target: np.ndarray, score: np.ndarray) -> GroupedScorePlan:
    target = np.asarray(target, dtype="int8")
    score = np.asarray(score, dtype="float64")
    if len(target) != len(score) or not len(target):
        raise ValueError("Target and score must be non-empty and aligned.")
    _require_binary(target)
    if not np.isfinite(score).all():
        raise ValueError("Scores must be finite.")
    order = np.argsort(-score, kind="stable")
    sorted_score = score[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_score) != 0) + 1]
    return GroupedScorePlan(
        order=order.astype("int64", copy=False),
        group_starts=starts.astype("int64", copy=False),
        sorted_target=target[order].astype("float64", copy=False),
    )


def weighted_average_precision(
    plan: GroupedScorePlan,
    row_weights: np.ndarray,
) -> float:
    weights = np.asarray(row_weights, dtype="float64")[plan.order]
    group_weight = np.add.reduceat(weights, plan.group_starts)
    group_positive = np.add.reduceat(
        weights * plan.sorted_target,
        plan.group_starts,
    )
    present = group_weight > 0
    group_weight = group_weight[present]
    group_positive = group_positive[present]
    total_positive = float(group_positive.sum())
    if total_positive <= 0:
        raise ValueError("A bootstrap replicate contains no positive labels.")
    cumulative_weight = np.cumsum(group_weight)
    cumulative_positive = np.cumsum(group_positive)
    precision = cumulative_positive / cumulative_weight
    return float(np.sum((group_positive / total_positive) * precision))


def weighted_lift_at_fraction(
    plan: GroupedScorePlan,
    row_weights: np.ndarray,
    *,
    top_fraction: float,
) -> dict[str, float | int]:
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be inside (0, 1].")
    weights = np.asarray(row_weights, dtype="float64")[plan.order]
    group_weight = np.add.reduceat(weights, plan.group_starts)
    group_positive = np.add.reduceat(
        weights * plan.sorted_target,
        plan.group_starts,
    )
    total_rows = int(group_weight.sum())
    total_positive = float(group_positive.sum())
    if total_rows <= 0 or total_positive <= 0:
        raise ValueError("Every cutoff replicate must contain rows and positives.")
    selected = max(1, math.ceil(total_rows * top_fraction))
    cumulative_weight = np.cumsum(group_weight)
    cumulative_positive = np.cumsum(group_positive)
    boundary = int(np.searchsorted(cumulative_weight, selected, side="left"))
    above_rows = 0.0 if boundary == 0 else cumulative_weight[boundary - 1]
    above_positive = 0.0 if boundary == 0 else cumulative_positive[boundary - 1]
    boundary_rows = float(group_weight[boundary])
    boundary_positive = float(group_positive[boundary])
    slots = float(selected - above_rows)
    expected_positive = above_positive + slots * boundary_positive / boundary_rows
    random_expected_positive = selected * total_positive / total_rows
    return {
        "rows": total_rows,
        "positives": int(total_positive),
        "selected_count": selected,
        "tie_aware_expected_true_positives": float(expected_positive),
        "random_baseline_expected_true_positives": float(random_expected_positive),
        "tie_aware_expected_lift": float(expected_positive / random_expected_positive),
    }


def build_bootstrap_plans(predictions: pd.DataFrame) -> BootstrapPlans:
    required = {
        "visitor_id",
        "cutoff_date",
        "target",
        "r4_score",
        "logistic_score",
    }
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Prediction snapshot is missing: {sorted(missing)}")
    if predictions.empty:
        raise ValueError("Prediction snapshot is empty.")
    if predictions.duplicated(["visitor_id", "cutoff_date"]).any():
        raise ValueError("Prediction keys must be unique before resampling.")
    target = predictions["target"].to_numpy(dtype="int8")
    _require_binary(target)
    r4_score = predictions["r4_score"].to_numpy(dtype="float64")
    logistic_score = predictions["logistic_score"].to_numpy(dtype="float64")
    for name, values in {"r4": r4_score, "logistic": logistic_score}.items():
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"{name} probabilities must be finite and bounded.")

    visitor_codes, visitor_ids = pd.factorize(
        predictions["visitor_id"].astype("string"),
        sort=True,
    )
    visitor_codes = visitor_codes.astype("int64", copy=False)
    cluster_count = len(visitor_ids)
    cluster_rows = np.bincount(visitor_codes, minlength=cluster_count).astype("int64")
    cluster_positives = np.bincount(
        visitor_codes,
        weights=target,
        minlength=cluster_count,
    ).astype("int64")

    cutoffs: list[CutoffPlan] = []
    cutoff_values = pd.to_datetime(predictions["cutoff_date"])
    for cutoff in sorted(cutoff_values.unique()):
        indices = np.flatnonzero(cutoff_values == cutoff).astype("int64")
        cutoffs.append(
            CutoffPlan(
                indices=indices,
                r4=grouped_score_plan(target[indices], r4_score[indices]),
                logistic=grouped_score_plan(target[indices], logistic_score[indices]),
            )
        )

    epsilon = np.finfo("float64").eps
    clipped_r4 = np.clip(r4_score, epsilon, 1 - epsilon)
    clipped_logistic = np.clip(logistic_score, epsilon, 1 - epsilon)
    return BootstrapPlans(
        visitor_codes=visitor_codes,
        visitor_ids=np.asarray(visitor_ids.astype("string"), dtype="str"),
        cluster_row_counts=cluster_rows,
        cluster_positive_counts=cluster_positives,
        target=target,
        r4_score=r4_score,
        logistic_score=logistic_score,
        r4_ap=grouped_score_plan(target, r4_score),
        logistic_ap=grouped_score_plan(target, logistic_score),
        cutoffs=tuple(cutoffs),
        r4_log_loss=-(
            target * np.log(clipped_r4) + (1 - target) * np.log1p(-clipped_r4)
        ),
        logistic_log_loss=-(
            target * np.log(clipped_logistic)
            + (1 - target) * np.log1p(-clipped_logistic)
        ),
        r4_brier=np.square(r4_score - target),
        logistic_brier=np.square(logistic_score - target),
    )


def cluster_multiplicities(
    rng: np.random.Generator,
    cluster_count: int,
) -> np.ndarray:
    draws = rng.integers(0, cluster_count, size=cluster_count)
    return np.bincount(draws, minlength=cluster_count).astype("int64")


def multiplicity_sha256(multiplicities: np.ndarray) -> str:
    canonical = np.asarray(multiplicities, dtype="<i8")
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def metrics_from_row_weights(
    plans: BootstrapPlans,
    row_weights: np.ndarray,
    *,
    top_fraction: float = 0.01,
) -> dict[str, dict[str, float]]:
    weights = np.asarray(row_weights, dtype="float64")
    if len(weights) != len(plans.target):
        raise ValueError("Row weights do not align with predictions.")
    total_weight = float(weights.sum())
    if total_weight <= 0:
        raise ValueError("Bootstrap replicate has zero rows.")
    r4_weekly = []
    logistic_weekly = []
    r4_expected = 0.0
    r4_random = 0.0
    logistic_expected = 0.0
    logistic_random = 0.0
    for cutoff in plans.cutoffs:
        cutoff_weights = weights[cutoff.indices]
        r4 = weighted_lift_at_fraction(
            cutoff.r4,
            cutoff_weights,
            top_fraction=top_fraction,
        )
        logistic = weighted_lift_at_fraction(
            cutoff.logistic,
            cutoff_weights,
            top_fraction=top_fraction,
        )
        r4_weekly.append(float(r4["tie_aware_expected_lift"]))
        logistic_weekly.append(float(logistic["tie_aware_expected_lift"]))
        r4_expected += float(r4["tie_aware_expected_true_positives"])
        r4_random += float(r4["random_baseline_expected_true_positives"])
        logistic_expected += float(logistic["tie_aware_expected_true_positives"])
        logistic_random += float(logistic["random_baseline_expected_true_positives"])

    r4 = {
        "average_precision": weighted_average_precision(plans.r4_ap, weights),
        "lift_at_1pct": float(r4_expected / r4_random),
        "log_loss": float(np.dot(weights, plans.r4_log_loss) / total_weight),
        "brier_score": float(np.dot(weights, plans.r4_brier) / total_weight),
        "weekly_min_lift_at_1pct": min(r4_weekly),
    }
    logistic = {
        "average_precision": weighted_average_precision(plans.logistic_ap, weights),
        "lift_at_1pct": float(logistic_expected / logistic_random),
        "log_loss": float(np.dot(weights, plans.logistic_log_loss) / total_weight),
        "brier_score": float(np.dot(weights, plans.logistic_brier) / total_weight),
        "weekly_min_lift_at_1pct": min(logistic_weekly),
    }
    delta = {name: float(r4[name] - logistic[name]) for name in METRIC_NAMES}
    return {"r4": r4, "logistic": logistic, "delta": delta}


def bootstrap_distribution(
    plans: BootstrapPlans,
    *,
    n_resamples: int,
    seed: int,
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive.")
    rng = np.random.default_rng(seed)
    cluster_count = len(plans.visitor_ids)
    rows: list[dict[str, Any]] = []
    for replicate in range(n_resamples):
        multiplicities = cluster_multiplicities(rng, cluster_count)
        row_weights = multiplicities[plans.visitor_codes]
        metrics = metrics_from_row_weights(plans, row_weights)
        rows.append(
            {
                "replicate": replicate,
                "sample_sha256": multiplicity_sha256(multiplicities),
                "sampled_cluster_draws": cluster_count,
                "unique_clusters_selected": int(np.count_nonzero(multiplicities)),
                "expanded_rows": int(np.dot(multiplicities, plans.cluster_row_counts)),
                "expanded_positives": int(
                    np.dot(multiplicities, plans.cluster_positive_counts)
                ),
                "represented_cutoffs": len(plans.cutoffs),
                **{f"r4_{name}": metrics["r4"][name] for name in METRIC_NAMES},
                **{
                    f"logistic_{name}": metrics["logistic"][name]
                    for name in METRIC_NAMES
                },
                **{
                    DELTA_COLUMNS[name]: metrics["delta"][name] for name in METRIC_NAMES
                },
            }
        )
        if progress is not None:
            progress(replicate + 1, n_resamples)
    return pd.DataFrame(rows)


def summarize_distribution(
    distribution: pd.DataFrame,
    observed: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    summaries = []
    for name in METRIC_NAMES:
        column = DELTA_COLUMNS[name]
        values = distribution[column].to_numpy(dtype="float64")
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite bootstrap values for {name}.")
        lower, median, upper = np.quantile(
            values,
            [0.025, 0.5, 0.975],
            method="linear",
        )
        fraction_positive = float(np.mean(values > 0))
        direction = FAVORABLE_DIRECTIONS[name]
        favorable = (
            fraction_positive if direction == "positive" else float(np.mean(values < 0))
        )
        summaries.append(
            {
                "metric": name,
                "delta_definition": "r4_minus_logistic",
                "observed_r4": float(observed["r4"][name]),
                "observed_logistic": float(observed["logistic"][name]),
                "observed_delta": float(observed["delta"][name]),
                "percentile_2_5": float(lower),
                "median": float(median),
                "percentile_97_5": float(upper),
                "fraction_delta_gt_zero": fraction_positive,
                "favorable_direction": direction,
                "favorable_fraction": favorable,
                "exploratory": name == "weekly_min_lift_at_1pct",
                "n_resamples": len(values),
            }
        )
    return summaries
