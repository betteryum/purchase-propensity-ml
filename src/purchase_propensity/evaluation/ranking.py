from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd


DEFAULT_TOP_FRACTIONS = (0.001, 0.005, 0.01, 0.05, 0.10)


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0 else float(numerator / denominator)


def _stable_tie_breaker(visitor_ids: pd.Series) -> np.ndarray:
    return pd.util.hash_pandas_object(
        visitor_ids.astype("string"), index=False
    ).to_numpy(dtype="uint64")


def evaluate_cutoff_at_fraction(
    frame: pd.DataFrame,
    *,
    top_fraction: float,
) -> dict[str, Any]:
    """Evaluate one weekly ranking at one capacity fraction."""

    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be inside (0, 1].")
    required = {"visitor_id", "cutoff_date", "target", "score"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Ranking frame is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Cannot rank an empty cutoff group.")
    if frame["visitor_id"].duplicated().any():
        raise ValueError("Visitor IDs must be unique within each cutoff.")

    work = frame.copy()
    work["tie_breaker"] = _stable_tie_breaker(work["visitor_id"])
    work = work.sort_values(
        ["score", "tie_breaker"],
        ascending=[False, True],
        kind="mergesort",
        ignore_index=True,
    )
    rows = len(work)
    selected_count = max(1, math.ceil(rows * top_fraction))
    selected = work.iloc[:selected_count]
    positives = int(work["target"].sum())
    deterministic_tp = int(selected["target"].sum())
    prevalence = positives / rows

    boundary_score = float(work.iloc[selected_count - 1]["score"])
    above = work[work["score"] > boundary_score]
    tied = work[work["score"] == boundary_score]
    slots_from_tie = selected_count - len(above)
    expected_tp = float(
        above["target"].sum() + slots_from_tie * tied["target"].mean()
    )

    deterministic_precision = deterministic_tp / selected_count
    expected_precision = expected_tp / selected_count
    return {
        "cutoff_date": pd.Timestamp(work["cutoff_date"].iloc[0])
        .date()
        .isoformat(),
        "rows": int(rows),
        "positives": positives,
        "prevalence": float(prevalence),
        "top_fraction": float(top_fraction),
        "top_percent": float(top_fraction * 100),
        "selected_count": int(selected_count),
        "boundary_score": boundary_score,
        "boundary_tie_count": int(len(tied)),
        "selected_from_boundary_tie": int(slots_from_tie),
        "deterministic_true_positives": deterministic_tp,
        "deterministic_precision": float(deterministic_precision),
        "deterministic_recall": _safe_ratio(deterministic_tp, positives),
        "deterministic_lift": _safe_ratio(
            deterministic_precision, prevalence
        ),
        "tie_aware_expected_true_positives": expected_tp,
        "tie_aware_expected_precision": expected_precision,
        "tie_aware_expected_recall": _safe_ratio(expected_tp, positives),
        "tie_aware_expected_lift": _safe_ratio(expected_precision, prevalence),
    }


def evaluate_ranking_scores(
    metadata: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    y_score: np.ndarray,
    *,
    top_fractions: Iterable[float] = DEFAULT_TOP_FRACTIONS,
) -> dict[str, Any]:
    """Rank independently within each cutoff, then aggregate."""

    target = pd.Series(y_true, copy=False).astype("int8").reset_index(drop=True)
    scores = np.asarray(y_score, dtype="float64")
    aligned_metadata = metadata.reset_index(drop=True)
    missing = {"visitor_id", "cutoff_date"} - set(aligned_metadata.columns)
    if missing:
        raise ValueError(f"Missing ranking metadata: {sorted(missing)}")
    if len(target) != len(scores) or len(target) != len(aligned_metadata):
        raise ValueError("Ranking inputs are not row-aligned.")
    if not np.isfinite(scores).all():
        raise ValueError("Ranking scores contain NaN or infinity.")
    if set(target.unique().tolist()) - {0, 1}:
        raise ValueError("Ranking target must be binary.")

    evaluation = pd.DataFrame(
        {
            "visitor_id": aligned_metadata["visitor_id"].astype("string"),
            "cutoff_date": pd.to_datetime(aligned_metadata["cutoff_date"]),
            "target": target,
            "score": scores,
        }
    )
    fractions = tuple(float(value) for value in top_fractions)
    if len(set(fractions)) != len(fractions):
        raise ValueError("top_fractions must not contain duplicates.")

    results = []
    for fraction in fractions:
        weekly = [
            evaluate_cutoff_at_fraction(group, top_fraction=fraction)
            for _, group in evaluation.groupby("cutoff_date", sort=True)
        ]
        weekly_frame = pd.DataFrame(weekly)
        total_rows = int(weekly_frame["rows"].sum())
        total_positives = int(weekly_frame["positives"].sum())
        total_selected = int(weekly_frame["selected_count"].sum())
        deterministic_tp = int(
            weekly_frame["deterministic_true_positives"].sum()
        )
        expected_tp = float(
            weekly_frame["tie_aware_expected_true_positives"].sum()
        )
        prevalence = total_positives / total_rows
        random_baseline_tp = float(
            (
                weekly_frame["selected_count"]
                * weekly_frame["prevalence"]
            ).sum()
        )
        selection_weighted_prevalence = random_baseline_tp / total_selected
        deterministic_precision = deterministic_tp / total_selected
        expected_precision = expected_tp / total_selected

        results.append(
            {
                "top_fraction": fraction,
                "top_percent": fraction * 100,
                "micro": {
                    "rows": total_rows,
                    "positives": total_positives,
                    "selected_count": total_selected,
                    "prevalence": prevalence,
                    "selection_weighted_prevalence": (
                        selection_weighted_prevalence
                    ),
                    "random_baseline_expected_true_positives": (
                        random_baseline_tp
                    ),
                    "deterministic_true_positives": deterministic_tp,
                    "deterministic_precision": deterministic_precision,
                    "deterministic_recall": _safe_ratio(
                        deterministic_tp, total_positives
                    ),
                    "deterministic_lift": _safe_ratio(
                        deterministic_tp, random_baseline_tp
                    ),
                    "tie_aware_expected_true_positives": expected_tp,
                    "tie_aware_expected_precision": expected_precision,
                    "tie_aware_expected_recall": _safe_ratio(
                        expected_tp, total_positives
                    ),
                    "tie_aware_expected_lift": _safe_ratio(
                        expected_tp, random_baseline_tp
                    ),
                },
                "macro": {
                    column: float(weekly_frame[column].mean())
                    for column in [
                        "deterministic_precision",
                        "deterministic_recall",
                        "deterministic_lift",
                        "tie_aware_expected_precision",
                        "tie_aware_expected_recall",
                        "tie_aware_expected_lift",
                    ]
                },
                "by_cutoff": weekly,
            }
        )

    return {
        "ranking_unit": "within_cutoff",
        "selection_rule": "ceil(cutoff_rows * top_fraction), minimum 1",
        "deterministic_tie_breaker": "pandas_hash(visitor_id) ascending",
        "tie_aware_policy": (
            "expected positives from a random selection within the boundary "
            "score tie group"
        ),
        "fractions": results,
    }

