from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from purchase_propensity.evaluation.ranking import evaluate_ranking_scores

FAMILY_ORDER = (
    "purchase_history",
    "last_device_category",
    "activity_30d",
)
SLICE_ORDER: Mapping[str, tuple[str, ...]] = {
    "purchase_history": (
        "no_prior_purchase_30d",
        "prior_purchase_30d",
    ),
    "last_device_category": (
        "desktop",
        "mobile",
        "tablet",
        "unknown_other",
    ),
    "activity_30d": (
        "exactly_1_session",
        "2_to_3_sessions",
        "4_plus_sessions",
    ),
}
METRIC_NAMES = (
    "average_precision",
    "roc_auc",
    "log_loss",
    "brier_score",
    "precision_at_1pct",
    "recall_at_1pct",
    "lift_at_1pct",
)
LOWER_IS_BETTER = frozenset({"log_loss", "brier_score"})
SLICE_SOURCE_COLUMNS = (
    "prior_purchase_sessions_30d",
    "last_device_category",
    "sessions_30d",
)


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validated_integer_series(
    series: pd.Series,
    *,
    name: str,
    minimum: int,
) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    values = numeric.to_numpy(dtype="float64")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains missing or non-finite values.")
    if (values < minimum).any():
        raise ValueError(f"{name} contains values below {minimum}.")
    if not np.equal(values, np.floor(values)).all():
        raise ValueError(f"{name} must contain integer counts.")
    return pd.Series(values.astype("int64"), index=series.index, name=name)


def assign_predefined_slices(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(SLICE_SOURCE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing predefined slice columns: {sorted(missing)}")

    purchases = _validated_integer_series(
        frame["prior_purchase_sessions_30d"],
        name="prior_purchase_sessions_30d",
        minimum=0,
    )
    sessions = _validated_integer_series(
        frame["sessions_30d"],
        name="sessions_30d",
        minimum=1,
    )
    devices = frame["last_device_category"].astype("string").str.strip().str.lower()
    known_devices = devices.isin(["desktop", "mobile", "tablet"])

    assignments = pd.DataFrame(index=frame.index)
    assignments["purchase_history"] = np.where(
        purchases.eq(0),
        "no_prior_purchase_30d",
        "prior_purchase_30d",
    )
    assignments["last_device_category"] = devices.where(
        known_devices,
        "unknown_other",
    )
    assignments["activity_30d"] = np.select(
        [sessions.eq(1), sessions.between(2, 3), sessions.ge(4)],
        ["exactly_1_session", "2_to_3_sessions", "4_plus_sessions"],
        default="",
    )

    validate_slice_partitions(assignments, expected_rows=len(frame))
    return assignments


def validate_slice_partitions(
    assignments: pd.DataFrame,
    *,
    expected_rows: int,
) -> None:
    if len(assignments) != expected_rows:
        raise ValueError("Slice-assignment row count changed.")
    for family in FAMILY_ORDER:
        if family not in assignments:
            raise ValueError(f"Missing slice family: {family}.")
        if assignments[family].isna().any():
            raise ValueError(f"Null assignment in family: {family}.")
        actual = set(assignments[family].astype(str).unique())
        allowed = set(SLICE_ORDER[family])
        unexpected = actual - allowed
        if unexpected:
            raise ValueError(
                f"Unexpected assignments in {family}: {sorted(unexpected)}"
            )
        accounted = sum(
            int(assignments[family].eq(group).sum()) for group in SLICE_ORDER[family]
        )
        if accounted != expected_rows:
            raise ValueError(
                f"Family {family} does not partition every row exactly once."
            )


def _metric(
    value: float | None,
    reason: str | None = None,
) -> tuple[float | None, str | None]:
    if value is None:
        if not reason:
            raise ValueError("Undefined metrics require an explicit reason.")
        return None, reason
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Defined metric is not finite.")
    return number, None


def evaluate_slice_model(
    frame: pd.DataFrame,
    *,
    score_column: str,
    model_role: str,
    model_name: str,
    minimum_positives: int = 30,
    top_fraction: float = 0.01,
) -> dict[str, Any]:
    required = {"visitor_id", "cutoff_date", "target", score_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Slice frame is missing columns: {sorted(missing)}")
    if frame.empty:
        result: dict[str, Any] = {
            "model_role": model_role,
            "model_name": model_name,
            "rows": 0,
            "unique_visitors": 0,
            "positives": 0,
            "prevalence": None,
            "represented_cutoffs": 0,
            "cutoff_dates": "",
            "selected_count_at_1pct": 0,
            "tie_aware_expected_true_positives_at_1pct": None,
            "support_status": "insufficient_positive_support",
            "strong_conclusion_permitted": False,
            "ranking_scope": "within_slice_within_cutoff",
        }
        for name in METRIC_NAMES:
            result[name] = None
            result[f"{name}_undefined_reason"] = "empty_slice"
        return result

    target = frame["target"].astype("int8").to_numpy()
    scores = frame[score_column].to_numpy(dtype="float64")
    if set(np.unique(target).tolist()) - {0, 1}:
        raise ValueError("Slice target is not binary.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Slice scores are invalid probabilities.")

    rows = len(frame)
    positives = int(target.sum())
    negatives = rows - positives
    values: dict[str, tuple[float | None, str | None]] = {}
    values["average_precision"] = (
        _metric(average_precision_score(target, scores))
        if positives > 0
        else _metric(None, "no_positive_examples")
    )
    values["roc_auc"] = (
        _metric(roc_auc_score(target, scores))
        if positives > 0 and negatives > 0
        else _metric(None, "single_class_target")
    )
    values["log_loss"] = _metric(log_loss(target, scores, labels=[0, 1]))
    values["brier_score"] = _metric(brier_score_loss(target, scores, pos_label=1))

    ranking = evaluate_ranking_scores(
        frame[["visitor_id", "cutoff_date"]],
        target,
        scores,
        top_fractions=(top_fraction,),
    )["fractions"][0]["micro"]
    values["precision_at_1pct"] = _metric(ranking["tie_aware_expected_precision"])
    values["recall_at_1pct"] = (
        _metric(ranking["tie_aware_expected_recall"])
        if positives > 0
        else _metric(None, "no_positive_examples")
    )
    values["lift_at_1pct"] = (
        _metric(ranking["tie_aware_expected_lift"])
        if positives > 0
        else _metric(None, "zero_random_baseline_expected_positives")
    )

    cutoffs = sorted(
        pd.to_datetime(frame["cutoff_date"]).dt.date.astype(str).unique().tolist()
    )
    result: dict[str, Any] = {
        "model_role": model_role,
        "model_name": model_name,
        "rows": int(rows),
        "unique_visitors": int(frame["visitor_id"].astype("string").nunique()),
        "positives": positives,
        "prevalence": float(positives / rows),
        "represented_cutoffs": len(cutoffs),
        "cutoff_dates": "|".join(cutoffs),
        "selected_count_at_1pct": int(ranking["selected_count"]),
        "tie_aware_expected_true_positives_at_1pct": float(
            ranking["tie_aware_expected_true_positives"]
        ),
        "support_status": (
            "insufficient_positive_support"
            if positives < minimum_positives
            else "sufficient_positive_support"
        ),
        "strong_conclusion_permitted": positives >= minimum_positives,
        "ranking_scope": "within_slice_within_cutoff",
    }
    for name in METRIC_NAMES:
        value, reason = values[name]
        result[name] = value
        result[f"{name}_undefined_reason"] = reason
    return result


def build_slice_scorecard(
    frame: pd.DataFrame,
    *,
    model_specs: Mapping[str, Mapping[str, str]],
    minimum_positives: int = 30,
    top_fraction: float = 0.01,
) -> pd.DataFrame:
    required = {"target", *FAMILY_ORDER}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Audit frame is missing columns: {sorted(missing)}")
    rows: list[dict[str, Any]] = []
    for family in FAMILY_ORDER:
        for slice_name in SLICE_ORDER[family]:
            subset = frame.loc[frame[family].eq(slice_name)].copy()
            for role in ("r4", "logistic"):
                spec = model_specs[role]
                result = evaluate_slice_model(
                    subset,
                    score_column=spec["score_column"],
                    model_role=role,
                    model_name=spec["model_name"],
                    minimum_positives=minimum_positives,
                    top_fraction=top_fraction,
                )
                rows.append(
                    {
                        "slice_family": family,
                        "slice_name": slice_name,
                        **result,
                    }
                )
    scorecard = pd.DataFrame(rows)
    if len(scorecard) != 18:
        raise ValueError("Expected exactly 18 model-slice scorecard rows.")
    return scorecard


def build_slice_differences(scorecard: pd.DataFrame) -> pd.DataFrame:
    keys = ["slice_family", "slice_name"]
    r4 = scorecard.loc[scorecard["model_role"].eq("r4")].set_index(keys)
    logistic = scorecard.loc[scorecard["model_role"].eq("logistic")].set_index(keys)
    if not r4.index.equals(logistic.index):
        raise ValueError("R4 and Logistic slice identities differ.")

    count_columns = [
        "rows",
        "unique_visitors",
        "positives",
        "prevalence",
        "represented_cutoffs",
        "cutoff_dates",
        "support_status",
        "strong_conclusion_permitted",
    ]
    records: list[dict[str, Any]] = []
    for index in r4.index:
        r4_row = r4.loc[index]
        logistic_row = logistic.loc[index]
        for name in count_columns:
            left = r4_row[name]
            right = logistic_row[name]
            if pd.isna(left) and pd.isna(right):
                same = True
            elif isinstance(left, float):
                same = math.isclose(left, right, rel_tol=0, abs_tol=0)
            else:
                same = left == right
            if not same:
                raise ValueError(
                    f"R4 and Logistic evaluated different rows: {index} {name}."
                )
        record: dict[str, Any] = {
            "slice_family": index[0],
            "slice_name": index[1],
            **{name: r4_row[name] for name in count_columns},
            "delta_definition": "r4_minus_logistic",
        }
        for metric in METRIC_NAMES:
            left = r4_row[metric]
            right = logistic_row[metric]
            record[f"r4_{metric}"] = left
            record[f"logistic_{metric}"] = right
            if pd.isna(left) or pd.isna(right):
                record[f"delta_{metric}"] = None
                record[f"delta_{metric}_undefined_reason"] = (
                    "undefined_in_one_or_both_models"
                )
            else:
                record[f"delta_{metric}"] = float(left - right)
                record[f"delta_{metric}_undefined_reason"] = None
            record[f"delta_{metric}_positive_favors"] = (
                "logistic" if metric in LOWER_IS_BETTER else "r4"
            )
        records.append(record)
    differences = pd.DataFrame(records)
    if len(differences) != 9:
        raise ValueError("Expected exactly nine predefined slice differences.")
    return differences


def assignment_identity_sha256(frame: pd.DataFrame) -> str:
    columns = [
        "visitor_id",
        "cutoff_date",
        "target",
        *SLICE_SOURCE_COLUMNS,
        *FAMILY_ORDER,
        "r4_score",
        "logistic_score",
    ]
    stable = frame[columns].copy()
    stable["visitor_id"] = stable["visitor_id"].astype("string")
    stable["cutoff_date"] = pd.to_datetime(stable["cutoff_date"]).astype("int64")
    stable["target"] = stable["target"].astype("int8")
    for name in FAMILY_ORDER:
        stable[name] = stable[name].astype("string")
    hashes = pd.util.hash_pandas_object(stable, index=False).to_numpy(dtype="uint64")
    return hashlib.sha256(hashes.tobytes()).hexdigest()
