from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import pandas as pd

REQUIRED_SESSION_COLUMNS = (
    "visitor_id",
    "session_id",
    "session_date",
    "session_start_utc",
    "pageviews",
    "hits",
    "time_on_site_seconds",
    "bounced",
    "transactions",
    "transaction_revenue_micros",
    "operating_system",
    "device_category",
    "is_mobile",
    "country",
    "traffic_source",
    "traffic_medium",
    "channel_grouping",
)


@dataclass(frozen=True)
class PredictionWindows:
    """Calendar boundaries for one weekly prediction cutoff."""

    cutoff_date: date
    feature_30d_start: date
    feature_7d_start: date
    feature_end_exclusive: date
    label_start: date
    label_end_exclusive: date


def prediction_windows(cutoff_date: str | date | pd.Timestamp) -> PredictionWindows:
    """Return the frozen one-day-lag feature and 14-day label windows."""

    cutoff = pd.Timestamp(cutoff_date).date()
    return PredictionWindows(
        cutoff_date=cutoff,
        feature_30d_start=cutoff - timedelta(days=31),
        feature_7d_start=cutoff - timedelta(days=8),
        feature_end_exclusive=cutoff - timedelta(days=1),
        label_start=cutoff,
        label_end_exclusive=cutoff + timedelta(days=14),
    )


def assign_data_split(cutoff_date: str | date | pd.Timestamp) -> str:
    """Mirror the temporal split policy in the modeling-dataset SQL."""

    cutoff = pd.Timestamp(cutoff_date).date()
    if date(2016, 9, 5) <= cutoff <= date(2017, 4, 24):
        return "train"
    if cutoff in {date(2017, 5, 1), date(2017, 5, 8)}:
        return "purged"
    if date(2017, 5, 15) <= cutoff <= date(2017, 6, 5):
        return "validation"
    if cutoff == date(2017, 6, 12):
        return "purged"
    if date(2017, 6, 19) <= cutoff <= date(2017, 7, 17):
        return "test"
    return "unassigned"


def _validate_sessions(sessions: pd.DataFrame) -> pd.DataFrame:
    missing = set(REQUIRED_SESSION_COLUMNS) - set(sessions.columns)
    if missing:
        raise ValueError(f"Session input is missing columns: {sorted(missing)}")
    result = sessions.loc[:, list(REQUIRED_SESSION_COLUMNS)].copy()
    result["session_date"] = pd.to_datetime(result["session_date"]).dt.date
    result["session_start_utc"] = pd.to_datetime(
        result["session_start_utc"],
        utc=True,
    )
    required_identity = [
        "visitor_id",
        "session_id",
        "session_date",
        "session_start_utc",
    ]
    if result[required_identity].isna().any().any():
        raise ValueError("Session identity or timestamp contains missing values.")
    return result


def build_reference_feature_row(
    sessions: pd.DataFrame,
    *,
    visitor_id: str,
    cutoff_date: str | date | pd.Timestamp,
) -> dict[str, Any]:
    """Compute one visitor-cutoff row as an executable SQL test oracle.

    This implementation is deliberately small and is not a second production
    feature pipeline. Unit tests use it to make the SQL window and aggregation
    semantics explicit without requiring BigQuery.
    """

    frame = _validate_sessions(sessions)
    windows = prediction_windows(cutoff_date)
    visitor = frame.loc[frame["visitor_id"] == visitor_id].copy()
    history = visitor.loc[
        (visitor["session_date"] >= windows.feature_30d_start)
        & (visitor["session_date"] < windows.feature_end_exclusive)
    ].copy()
    if history.empty:
        raise ValueError("Visitor has no eligible historical sessions.")
    recent = history.loc[history["session_date"] >= windows.feature_7d_start]
    label = visitor.loc[
        (visitor["session_date"] >= windows.label_start)
        & (visitor["session_date"] < windows.label_end_exclusive)
    ]

    history = history.sort_values(
        ["session_start_utc", "session_id"],
        kind="mergesort",
    )
    last = history.iloc[-1]
    sessions_30d = len(history)
    mobile_sessions = int(history["is_mobile"].eq(True).sum())
    purchase_history = history["transactions"] > 0
    future_purchases = label["transactions"] > 0
    future_purchase_dates = label.loc[
        future_purchases,
        "session_date",
    ]

    row: dict[str, Any] = {
        "visitor_id": visitor_id,
        "cutoff_date": windows.cutoff_date,
        "feature_window_start": windows.feature_30d_start,
        "feature_window_end_exclusive": windows.feature_end_exclusive,
        "feature_min_session_date": history["session_date"].min(),
        "feature_max_session_date": history["session_date"].max(),
        "sessions_30d": sessions_30d,
        "sessions_7d": len(recent),
        "pageviews_30d": history["pageviews"].sum(),
        "pageviews_7d": recent["pageviews"].sum(),
        "hits_30d": history["hits"].sum(),
        "time_on_site_seconds_30d": history["time_on_site_seconds"].sum(),
        "avg_pageviews_per_session_30d": history["pageviews"].mean(),
        "max_pageviews_in_session_30d": history["pageviews"].max(),
        "bounced_sessions_30d": history["bounced"].sum(),
        "bounce_rate_30d": history["bounced"].sum() / sessions_30d,
        "mobile_sessions_30d": mobile_sessions,
        "mobile_session_rate_30d": mobile_sessions / sessions_30d,
        "prior_purchase_sessions_30d": int(purchase_history.sum()),
        "prior_transactions_30d": history["transactions"].sum(),
        "prior_revenue_30d": (
            history["transaction_revenue_micros"].sum() / 1_000_000.0
        ),
        "days_since_last_session": (
            windows.cutoff_date - history["session_date"].max()
        ).days,
        "active_days_30d": history["session_date"].nunique(),
        "distinct_countries_30d": history["country"].nunique(),
        "distinct_device_categories_30d": history["device_category"].nunique(),
        "last_operating_system": last["operating_system"],
        "last_device_category": last["device_category"],
        "last_country": last["country"],
        "last_channel_grouping": last["channel_grouping"],
        "last_traffic_source": last["traffic_source"],
        "last_traffic_medium": last["traffic_medium"],
        "label_window_start": windows.label_start,
        "label_window_end_exclusive": windows.label_end_exclusive,
        "future_purchase_14d": int(future_purchases.any()),
        "future_purchase_sessions_14d": int(future_purchases.sum()),
        "future_first_purchase_date": (
            future_purchase_dates.min() if not future_purchase_dates.empty else None
        ),
        "data_split": assign_data_split(windows.cutoff_date),
    }
    return row
