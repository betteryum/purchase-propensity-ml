from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.features.reference_logic import (
    assign_data_split,
    build_reference_feature_row,
    prediction_windows,
)

CONTRACT_PATH = Path("configs/feature_contract.yaml")
SQL_PATH = Path("sql/04_build_modeling_dataset.sql")


def session(
    *,
    day: str,
    session_id: str,
    visitor_id: str = "visitor-1",
    hour: int = 12,
    pageviews: int = 1,
    hits: int = 2,
    time_on_site_seconds: int = 10,
    bounced: int = 0,
    transactions: int = 0,
    revenue_micros: int = 0,
    operating_system: str = "Macintosh",
    device_category: str = "desktop",
    is_mobile: bool = False,
    country: str = "United States",
    traffic_source: str = "google",
    traffic_medium: str = "organic",
    channel_grouping: str = "Organic Search",
) -> dict[str, object]:
    return {
        "visitor_id": visitor_id,
        "session_id": session_id,
        "session_date": day,
        "session_start_utc": f"{day}T{hour:02d}:00:00Z",
        "pageviews": pageviews,
        "hits": hits,
        "time_on_site_seconds": time_on_site_seconds,
        "bounced": bounced,
        "transactions": transactions,
        "transaction_revenue_micros": revenue_micros,
        "operating_system": operating_system,
        "device_category": device_category,
        "is_mobile": is_mobile,
        "country": country,
        "traffic_source": traffic_source,
        "traffic_medium": traffic_medium,
        "channel_grouping": channel_grouping,
    }


def test_prediction_window_boundaries_encode_one_day_latency() -> None:
    windows = prediction_windows("2017-05-15")
    assert windows.feature_30d_start == date(2017, 4, 14)
    assert windows.feature_7d_start == date(2017, 5, 7)
    assert windows.feature_end_exclusive == date(2017, 5, 14)
    assert windows.label_start == date(2017, 5, 15)
    assert windows.label_end_exclusive == date(2017, 5, 29)


def test_boundary_sessions_enter_only_the_intended_windows() -> None:
    frame = pd.DataFrame(
        [
            session(day="2017-04-13", session_id="too-old", pageviews=100),
            session(day="2017-04-14", session_id="start-30d", pageviews=1),
            session(day="2017-05-07", session_id="start-7d", pageviews=2),
            session(day="2017-05-13", session_id="last-eligible", pageviews=3),
            session(day="2017-05-14", session_id="latency-gap", pageviews=100),
            session(day="2017-05-15", session_id="label-start"),
            session(
                day="2017-05-28",
                session_id="label-end-minus-one",
                transactions=1,
            ),
            session(
                day="2017-05-29",
                session_id="after-label",
                transactions=1,
            ),
        ]
    )
    row = build_reference_feature_row(
        frame,
        visitor_id="visitor-1",
        cutoff_date="2017-05-15",
    )
    assert row["sessions_30d"] == 3
    assert row["sessions_7d"] == 2
    assert row["pageviews_30d"] == 6
    assert row["pageviews_7d"] == 5
    assert row["future_purchase_14d"] == 1
    assert row["future_purchase_sessions_14d"] == 1
    assert row["future_first_purchase_date"] == date(2017, 5, 28)


def test_numeric_aggregations_and_rates_match_the_sql_contract() -> None:
    frame = pd.DataFrame(
        [
            session(
                day="2017-05-10",
                session_id="a",
                pageviews=2,
                hits=4,
                time_on_site_seconds=20,
                bounced=1,
                transactions=0,
                is_mobile=True,
                country="Canada",
            ),
            session(
                day="2017-05-12",
                session_id="b",
                pageviews=6,
                hits=9,
                time_on_site_seconds=80,
                transactions=2,
                revenue_micros=3_500_000,
                country="United States",
            ),
        ]
    )
    row = build_reference_feature_row(
        frame,
        visitor_id="visitor-1",
        cutoff_date="2017-05-15",
    )
    assert row["sessions_30d"] == 2
    assert row["pageviews_30d"] == 8
    assert row["hits_30d"] == 13
    assert row["time_on_site_seconds_30d"] == 100
    assert row["avg_pageviews_per_session_30d"] == 4
    assert row["max_pageviews_in_session_30d"] == 6
    assert row["bounce_rate_30d"] == 0.5
    assert row["mobile_session_rate_30d"] == 0.5
    assert row["prior_purchase_sessions_30d"] == 1
    assert row["prior_transactions_30d"] == 2
    assert row["prior_revenue_30d"] == 3.5
    assert row["days_since_last_session"] == 3
    assert row["active_days_30d"] == 2
    assert row["distinct_countries_30d"] == 2


def test_last_touch_uses_session_id_as_deterministic_tie_break() -> None:
    first = session(
        day="2017-05-12",
        session_id="session-a",
        country="Canada",
    )
    second = session(
        day="2017-05-12",
        session_id="session-b",
        country="United States",
    )
    frame = pd.DataFrame([second, first])
    row = build_reference_feature_row(
        frame,
        visitor_id="visitor-1",
        cutoff_date="2017-05-15",
    )
    assert row["last_country"] == "United States"


def test_future_behavior_changes_label_but_never_historical_features() -> None:
    history = session(day="2017-05-12", session_id="history", pageviews=4)
    no_purchase = pd.DataFrame(
        [history, session(day="2017-05-16", session_id="future")]
    )
    purchase = no_purchase.copy()
    purchase.loc[purchase["session_id"] == "future", "transactions"] = 1
    purchase.loc[purchase["session_id"] == "future", "pageviews"] = 999

    left = build_reference_feature_row(
        no_purchase,
        visitor_id="visitor-1",
        cutoff_date="2017-05-15",
    )
    right = build_reference_feature_row(
        purchase,
        visitor_id="visitor-1",
        cutoff_date="2017-05-15",
    )
    contract = load_feature_contract(CONTRACT_PATH)
    assert {name: left[name] for name in contract.model_features} == {
        name: right[name] for name in contract.model_features
    }
    assert left[contract.target] == 0
    assert right[contract.target] == 1


@pytest.mark.parametrize(
    ("cutoff", "expected"),
    [
        ("2016-09-05", "train"),
        ("2017-04-24", "train"),
        ("2017-05-01", "purged"),
        ("2017-05-15", "validation"),
        ("2017-06-05", "validation"),
        ("2017-06-12", "purged"),
        ("2017-06-19", "test"),
        ("2017-07-17", "test"),
        ("2017-07-24", "unassigned"),
    ],
)
def test_temporal_split_boundaries(cutoff: str, expected: str) -> None:
    assert assign_data_split(cutoff) == expected


def test_reference_row_covers_the_feature_contract() -> None:
    frame = pd.DataFrame([session(day="2017-05-12", session_id="eligible")])
    row = build_reference_feature_row(
        frame,
        visitor_id="visitor-1",
        cutoff_date="2017-05-15",
    )
    contract = load_feature_contract(CONTRACT_PATH)
    assert set(contract.model_features) <= set(row)
    assert contract.target in row
    assert set(contract.audit_columns) <= set(row)


def test_missing_session_column_is_rejected() -> None:
    frame = pd.DataFrame([session(day="2017-05-12", session_id="eligible")]).drop(
        columns=["transactions"]
    )
    with pytest.raises(ValueError, match="missing columns"):
        build_reference_feature_row(
            frame,
            visitor_id="visitor-1",
            cutoff_date="2017-05-15",
        )


def test_visitor_without_eligible_history_is_rejected() -> None:
    frame = pd.DataFrame([session(day="2017-05-15", session_id="future-only")])
    with pytest.raises(ValueError, match="no eligible historical sessions"):
        build_reference_feature_row(
            frame,
            visitor_id="visitor-1",
            cutoff_date="2017-05-15",
        )


def test_sql_preserves_the_frozen_window_and_tie_break_contract() -> None:
    sql = " ".join(SQL_PATH.read_text(encoding="utf-8").split())
    required = [
        "s.session_date >= DATE_SUB(c.cutoff_date, INTERVAL 31 DAY)",
        "s.session_date < DATE_SUB(c.cutoff_date, INTERVAL 1 DAY)",
        "s.session_date >= DATE_SUB(c.cutoff_date, INTERVAL 8 DAY)",
        "s.session_date >= h.cutoff_date",
        "s.session_date < DATE_ADD(h.cutoff_date, INTERVAL 14 DAY)",
        "ORDER BY s.session_start_utc DESC, s.session_id DESC",
    ]
    for fragment in required:
        assert fragment in sql
