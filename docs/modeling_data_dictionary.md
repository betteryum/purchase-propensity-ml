# Modeling Data Dictionary — Version 1

## Keys, Target, and Split

| Column | Meaning | Model feature? |
|---|---|---|
| `visitor_id` | Anonymous browser-level visitor key | No |
| `cutoff_date` | Weekly prediction date | No in baseline |
| `future_purchase_14d` | Purchase indicator in the future 14-day window | Target only |
| `data_split` | Train, validation, test, or purged | No |

## Numerical Candidate Features

| Column | Definition |
|---|---|
| `sessions_7d` | Historical sessions in the last eligible 7 dates |
| `sessions_30d` | Historical sessions in the 30-day feature interval |
| `pageviews_7d` | Historical pageviews in the last eligible 7 dates |
| `pageviews_30d` | Historical pageviews in the feature interval |
| `hits_30d` | Historical hits in the feature interval |
| `time_on_site_seconds_30d` | Total historical session time |
| `avg_pageviews_per_session_30d` | Mean historical pageviews per session |
| `max_pageviews_in_session_30d` | Maximum pageviews in one historical session |
| `bounced_sessions_30d` | Historical bounced-session count |
| `bounce_rate_30d` | Bounced sessions divided by sessions |
| `mobile_sessions_30d` | Historical mobile-session count |
| `mobile_session_rate_30d` | Mobile sessions divided by sessions |
| `prior_purchase_sessions_30d` | Historical sessions containing a transaction |
| `prior_transactions_30d` | Historical transaction total |
| `prior_revenue_30d` | Historical transaction revenue in base units |
| `days_since_last_session` | Calendar days from cutoff to latest eligible session |
| `active_days_30d` | Distinct historical activity dates |
| `distinct_countries_30d` | Distinct historical countries |
| `distinct_device_categories_30d` | Distinct historical device categories |

## Categorical Candidate Features

| Column | Definition |
|---|---|
| `last_operating_system` | Last known historical operating system |
| `last_device_category` | Last known historical device category |
| `last_country` | Last known historical country |
| `last_channel_grouping` | Last known historical channel grouping |
| `last_traffic_source` | Last known historical acquisition source |
| `last_traffic_medium` | Last known historical acquisition medium |

## Audit-Only Columns

The following columns must never enter the feature matrix:

- `feature_window_start`
- `feature_window_end_exclusive`
- `feature_min_session_date`
- `feature_max_session_date`
- `label_window_start`
- `label_window_end_exclusive`
- `future_purchase_sessions_14d`
- `future_first_purchase_date`

They exist to verify point-in-time correctness and label construction.

