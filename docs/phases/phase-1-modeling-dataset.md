# Phase 1 — User-Cutoff Modeling Dataset

**SQL:** `sql/04_build_modeling_dataset.sql`  
**Cloud table:** `ml-project-513100.purchase_propensity.modeling_dataset_v1`  
**Status:** Completed

## Objective

Transform session-level data into a point-in-time-correct binary-classification
dataset for weekly purchase-propensity scoring.

## Output Grain

One row represents one eligible visitor at one weekly cutoff:

`(visitor_id, cutoff_date)`

The identifier and cutoff are retained for joins, audits, and time splitting.
They are not both model features; `visitor_id` must never be passed to an
estimator.

## Cutoffs

Weekly Monday cutoffs run from 2016-09-05 through 2017-07-17, producing 46 cutoff
dates.

The earliest cutoff allows a complete 30-day historical interval. The final
cutoff allows a complete 14-day label interval before the source data ends.

## Historical Feature Interval

For cutoff `t`:

`[t - 31 days, t - 1 day)`

This interval contains 30 complete historical dates and excludes the immediately
preceding date as an availability gap.

## Label Interval

For cutoff `t`:

`[t, t + 14 days)`

`future_purchase_14d = 1` when at least one future session has a transaction in
that interval. Otherwise it is `0`.

## Feature Groups

### Recency and frequency

- `sessions_7d`
- `sessions_30d`
- `days_since_last_session`
- `active_days_30d`

### Engagement

- `pageviews_7d`
- `pageviews_30d`
- `hits_30d`
- `time_on_site_seconds_30d`
- `avg_pageviews_per_session_30d`
- `max_pageviews_in_session_30d`
- `bounced_sessions_30d`
- `bounce_rate_30d`

### Device behavior

- `mobile_sessions_30d`
- `mobile_session_rate_30d`
- `distinct_device_categories_30d`
- `last_operating_system`
- `last_device_category`

### Geography and acquisition

- `distinct_countries_30d`
- `last_country`
- `last_channel_grouping`
- `last_traffic_source`
- `last_traffic_medium`

### Historical purchase behavior

- `prior_purchase_sessions_30d`
- `prior_transactions_30d`
- `prior_revenue_30d`

Historical purchase behavior is allowed because it occurs before the cutoff.
Future purchase fields are labels or audit fields and are prohibited as model
features.

## Audit Columns

The table retains:

- `feature_window_start`
- `feature_window_end_exclusive`
- `feature_min_session_date`
- `feature_max_session_date`
- `label_window_start`
- `label_window_end_exclusive`
- `future_first_purchase_date`
- `future_purchase_sessions_14d`
- `data_split`

These fields support validation and must not be passed into the estimator.

## Chronological Split

| Split | Cutoff range | Rows | Positives | Positive rate |
|---|---|---:|---:|---:|
| Train | 2016-09-05 to 2017-04-24 | 2,216,532 | 3,635 | 0.1640% |
| Purged | 2017-05-01, 2017-05-08, 2017-06-12 | 161,097 | 349 | 0.2166% |
| Validation | 2017-05-15 to 2017-06-05 | 205,112 | 403 | 0.1965% |
| Test | 2017-06-19 to 2017-07-17 | 259,007 | 551 | 0.2127% |

Purged rows remain in the table for auditability but are excluded from model
fitting, model selection, threshold selection, calibration, and final metrics.

## Sandbox Storage Layout

The historical cutoff dates cannot be used as physical partitions in Sandbox
because those partitions would immediately expire. The table is unpartitioned
and clustered by:

`data_split, cutoff_date, visitor_id`

## Dataset Size

| Measure | Result |
|---|---:|
| Total rows | 2,841,748 |
| Unique visitor-cutoff keys | 2,841,748 |
| Positive rows | 4,938 |
| Overall positive rate | 0.1738% |

## Important Statistical Property

The same visitor can appear at multiple cutoffs. Adjacent 14-day label windows
also overlap by seven days. Rows are therefore not independent observations.
Version 1 retains this structure because it matches weekly operational scoring,
but evaluation must include cutoff-level reporting.

