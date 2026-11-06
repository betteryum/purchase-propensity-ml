# Prediction-Time and Leakage Audit

**Status:** Completed
**Documentation finalized:** 2026-11-06
**Phase:** Phase 2 — Leakage-Safe Training Dataset

## Baseline Being Audited

The official BigQuery ML baseline uses one completed session as one row. The
label indicates whether that same session contains a transaction. Its features
are operating system, mobile indicator, country, and total pageviews from that
session.

The baseline is a useful BigQuery ML demonstration, but it does not implement
the project's future-purchase prediction contract.

## Main Finding

For a marketing model scored before a future prediction window, fields produced
by sessions inside that future window are unavailable as features.

The official baseline's session-level features are not universally invalid.
Their validity depends on prediction time. Complete session pageviews can be
valid after a session ends but are unavailable at session start and unavailable
before a future session occurs.

## Feature Availability Audit

| Baseline field | Level | Availability | Version 1 use |
|---|---|---|---|
| `device.operatingSystem` | Session | When session occurs | Last historical value only |
| `device.isMobile` | Session | When session occurs | Historical counts/rates only |
| `geoNetwork.country` | Session | When session occurs | Last historical value only |
| `totals.pageviews` | Completed-session aggregate | During/after session | Historical aggregates only |
| `totals.transactions` | Session outcome | When transaction is recorded | Label or historical feature only |

## Export Freshness

Official legacy Universal Analytics documentation states that:

- Daily exports contain the previous day's data.
- Daily exports are generally produced the following morning in the Analytics
  reporting timezone.
- Intraday exports occur at least three times per day.
- Intraday tables can be overwritten during the same day.
- The export is not governed by an SLA.

Version 1 uses finalized daily tables only and excludes the immediately
preceding calendar date. This is a conservative implementation decision, not a
guaranteed Google delivery boundary.

The public sample does not expose historical table-arrival timestamps, so exact
daily delivery delays cannot be measured.

## Leakage Types and Controls

### Target leakage

The future transaction indicator and future transaction revenue cannot be model
features.

### Temporal leakage

Every feature event must occur before the feature-window end for its row.

### Aggregate leakage

User aggregates must include an explicit lower and upper time boundary. An
unbounded `GROUP BY visitor_id` over the full dataset is prohibited.

### Split leakage

Rows must be split chronologically by cutoff. Fourteen-day label windows must not
cross train, validation, or test boundaries.

### Point-in-time join leakage

Historical categories and aggregates must be reconstructed as they existed at
each row's cutoff. A visitor's final value over the entire dataset cannot be
joined back to earlier cutoffs.

### Row explosion

Version 1 features use session-level fields and do not `UNNEST(hits)`. Any later
hit-level feature must first be aggregated back to one row per session before it
is joined to a user-cutoff table.

### Preprocessing leakage

Imputation, scaling, encoding, feature selection, calibration, and threshold
selection must be fitted on training data only. Validation data may guide model
selection. Test data is reserved for the final unbiased evaluation.

## Required Dataset Assertions

1. `(visitor_id, cutoff_date)` is unique.
2. `feature_max_session_date < feature_window_end_exclusive`.
3. A positive label's first purchase date is on or after `label_window_start`.
4. A positive label's first purchase date is before
   `label_window_end_exclusive`.
5. Labels contain only `0` and `1`.
6. No modeling row has a missing visitor identifier or split.
7. Purged rows are excluded from model fitting and metric calculation.
8. `visitor_id` is never passed into the estimator as a feature.

## Known Limitations

- `fullVisitorId` identifies an anonymous browser, not necessarily a person.
- Cross-device behavior cannot reliably be joined without a stable authenticated
  user ID.
- Historical export arrival times are unavailable.
- The sample covers approximately one year, limiting long-term drift analysis.
- A propensity model does not estimate incremental marketing impact.

## Session-Key Audit

The legacy schema documentation recommends combining `fullVisitorId` and
`visitId` for a completely unique session identifier. In the public sample,
that pair produced 902,755 distinct identifiers across 903,653 rows, with 898
excess non-unique rows. There were no missing visitor IDs, visit IDs, or session
start timestamps.

The combination of `fullVisitorId` and `visitStartTime` was empirically unique
across all 903,653 rows. Version 1 therefore retains `visitId` as a source field
but constructs the internal `session_id` from `fullVisitorId` and
`visitStartTime`. This is a dataset-specific data-quality decision documented
by an explicit uniqueness test.

## Sandbox Storage Constraint

BigQuery Sandbox applies automatic expiration to tables and partitions. Because
partition expiration is evaluated from the partition boundary, historical
2016-2017 date partitions are immediately expired. The project therefore uses
unpartitioned tables clustered by date and entity while running in Sandbox.
This changes physical storage optimization only; it does not change feature or
label definitions.
