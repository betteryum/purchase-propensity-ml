# Phase 1 — Session-Level Staging Table

**SQL:** `sql/03a_create_session_table.sql` and
`sql/03b_validate_session_table.sql`  
**Cloud table:** `ml-project-513100.purchase_propensity.sessions_v1`  
**Status:** Completed

## Objective

Convert date-sharded public Universal Analytics tables into one reproducible,
clean session-level staging table. This separates source cleaning from feature
engineering.

## Input

`bigquery-public-data.google_analytics_sample.ga_sessions_*`

Source suffix range:

`20160801` through `20170801`

## Output Grain

One row represents one observed session.

The staging table contains 903,653 rows covering 2016-08-01 through 2017-08-01.

## Main Transformations

- Rename `fullVisitorId` to `visitor_id`.
- Retain source `visitId` as `visit_id`.
- Derive `session_date` from the daily table suffix.
- Convert `visitStartTime` to `session_start_utc`.
- Replace missing numerical session totals with zero.
- Replace missing categorical fields with `unknown`.
- Retain device, geography, traffic-source, engagement, and transaction fields.
- Do not `UNNEST(hits)` in version 1.

## Session-Key Audit

The initial key used:

`fullVisitorId + visitId`

It produced 902,755 distinct identifiers across 903,653 rows, leaving 898
non-unique excess rows. There were no missing visitor IDs, visit IDs, or session
start timestamps.

The alternative combination:

`fullVisitorId + visitStartTime`

produced 903,653 distinct identifiers across 903,653 rows. Version 1 therefore
uses `visitor_id + visitStartTime` for the internal `session_id` while retaining
the original `visit_id` for auditability.

This is an empirical, dataset-specific data-quality decision.

## Sandbox Partition-Expiration Issue

The first implementation partitioned the staging table by the historical
`session_date`. BigQuery Sandbox automatically expires tables and partitions
after 60 days, and time-partition expiration is calculated from the historical
partition boundary. The 2016-2017 partitions therefore expired immediately,
leaving an empty table even though the CTAS job completed successfully.

The Sandbox-compatible implementation is intentionally unpartitioned and uses:

`CLUSTER BY session_date, visitor_id`

This changes physical storage only. It does not change row definitions or
feature semantics. A production environment with an explicit retention policy
could use date partitioning.

## Final Validation Results

| Check | Result |
|---|---:|
| Source rows | 903,653 |
| Target rows | 903,653 |
| Distinct session IDs | 903,653 |
| Minimum session date | 2016-08-01 |
| Maximum session date | 2017-08-01 |
| Transaction sessions | 11,552 |
| Source-target row difference | 0 |

## Acceptance Decision

The staging table passes row preservation, date coverage, transaction count, and
session-key uniqueness checks. It is accepted as the single upstream source for
version 1 user-cutoff feature engineering.

