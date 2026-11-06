# Prediction Contract

**Status:** Accepted v1
**Phase:** Phase 2 contract, frozen after Phase 3 selection
**Prediction unit:** One eligible visitor at one weekly cutoff

## Business Use

The model supports weekly batch selection of visitors for a marketing campaign.
It ranks eligible visitors by their probability of purchasing during the next
14 calendar days.

The model estimates purchase propensity. It does not estimate the causal effect
of sending a marketing message and is not an uplift model.

## Entity

The prediction entity is `fullVisitorId`, renamed to `visitor_id` in curated
tables.

One modeling row represents one eligible visitor at one prediction cutoff.
`fullVisitorId` is an anonymous browser-level identifier and must not be
interpreted as a verified person or customer account.

The identifier is retained for joins and auditing but is excluded from model
features.

At session grain, the internal `session_id` is constructed from
`fullVisitorId` and `visitStartTime`. The source `visitId` is retained but is not
used as the sole session component because the public sample contains observed
collisions in `(fullVisitorId, visitId)`.

## Source Export and Availability

The source follows the legacy Universal Analytics 360 BigQuery export structure.
Final daily tables use the name `ga_sessions_YYYYMMDD`. Google documents that a
daily export contains the previous day's data and is generally produced during
the following morning in the Analytics reporting timezone. Intraday tables are
exported at least three times per day and can be overwritten during the day.
The legacy export is not governed by an SLA.

Version 1 uses finalized daily tables only. It does not use intraday tables.

The public historical dataset does not contain original table-arrival timestamps,
so actual delivery delays cannot be reconstructed. A one-calendar-day
availability gap is therefore used as a conservative project decision derived
from the documented export schedule.

## Prediction Time

Predictions are generated weekly at the beginning of Monday in the Analytics
property reporting calendar.

Daily window membership is determined by the daily table suffix rather than the
UTC representation of `visitStartTime`. The timestamp remains available for
ordering sessions within an already eligible daily window.

## Eligibility

A visitor is eligible at cutoff `t` when the visitor has at least one session in
the historical feature interval:

`[t - 31 days, t - 1 day)`

Visitors without observed history are excluded from version 1.

Visitors with previous purchases remain eligible. Their historical purchase
behavior can be used as a feature because it was known before the cutoff.

## Feature Window

Version 1 uses 30 complete daily export dates and excludes the calendar date
immediately preceding the cutoff.

- Feature start: `t - 31 days`, inclusive
- Feature end: `t - 1 day`, exclusive

For a Monday cutoff, the immediately preceding Sunday is excluded and the latest
included date is Saturday.

All features must be computed exclusively from sessions inside this interval.

## Prediction Window and Label

The prediction window is:

`[t, t + 14 days)`

`future_purchase_14d = 1` when the visitor has at least one session with a
transaction in this interval. Otherwise it is `0`.

Rows whose complete 14-day outcome window is unavailable are not created.

## Scoring Output

The model produces:

1. A purchase probability for every eligible visitor.
2. A descending ranking by predicted probability.
3. A Top-K list determined by campaign capacity.

The default probability threshold of 0.5 is not assumed to be the business
decision threshold.

## Dataset Splitting

Rows are split chronologically by `cutoff_date`; they are not randomly split.
Cutoffs between train, validation, and test periods are purged so that 14-day
label windows do not cross split boundaries.

Version 1 candidate periods are:

| Split | Cutoff dates |
|---|---|
| Train | 2016-09-05 through 2017-04-24 |
| Purged | 2017-05-01 and 2017-05-08 |
| Validation | 2017-05-15 through 2017-06-05 |
| Purged | 2017-06-12 |
| Test | 2017-06-19 through 2017-07-17 |

These boundaries must be confirmed after inspecting sample counts and positive
rates.

## Decision Status and Sensitivity Evidence

The following decisions are accepted as version 1 of the prediction contract:

- visitor-cutoff prediction unit;
- weekly Monday scoring cadence;
- one-day availability gap;
- 30-day core observation history;
- 14-day future-purchase label;
- inclusion of prior purchasers;
- temporal train, validation, purge, and test boundaries.

The temporal boundaries and point-in-time feature rules were validated against
the constructed dataset.

Symmetric 7-day, 14-day, and 30-day histories were compared. The mixed 7-day
and 30-day representation was retained after validation.

The one-day gap remains a conservative engineering assumption rather than a
documented source-system SLA. The 14-day horizon and weekly cadence remain
business-design choices.

Phase 3A rolling-origin, seed, cluster-bootstrap, and slice analyses did not
require a contract change.

Any future change requires a new contract version and must not be made in
response to the consumed final-test results.

## Deployment Assumptions

A production batch job would include a data-readiness check for the required
daily tables. This public dataset cannot reproduce historical arrival signals,
so the offline implementation approximates availability through the one-day gap.

## Sandbox Storage Layout

BigQuery Sandbox automatically expires tables and partitions after 60 days.
Time-unit partition expiration is calculated from each partition's historical
date, not from the date on which the table was created. Therefore, partitions
for the 2016-2017 source period expire immediately in the sandbox.

Version 1 stores `sessions_v1` and `modeling_dataset_v1` as unpartitioned,
clustered tables. A billed production environment could instead use historical
date partitioning with an explicitly configured retention policy.
