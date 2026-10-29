# Phase 1 — Modeling Dataset Validation

**SQL:** `sql/05_validate_modeling_dataset.sql`  
**Status:** Passed

## Objective

Treat data-quality and leakage requirements as executable acceptance tests before
any Python model is trained.

## Primary-Key Validation

| Check | Result |
|---|---:|
| Row count | 2,841,748 |
| Distinct `(visitor_id, cutoff_date)` | 2,841,748 |
| Duplicate rows | 0 |

## Feature-Window Validation

| Violation | Count |
|---|---:|
| Feature before historical window | 0 |
| Feature at or after feature-window end | 0 |
| Feature at or after cutoff | 0 |
| Row without historical activity | 0 |

## Label-Window Validation

| Violation | Count |
|---|---:|
| Invalid binary label | 0 |
| Positive without a purchase date | 0 |
| Negative with a purchase date | 0 |
| Purchase before label-window start | 0 |
| Purchase at or after label-window end | 0 |

## Critical-Field Validation

| Violation | Count |
|---|---:|
| Missing visitor ID | 0 |
| Missing cutoff date | 0 |
| Unassigned split | 0 |
| Missing last operating system | 0 |
| Missing last country | 0 |

## Cross-Feature Logical Validation

| Violation | Count |
|---|---:|
| Seven-day sessions exceed 30-day sessions | 0 |
| Seven-day pageviews exceed 30-day pageviews | 0 |
| Invalid active-day count | 0 |
| Purchase sessions exceed all sessions | 0 |
| Invalid mobile-session rate | 0 |
| Invalid bounce rate | 0 |
| Invalid recency | 0 |
| Label inconsistent with future purchase count | 0 |

The valid recency range is 2 through 31 days because the immediately preceding
date is excluded by the availability gap.

## Split-Window Validation

| Split | Minimum label start | Maximum label end, exclusive |
|---|---|---|
| Train | 2016-09-05 | 2017-05-08 |
| Validation | 2017-05-15 | 2017-06-19 |
| Test | 2017-06-19 | 2017-07-31 |

Train and validation label windows do not overlap. Validation ends at 2017-06-19
exclusive, and test begins at 2017-06-19 inclusive, so validation and test also
do not overlap.

## Temporal Distribution Observations

- Weekly modeling rows range from 45,312 to 98,816.
- Weekly positives range from 67 to 203.
- Weekly positive rates range from 0.1052% to 0.2314%.
- Mean 30-day session frequency is approximately 1.13 to 1.25.
- Mean 30-day pageviews range from approximately 3.39 to 5.76.

Traffic volume, engagement, and label prevalence change over time. This supports
the decision to use chronological rather than random validation.

## Acceptance Decision

All required integrity, point-in-time, label, split, and cross-feature checks
passed. `modeling_dataset_v1` is accepted for version 1 Python modeling.

Passing these tests does not prove that every business assumption is optimal.
Observation-window length, label horizon, availability gap, eligibility, and
scoring cadence remain experiment candidates.

