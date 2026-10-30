# Decision 0002: Deprecate the constant device-diversity feature

**Status:** Accepted  
**Date:** 2026-10-30  
**Applies to:** model-feature contract after `modeling_v1`

## Context

The Phase 3 Logistic Regression baseline included
`distinct_device_categories_30d`, defined in SQL as the number of distinct
session device categories in the point-in-time 30-day history window.

The training audit found that all 2,216,532 visitor-cutoff rows had the value
one. A source audit of `sessions_v1` found 714,167 distinct visitors, all of
which had exactly one device category across the complete source period.

The aggregation SQL was correct. The constant feature is therefore a property
of the source identity/data structure, not a point-in-time join defect.

## Options considered

1. Keep the feature permanently because it exists in the BigQuery table.
2. Delete it immediately and replace the completed baseline.
3. Preserve the completed baseline, then remove the field from the next
   versioned Python model-feature contract.

## Decision

Choose option 3.

The completed modeling_v1 baseline remains unchanged and reproducible. The
field will be excluded from the next feature-contract version. The BigQuery
column may remain available for audit history.

`last_device_category`, `mobile_sessions_30d`, and
`mobile_session_rate_30d` are not removed by this decision. Their redundancy
and incremental value must be evaluated separately.

## Consequences

- The current transformed matrix contains one all-zero column, which has no
  effect on predictions.
- The next model input will contain 24 raw predictors instead of 25 unless
  another approved feature is added.
- Future training validation will report zero-variance features before fitting.
- Project documentation must describe `visitor_id` as a visitor/client
  identity rather than a verified cross-device human identity.

## Evidence

The reproducible source query is stored in
`sql/07_audit_device_diversity.sql`.
