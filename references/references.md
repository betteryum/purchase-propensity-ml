# References

This file records external sources used to understand the data, reproduce the
baseline, and make project decisions.

## Source Quality Order

1. Official dataset schema
2. Official product or library documentation
3. Official company examples
4. Credible open-source implementations
5. Our controlled experiments
6. AI assistance for explanation, review, and debugging

## Phase 1 References

| Source | Type | Used For | Status | Notes |
|---|---|---|---|---|
| [BigQuery ML purchase prediction tutorial](https://cloud.google.com/bigquery/docs/create-machine-learning-model) | Official documentation | Official baseline | Reviewed | Reproduced, then audited against the forward-looking decision contract |
| [Google Analytics BigQuery Export schema](https://support.google.com/analytics/answer/7029846) | Official schema | Field definitions | Reviewed | Used to define session, visitor, traffic, device, geography, and transaction fields |

## Reading Notes

### BigQuery ML Purchase Prediction Tutorial

**Date reviewed:** 2026-10-27

**Relevant sections:**

- Session-level logistic-regression example, feature construction, training,
  evaluation, and prediction queries.

**Main findings:**

- The tutorial is a useful reproducible baseline, but its session-level target
  does not answer the project's forward-looking weekly visitor-ranking question.
- The project therefore retained the official baseline as evidence and replaced
  its decision contract with leakage-safe visitor-cutoff rows.

**Questions:**

- Which fields would be available before a weekly scoring cutoff, and how should
  delayed export availability be represented?

### Google Analytics Export Schema

**Date reviewed:** 2026-10-27

**Relevant fields:**

- `fullVisitorId`, `visitId`, `visitStartTime`, `date`, `totals`, `hits`,
  `trafficSource`, `device`, and `geoNetwork`.

**Main findings:**

- The export is session-oriented and nested; project features must be aggregated
  to visitor-cutoff rows using explicit event-time boundaries.
- `fullVisitorId` identifies an anonymous browser rather than a verified person,
  so cross-device and household interpretations are not supported.

**Questions:**

- How should daily export timing, missing fields, nested records, and category
  levels be validated before training and scoring?

## Reference Rules

- Every important field definition should cite the official schema.
- Every copied or adapted implementation should link to its source.
- Official code should be understood before modification.
- AI-generated explanations are not treated as primary evidence.
- Project decisions should include evidence and consequences.
