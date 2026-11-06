# ADR 001 — Weekly Visitor-Cutoff Future-Purchase Prediction

**Status:** Accepted
**Originally proposed:** Phase 1
**Finalized:** Phase 2
**Documentation consolidated:** 2026-11-06

## Context

The public Google Analytics sample permits several prediction problems:

1. detect whether the current session contains a transaction;
2. predict whether a visitor will purchase during a future period;
3. rank visitors without defining a probability target.

The official BigQuery ML tutorial follows the first formulation. It is useful
as a baseline, but it may use behavior from the same session as the purchase.
That does not match the intended pre-purchase marketing decision.

## Decision

Use weekly future-purchase propensity at the visitor-cutoff level.

One row represents:

`visitor_id × cutoff_date`

For a Monday cutoff `t`:

| Component | Accepted definition |
|---|---|
| Scoring cadence | Weekly |
| Core history | 30 days |
| Feature interval | `[t - 31 days, t - 1 day)` |
| Availability gap | One day |
| Latest included day | Saturday |
| Label interval | `[t, t + 14 days)` |
| Target | At least one transaction in the label interval |
| Eligibility | At least one session in permitted history |

A visitor may appear at multiple cutoffs. Each row uses only information
available before its own cutoff. Prior purchasers remain eligible.

## Identity Semantics

`fullVisitorId` is a browser-derived identifier, not a verified person or
durable customer identity.

The session identifier was rebuilt after the initial visitor-plus-visit-ID
assumption produced collisions. The corrected session table was validated at
one unique identifier per staged session row.

## Availability Assumption

Daily Google Analytics export tables are produced after a day completes and
may continue updating during processing. The public documentation does not
establish a contractual one-day SLA for this sample.

The project therefore uses a conservative one-day gap. This is an engineering
assumption, not a dataset requirement.

## Rationale

This decision:

- represents a plausible weekly marketing workflow;
- separates feature time from outcome time;
- supports point-in-time leakage checks;
- permits temporal validation and purge intervals;
- preserves a probability target;
- supports Precision@K, Recall@K, and Lift@K;
- avoids presenting same-session detection as future prediction.

## Alternatives Rejected

### Current-session transaction classification

Rejected as the main project problem because it does not represent a future
intervention point.

### Daily scoring

Not adopted for version 1 because weekly scoring provides a clearer temporal
and operational contract.

### No availability gap

Rejected because it assumes that the latest daily table is complete at scoring
time.

### Excluding all prior purchasers

Rejected because repeat-purchase propensity is part of the defined population.

## Consequences and Limitations

- Repeated visitor-cutoff rows are statistically dependent.
- Neighboring observation and label windows overlap.
- Browser identifiers may split or merge real-world identities.
- The model estimates propensity, not incremental campaign response.
- The one-day gap remains an engineering assumption.
- The 14-day horizon and weekly cadence are business-design choices.

## Sensitivity Evidence

Symmetric 7-day, 14-day, and 30-day histories were compared. The 30-day
alternative was strongest among the symmetric windows, while the mixed 7-day
and 30-day representation retained slightly better validation evidence.

Phase 3A evaluated rolling-origin performance, random-seed stability,
visitor-cluster bootstrap uncertainty, and predefined slices. These checks did
not require changing the prediction contract.

## Revisit Triggers

Create a new ADR and contract version if:

- source availability changes;
- campaign cadence or capacity changes;
- a durable customer identity becomes available;
- the objective changes from propensity to incremental response;
- a different label horizon is required.

The consumed final-test result is not a valid reason to revise this decision.

## Canonical References

- [Prediction contract](../prediction_contract.md)
- [Prediction-time audit](../phases/phase-1-prediction-time-audit.md)
- [Leakage audit](../leakage_audit.md)
- [Modeling data dictionary](../modeling_data_dictionary.md)
- [Feature contract](../../configs/feature_contract.yaml)
- [Experiment-selection ledger](../phases/phase-3-experiment-selection-ledger.md)
- [Phase 3A closeout](../phases/phase-3a-closeout.md)
