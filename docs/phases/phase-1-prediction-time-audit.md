# Phase 1 — Prediction-Time and Feasibility Audit

**SQL:** `sql/02_prediction_time_audit.sql`  
**Status:** Completed

## Objective

Audit the official baseline's prediction time and determine whether a
leakage-safe future-purchase dataset can be constructed with enough positive
examples.

## Official Baseline Class Balance

| Period | Session rows | Positive sessions | Positive rate |
|---|---:|---:|---:|
| Official train | 829,285 | 10,478 | 1.2635% |
| Official test | 74,368 | 1,074 | 1.4442% |

The test-period transaction-session rate is approximately 14.3% higher than the
training-period rate. Accuracy remains misleading in both periods because the
negative class dominates.

## Pageviews Audit

| Label | Session rows | Mean pageviews | Median | P90 | Maximum |
|---:|---:|---:|---:|---:|---:|
| 0 | 818,807 | 3.54 | 1 | 8 | 429 |
| 1 | 10,478 | 28.59 | 23 | 50 | 469 |

Transaction sessions contain approximately 8.1 times as many mean pageviews as
non-transaction sessions. Complete-session pageviews are therefore a strong
same-session signal.

This does not make pageviews universally invalid. Their validity depends on the
prediction time:

- Complete pageviews can be valid after a historical session is complete.
- Complete pageviews are unavailable at the start of the same session.
- Pageviews from sessions inside a future prediction window are unavailable at
  the earlier marketing cutoff.

Version 1 uses only historical pageview aggregates.

## Version 1 Prediction Contract

| Component | Definition |
|---|---|
| Entity | `fullVisitorId` |
| Scoring cadence | Weekly |
| Eligibility | At least one historical session |
| Feature interval | `[cutoff - 31 days, cutoff - 1 day)` |
| Availability gap | One calendar day |
| Label interval | `[cutoff, cutoff + 14 days)` |
| Label | At least one transaction in the label interval |
| Output | Probability ranking and Top-K list |

The one-day availability gap is a conservative implementation derived from the
legacy daily export schedule. The public data does not expose historical table-
arrival timestamps, so actual delivery delays cannot be reconstructed.

## Weekly Feasibility Results

| Measure | Result |
|---|---:|
| Weekly cutoffs | 46 |
| Total visitor-cutoff rows | 2,841,748 |
| Positive rows | 4,938 |
| Overall positive rate | 0.1738% |
| Minimum rows per cutoff | 45,312 |
| Maximum rows per cutoff | 98,816 |
| Minimum positives per cutoff | 67 |
| Maximum positives per cutoff | 203 |
| Minimum weekly positive rate | 0.1052% |
| Maximum weekly positive rate | 0.2314% |

## Feasibility Conclusion

The 30-day history, one-day availability gap, and 14-day prediction horizon
produce enough positive examples for an initial model. The resulting task is
substantially more imbalanced than the official same-session baseline.

The first model must therefore emphasize ranking and campaign-capacity metrics:

- Average precision / PR AUC
- Precision@K
- Recall@K
- Lift@K
- Log loss or Brier score for probability quality

Accuracy is retained only as a descriptive secondary metric.

## Dependence Between Weekly Rows

Weekly cutoffs combined with a 14-day label window create seven days of overlap
between adjacent label windows. The same visitor and purchase event can therefore
contribute to adjacent rows.

This is not feature leakage, but it means rows are correlated. Evaluation should
report metrics by cutoff as well as pooled metrics. A later sensitivity experiment
will compare weekly and non-overlapping 14-day cutoffs.

## Decision

Retain the 30/1/14 design for version 1 and proceed to a reproducible staging and
modeling pipeline. Window lengths and scoring cadence remain provisional and
must be tested later.

