# ADR 0008: Retain mixed 7+30-day observation features

## Status

Accepted after Issue #23 validation; test remains locked.

## Context

The production-style question was whether a uniform 7-, 14-, or 30-day
history should replace the existing representation, which combines two
seven-day recency fields with a richer 30-day history. Direct column deletion
would have confounded window length with feature availability, so Issue #23
constructed the same 17 numeric and 6 categorical feature definitions for all
three pure windows. Each model used the LightGBM R4 learner, identical
visitor-cutoffs and labels, train-internal temporal early stopping, and the
same validation metrics.

The decision threshold was registered before results: a pure window had to
improve AP by at least `0.001`, lose no more than `0.5` Lift@1%, and lose no
more than `1.0` minimum weekly Lift relative to mixed R4.

## Evidence

| Representation | AP | Lift@1% | Weekly minimum Lift | History coverage |
|---|---:|---:|---:|---:|
| 7-day only | 0.035171 | 19.585 | 13.975 | 0.238855 |
| 14-day only | 0.044680 | 24.296 | 18.275 | 0.470499 |
| 30-day only | 0.062940 | **30.494** | 23.649 | 1.000000 |
| Mixed 7+30 R4 | **0.063404** | 29.998 | **24.724** | 1.000000 for 30-day eligibility |

Thirty days was the best pure window. Relative to mixed R4, it changed AP by
`-0.000464`, Lift@1% by `+0.496`, and minimum weekly Lift by `-1.075`.
Consequently it did not meet the AP-improvement requirement and narrowly
exceeded the allowed weekly-stability loss.

## Decision

Retain `lgbm_r4_stochastic_regularized` and its mixed 7+30-day feature
representation. Carry it forward to probability calibration and the final
validation scorecard. Preserve the 30-day-only run as the strongest pure
window comparator.

## Interpretation

The fixed scoring population is defined by 30-day history. Only 23.9% has
activity in the most recent seven days and 47.0% in the most recent fourteen
days, so short windows leave most otherwise eligible visitors with no recent
behavior. Long history is necessary for signal coverage. The small AP and
weekly-stability advantage of mixed R4 indicates that explicit recent
sessions/pageviews still add useful information on top of that long history.

This is a predictive representation decision, not evidence that recent
activity causes purchase.

## Consequences

- No additional observation-window tuning is authorized in Phase 3.
- Test remains unopened.
- Calibration must use the mixed R4 candidate, with other already shortlisted
  families included only according to the validation scorecard protocol.
- Future production work may reconsider eligibility and window length if data
  availability or campaign cadence changes.
