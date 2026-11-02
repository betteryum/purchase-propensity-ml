## Issue #23 closeout

Completed the preregistered symmetric observation-window study using the same
visitor-cutoffs, future-14-day label, temporal split, R4 learner, and
validation scorecard. BigQuery Sandbox inputs were generated through read-only
parameterized queries; test and purged data remained inaccessible.

### Results

| Window | AP | Lift@1% | Weekly minimum Lift | History coverage |
|---|---:|---:|---:|---:|
| 7 days | 0.035171 | 19.585 | 13.975 | 0.238855 |
| 14 days | 0.044680 | 24.296 | 18.275 | 0.470499 |
| 30 days | 0.062940 | 30.494 | 23.649 | 1.000000 |
| Mixed 7+30 R4 | 0.063404 | 29.998 | 24.724 | 1.000000 for 30-day eligibility |

Thirty days was the best pure window, but it did not satisfy the locked
replacement rule: AP was `0.000464` below mixed R4 and minimum weekly Lift was
`1.075` lower. The slight pooled Lift@1% improvement (`+0.496`) was not enough
to override the primary metric and stability guardrail.

### Decision

Retain `lgbm_r4_stochastic_regularized` with mixed 7+30-day inputs. Long
history is necessary for coverage, while explicit seven-day recency provides
a small AP and weekly-stability benefit. No test data was accessed.

Acceptance command passed:

```text
Issue #23 acceptance checks passed
Adopt symmetric window: False
Selected representation: lgbm_r4_stochastic_regularized
```

Detailed evidence is recorded in:

- `docs/phases/phase-3-observation-windows.md`
- `docs/decisions/0008-retain-mixed-observation-window.md`
- MLflow experiment `purchase-propensity-phase3-validation`
