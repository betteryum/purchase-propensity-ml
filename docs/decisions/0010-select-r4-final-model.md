# ADR 0010: Select regularized LightGBM R4 as the final model

- **Status:** Accepted
- **Date:** 2026-11-02
- **Issue:** #25

## Context

Phase 3 evaluated linear, boosted-tree, native-categorical, learning-to-rank, and
deep-learning families under the same temporal validation protocol. Separate issues
also audited feature groups, observation windows, and probability calibration.

The final selection was restricted to the previously promoted R2 and R4 LightGBM
candidates. Other model families remained visible as context but were not silently
reintroduced after their promotion gates failed.

## Decision

Select and freeze:

```text
Model: lgbm_r4_stochastic_regularized
Source MLflow run: 85a0150d05bf4961a892b1379bdc88b0
Model URI: runs:/85a0150d05bf4961a892b1379bdc88b0/model
Decision run: 6975f1898cd94aeaae9b142b3defc623
```

Representation:

- mixed 7-day and 30-day features;
- raw probability output;
- rare-category minimum frequency 500;
- `distinct_device_categories_30d` removed;
- 168 trees;
- visitor-cutoff scoring unit;
- future-14-day purchase target.

## Evidence

R4 validation performance:

| Metric | Value |
| --- | ---: |
| Average precision | 0.063404 |
| Lift@1% | 29.998 |
| Weekly-min Lift@1% | 24.724 |
| Log loss | 0.010212 |
| Brier score | 0.001895 |

R4 passed every pre-registered guardrail. R2 had the stronger weekly-min Lift but
failed the rule requiring at least 98% of the best shortlisted Lift@1%. R4 also had
materially higher AP and better probability-loss metrics.

## Why other candidates were not selected

- Logistic remained a strong benchmark but had lower AP and Lift.
- Default LightGBM was inferior to Logistic and was superseded by regularization.
- CatBoost C2 did not exceed R4.
- LambdaRank Q0 had a marginal AP advantage but materially worse Lift@1% and weekly
  stability.
- FT-Transformer did not beat R4 across three seeds.
- Symmetric 30-day features did not displace mixed 7d+30d.
- Sigmoid and isotonic calibration worsened probability quality.

## Consequences

- No additional validation tuning is permitted.
- Issue #26 must reference the frozen model and representation.
- Test remains unopened until the Issue #26 protocol is committed.
- Any post-test change creates a new future model version and cannot replace the
  one-time final estimate reported for this model.

## Test status

`test_accessed=false` for both the selected source run and the Issue #25 decision
run.
