# Decision 0005: Retain CatBoost C2 as a challenger, keep LightGBM R4 as leader

**Status:** Accepted  
**Phase:** Phase 3 — Python Modeling & Controlled Experiments  
**Issue:** #51 — Train CatBoost native-categorical candidate  
**Evaluation split:** Validation only  
**Test accessed:** No

## Context

The Logistic Regression and LightGBM candidates represented categorical
features through one-hot encoding. Issue #51 tested whether CatBoost's native
categorical handling could improve future-purchase ranking while preserving the
same leakage-safe temporal protocol.

Because one visitor may appear at several weekly cutoffs, all CatBoost inputs
were ordered by `cutoff_date` and `visitor_id`, and `has_time=True` was used.
Iteration counts were selected using the final four training cutoffs, separated
from the earlier inner-fit period by one purged cutoff. The selected iteration
count was then refitted on the complete training split and evaluated once on
validation.

The locked test split was not read.

## Candidates

| Candidate | Iterations | AP | ROC AUC | Log loss | Brier | Lift@1% | Weekly min Lift@1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| CatBoost C0 native time baseline | 79 | 0.055817 | 0.928976 | 0.010742 | 0.001907 | 26.279 | 21.499 |
| CatBoost C1 depth regularized | 153 | 0.055274 | 0.930725 | 0.010681 | 0.001904 | 27.271 | 20.424 |
| CatBoost C2 Bernoulli stochastic | 137 | **0.059287** | **0.941150** | **0.010458** | **0.001901** | **27.519** | **22.574** |

All Issue #51 acceptance checks passed. Each MLflow run was recorded with
`git.dirty=false` and `test_accessed=false`.

## Benchmark comparison

| Model | AP | Lift@1% | Weekly min Lift@1% | Log loss | Brier |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.047894 | 25.287 | 23.649 | 0.010563 | 0.001913 |
| LightGBM R2 leaf constrained | 0.055201 | 29.006 | **25.799** | 0.010298 | 0.001908 |
| LightGBM R4 stochastic regularized | **0.063404** | **29.998** | 24.724 | **0.010212** | **0.001895** |
| CatBoost C2 Bernoulli stochastic | 0.059287 | 27.519 | 22.574 | 0.010458 | 0.001901 |

Relative to Logistic Regression, CatBoost C2 improved AP by 0.011392 and
Lift@1% by 2.232. Relative to LightGBM R4, it was lower by 0.004117 AP and
2.479 Lift@1%, and it also had a lower weekly minimum lift.

## Decision

1. Retain `catboost_c2_bernoulli_stochastic` as the representative CatBoost
   challenger.
2. Do not promote CatBoost C2 as the current validation leader.
3. Keep `lgbm_r4_stochastic_regularized` as the overall validation leader.
4. Keep `lgbm_r2_leaf_constrained` as the temporal-stability comparator.
5. Do not perform an unrestricted CatBoost hyperparameter search against the
   same outer validation period.
6. Keep the test split locked until the final model-selection decision is
   documented.

## Takeaways

- Native categorical handling added real signal: every CatBoost candidate
  exceeded the Logistic benchmark on pooled AP.
- Bernoulli row sampling was the strongest CatBoost design and improved every
  reported validation metric relative to the other CatBoost candidates.
- Better pooled AP did not guarantee better business ranking at the top 1% or
  better worst-week performance. AP, Lift@1%, and weekly minimum lift must all
  remain in the selection scorecard.
- CatBoost's inner `test` output was the training-period early-stopping set, not
  the locked project test split.
- Model-family diversity was useful evidence, but it did not justify promoting
  a more complex model that remained below the LightGBM leader.

## Next action

Proceed to Issue #52 and evaluate a cutoff-group ranking candidate whose
objective is more closely aligned with the weekly Top-K marketing decision.
Compare it with LightGBM R4, LightGBM R2, and CatBoost C2 on the same validation
scorecard. Do not access test.
