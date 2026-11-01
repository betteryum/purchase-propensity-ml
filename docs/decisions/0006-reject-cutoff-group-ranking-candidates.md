# Decision 0006: Reject cutoff-group ranking candidates

**Status:** Accepted  
**Phase:** Phase 3 — Python Modeling & Controlled Experiments  
**Issue:** #52 — Train cutoff-group ranking candidate  
**Evaluation split:** Validation only  
**Test accessed:** No

## Context

The production action ranks eligible visitors separately at each weekly cutoff
and selects a limited Top-1% marketing list. Issue #52 tested whether a
learning-to-rank objective aligned more directly with this action than the
binary classification objectives used by the existing candidates.

LightGBM limits one ranking query to 10,000 rows, while the project contains
approximately 45,000–99,000 visitor rows per weekly cutoff. Training therefore
used deterministic, label-free visitor-hash chunks of at most 10,000 rows
inside each cutoff. Early stopping and final business evaluation reconstructed
the complete weekly cutoff boundaries. This approximation and both debugging
incidents are documented in `docs/phases/phase-3-ranking.md`.

The locked test split was not read.

## Validation results

| Model | Trees | Pooled AP | Macro weekly AP | ROC AUC | Precision@1% | Recall@1% | Lift@1% | Weekly min Lift@1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rank Q0 LambdaRank | 80 | **0.063596** | **0.073384** | 0.941018 | 0.051632 | 0.263027 | 26.279 | 20.424 |
| Rank Q1 Rank-XENDCG | 1 | 0.001965 | 0.001968 | 0.500000 | 0.001965 | 0.010009 | 1.000 | 1.000 |

All mechanical Issue #52 acceptance checks passed. Both MLflow runs were
recorded with clean Git state and without test access.

## Benchmark comparison

| Model | AP | Lift@1% | Weekly min Lift@1% | Role |
|---|---:|---:|---:|---|
| LightGBM R4 stochastic regularized | 0.063404 | **29.998** | 24.724 | current leader |
| LightGBM R2 leaf constrained | 0.055201 | 29.006 | **25.799** | stability comparator |
| CatBoost C2 Bernoulli stochastic | 0.059287 | 27.519 | 22.574 | native-category challenger |
| Rank Q0 LambdaRank | **0.063596** | 26.279 | 20.424 | ranking candidate |

Relative to R4, Q0 changed:

- pooled AP: `+0.000192` (approximately `+0.3%`);
- Lift@1%: `-3.719` (approximately `-12.4%`);
- weekly minimum Lift@1%: `-4.300` (approximately `-17.4%`);
- ROC AUC: `0.946933` to `0.941018`.

The tiny pooled AP increase does not compensate for the deterioration in the
actual weekly Top-1% marketing objective. Pooled AP is also secondary for a
ranker because raw ranking margins are optimized within queries and need not be
on an identical scale across weeks.

Q1 was degenerate under this protocol. Its AP equaled validation prevalence,
ROC AUC was 0.5, Lift@1% was 1.0, and early stopping selected one tree. These
values indicate no useful ordering signal; Q1 is rejected rather than promoted
or repeatedly tuned against the same outer validation period.

## Decision

1. Reject both Issue #52 learning-to-rank candidates.
2. Keep `lgbm_r4_stochastic_regularized` as the overall validation leader.
3. Keep `lgbm_r2_leaf_constrained` as the temporal-stability comparator.
4. Keep `catboost_c2_bernoulli_stochastic` as the native-category challenger.
5. Do not treat Q0's `+0.000192` pooled AP change as a model-selection win.
6. Do not report ranking margins as purchase probabilities or calculate log
   loss and Brier score from them.
7. Do not continue unrestricted ranking-objective tuning on the same outer
   validation period.
8. Keep the test split locked.

## Takeaways

- Matching the training objective to the business action is a hypothesis, not
  a guarantee of better business performance.
- The predeclared primary metric prevented a misleading decision: Q0 had the
  highest pooled AP by a negligible amount but substantially worse Lift@1%.
- Large weekly candidate pools exposed a real LightGBM constraint. The
  deterministic micro-query workaround was leakage-safe but changed the
  learning problem from full-week pairwise comparisons to within-chunk
  comparisons, which may have limited the benefit of LambdaRank.
- A mechanically valid experiment can produce a failed model. Q1's random-level
  result is negative evidence, not a reason to hide the run.
- Integration tests are necessary around third-party model interfaces; unit
  tests alone did not catch the initial sparse validation-matrix misuse.

## Next action

Do not add either ranker to the final shortlist. Proceed to the remaining Phase
3 challenger only if it answers a distinct predeclared question. Continue to
reserve the locked test set until the final model-selection decision is written.
