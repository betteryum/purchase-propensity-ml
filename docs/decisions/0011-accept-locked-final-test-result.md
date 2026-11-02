# ADR 0011 — Accept the locked R4 final-test result

- **Status:** Accepted
- **Date:** 2026-11-02
- **Issue:** #26

## Context

Issue #25 selected `lgbm_r4_stochastic_regularized` using validation only. Issue
#26 precommitted the exact source run, selection run, feature representation,
raw probability output, expected test structure, metrics, and one-time access
policy before test materialization.

The exact train-only model artifact was then scored once on the later temporal
test period. No refit or post-test model choice occurred.

## Decision

Accept run `2163929eb79444a3907508c54be514dc` as the unique Phase 3 final-test
estimate. Retain the result even though some metrics deteriorated relative to
validation. Mark the test set consumed and prohibit further tuning or rescoring.

## Evidence

- AP: 0.053201
- ROC AUC: 0.950665
- log loss: 0.010915
- Brier score: 0.002063
- Precision@1%: 0.062114
- Recall@1%: 0.292196
- Lift@1%: 29.198
- weekly minimum Lift@1%: 20.146
- receipt attempt: 1
- scoring worktree: clean
- integrity validator: passed

## Interpretation

The model remains useful for a capacity-constrained marketing workflow: the top
1% captures about 29.2% of all future purchasers and has roughly 29.2 times the
random-targeting concentration. However, AP declines 16.09%, log loss worsens
6.88%, Brier worsens 8.87%, and worst-week Lift@1% declines 18.52%. The test therefore
supports deployment consideration with monitoring, not an assumption of uniform
week-to-week performance.

ROC AUC improves slightly while AP and probability-quality metrics worsen. This
is not contradictory: ROC AUC summarizes pairwise ranking across all thresholds,
whereas AP is more sensitive to positive retrieval under severe class imbalance.

The selected model's improvement over baselines was established on validation,
before test access. Relative to Logistic Regression, R4 improved validation AP by
32.38%, Lift@1% by 18.63%, weekly-min Lift@1% by 4.54%, and log loss by 3.32%.
Relative to the Dummy prior, it achieved 32.27 times the AP and 30.00 times the
Lift@1%.

No rejected candidate was scored on test. That restriction preserves test as a
confirmation set rather than a second validation leaderboard. Consequently, the
final report compares R4 with random targeting on test and compares model families
only on validation; it does not claim an unobserved test-set advantage over the
Logistic, CatBoost, ranking, or deep-learning challengers.

## Consequences

1. Phase 3 model development is complete.
2. The test set may not be used again for model selection.
3. A train+validation deployment refit, if created, is a new Phase 4 artifact and
   must not overwrite this final-test estimate.
4. Production design should monitor campaign Lift@K, AP, calibration, prevalence,
   and per-cutoff stability.
5. Future model revisions require fresh later-period evaluation data.
