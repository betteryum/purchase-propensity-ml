# Decision 0004: Shortlist regularized LightGBM candidates

## Status

Accepted after Issue #50 validation experiments.

## Context

The fixed default LightGBM underperformed Logistic Regression. Issue #50
tested whether internally selected boosting rounds, leaf constraints, L1/L2,
row and column sampling, and moderate positive-class weighting could improve
temporal validation performance under the shared probability and Top-K
protocol.

## Decision

Use `lgbm_r4_stochastic_regularized` as the current validation leader and keep
`lgbm_r2_leaf_constrained` as the stability-oriented comparator.

R4 configuration:

- 168 trees selected by train-internal temporal early stopping;
- learning rate 0.05;
- 15 leaves and maximum depth 5;
- minimum 500 rows per leaf and minimum child weight 1.0;
- L1 0.5 and L2 5.0;
- row sampling 0.8 with frequency 1;
- column sampling 0.8;
- no class weighting;
- 24 raw predictors and rare-category grouping at 500 rows.

R2 is retained because its minimum weekly Lift@1% (`25.799`) was higher than
R4 (`24.724`), even though R4 produced the strongest pooled results.

## Evidence

Compared with Logistic, R4 changed:

- AP: `0.047894` to `0.063404` (`+0.015510`, approximately `+32.4%`);
- ROC AUC: `0.940923` to `0.946933`;
- log loss: `0.010563` to `0.010212`;
- Brier: `0.001913` to `0.001895`;
- expected Lift@1%: `25.287` to `29.998`;
- minimum weekly Lift@1%: `23.649` to `24.724`.

R2 produced AP `0.055201`, Lift@1% `29.006`, and the strongest minimum weekly
Lift@1% at `25.799`.

R5 weighting was rejected because AP fell to `0.040748`, log loss rose to
`0.049211`, and Brier rose to `0.010082`. Its high top-1% Lift did not offset
its weaker broader ranking and severely degraded probability quality.

## Consequences

- R4 becomes the model to beat in Issues #51–#53.
- R2 is retained for temporal-stability comparison, not as the current leader.
- Calibration will later be assessed only for shortlisted models.
- No conclusion is based on the locked test set.
- Feature importance remains diagnostic and is not interpreted causally.
