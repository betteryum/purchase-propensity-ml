# Phase 3A Closeout — Robustness and Uncertainty Audit

## Status

**Complete and accepted.**

Phase 3A evaluated the robustness of the already-selected
`lgbm_r4_stochastic_regularized` model without reopening model selection.

All four Phase 3A issues are closed:

| Issue | Audit | Status |
|---:|---|---|
| #56 | Purged rolling-origin temporal backtest | Closed |
| #57 | Fixed R4 random-seed stability | Closed |
| #58 | Paired visitor-cluster bootstrap | Closed |
| #59 | Predefined validation slices | Closed |

## Immutable Model Decision

Phase 3A did not change any part of the frozen Phase 3 decision.

| Property | Frozen value |
|---|---|
| Model | `lgbm_r4_stochastic_regularized` |
| Model family | LightGBM |
| Random seed | 42 |
| Trees | 168 |
| Feature representation | Mixed 7-day and 30-day history |
| Probability representation | Raw |
| Source MLflow run | `85a0150d05bf4961a892b1379bdc88b0` |
| Selection decision run | `6975f1898cd94aeaae9b142b3defc623` |
| Locked final-test run | `2163929eb79444a3907508c54be514dc` |

Every Phase 3A experiment recorded `test_accessed=false`.

The final test remained consumed and was not loaded, rescored, sliced, or used
to modify the model.

## Why Phase 3A Was Needed

Phase 3 selected R4 using one fixed temporal validation period. A single pooled
validation comparison could still conceal several risks:

1. R4 might win only during the final validation weeks.
2. Its result might depend on one favorable random seed.
3. Repeated visitor-cutoff rows might make row-level uncertainty estimates too
   optimistic.
4. Strong pooled performance might be driven by only one user segment.

Phase 3A addresses these questions separately. Acceptance depends on protocol
integrity and reproducibility, not on obtaining favorable results.

## Audit 1 — Purged Rolling-Origin Temporal Backtest

### Research question

Does frozen R4 outperform the approved Logistic benchmark across several
earlier temporal origins?

### Protocol

- Four predeclared rolling-origin folds
- Expanding historical training periods
- Two purged weekly cutoffs before every evaluation period
- Evaluation records drawn only from the original training period
- Frozen R4 seed 42 and approved Logistic benchmark
- Identical train and evaluation rows within each paired fold
- No validation or test rows used

### Results

R4 exceeded Logistic on AP, ROC AUC, Lift@1%, weekly-min Lift, log loss, and
Brier score in all four folds.

| Metric, R4 minus Logistic | Mean difference | Minimum | Maximum |
|---|---:|---:|---:|
| Average precision | +0.015706 | +0.008968 | +0.019485 |
| ROC AUC | +0.006078 | +0.004719 | +0.008623 |
| Log loss | -0.000324 | -0.000393 | -0.000230 |
| Brier score | -0.00002282 | -0.00002972 | -0.00001702 |
| Lift@1% | +3.848 | +1.168 | +6.417 |
| Weekly-min Lift@1% | +4.993 | +2.982 | +8.848 |

For log loss and Brier, negative differences favor R4.

Across fold means, R4 improved:

- average precision by 32.69%;
- Lift@1% by 12.99%;
- weekly-min Lift@1% by 19.71%;
- log loss by 3.36%;
- Brier score by 1.30%.

At the individual-week level, R4 Lift@1% was higher in 13 of 16 weeks, equal in
one week, and lower in two weeks.

### Interpretation

The selected R4 advantage was not limited to the final four-week validation
period.

The result does not prove that R4 wins every future week. The four folds share
expanding training history and are not statistically independent.

Detailed evidence:

- [Rolling-origin protocol](../issues/phase-3a/01-rolling-origin-backtest.md)
- [Rolling-origin closeout](../issues/phase-3a/01-rolling-origin-backtest-closeout.md)

## Audit 2 — Fixed R4 Random-Seed Stability

### Research question

Does the selected R4 result depend heavily on the random seed used during
stochastic LightGBM training?

### Protocol

The following five seeds were declared before execution:

| Seed |
|---:|
| 42 |
| 628 |
| 2026 |
| 3407 |
| 2027 |

Only `random_state` changed. Model parameters, preprocessing, features, train
rows, and validation rows remained fixed.

Seed 42 reproduced the selected source run within the required tolerance.

### Results

| Metric | Mean | Sample SD | Coefficient of variation |
|---|---:|---:|---:|
| Average precision | 0.064196 | 0.001000 | 1.56% |
| Lift@1% | 29.353 | 0.415 | 1.41% |
| Weekly-min Lift@1% | 22.359 | 1.594 | 7.13% |

All five seeds exceeded Logistic on pooled AP, ROC AUC, Lift@1%, log loss, and
Brier score.

However, only seed 42 exceeded Logistic on weekly-min Lift@1%.

### Interpretation

R4 pooled validation performance is stable across the five declared seeds.
Worst-week Lift is materially more seed-sensitive.

The best-performing new seed was not selected. Seed 42 remains frozen because
the purpose was robustness assessment rather than seed optimization.

Detailed evidence:

- [Seed-stability protocol](../issues/phase-3a/02-r4-seed-stability.md)
- [Seed-stability closeout](../issues/phase-3a/02-r4-seed-stability-closeout.md)

## Audit 3 — Paired Visitor-Cluster Bootstrap

### Research question

How uncertain are the observed validation differences between R4 and Logistic?

### Why visitor-level clustering matters

The validation set contains:

| Quantity | Value |
|---|---:|
| Rows | 205,112 |
| Positive labels | 403 |
| Unique visitors | 86,535 |
| Visitors appearing more than once | 64,215 |
| Maximum cutoff rows per visitor | 4 |

Approximately 74.2% of validation visitors appear at multiple cutoffs.
Independent row bootstrap would incorrectly treat those repeated rows as
independent observations.

### Protocol

- Validation data only
- Frozen R4 seed 42
- Frozen Logistic benchmark
- 2,000 paired bootstrap replicates
- Bootstrap seed 2026
- Visitor-level cluster resampling
- Identical row multiplicities for both models in every replicate
- 95% percentile intervals

### Results

| R4 minus Logistic difference | Observed | 95% percentile interval | Favorable replicate proportion |
|---|---:|---:|---:|
| Average precision | +0.015510 | [-0.000801, +0.037400] | 97.00% |
| Lift@1% | +4.710 | [+0.958, +8.577] | 99.20% |
| Log loss | -0.000350 | [-0.000515, -0.000189] | 100.00% |
| Brier score | -0.0000179 | [-0.0000381, +0.0000009] | 96.85% |
| Weekly-min Lift@1% | +1.075 | [-3.702, +9.429] | 76.45% |

For log loss and Brier, negative differences favor R4.

### Interpretation

The bootstrap provides comparatively strong support for R4's Lift@1% and log
loss advantages.

Average precision and Brier point estimates, and most bootstrap replicates,
favor R4. Their 95% intervals include zero, so the project does not claim
definitive statistical superiority for those metrics.

Weekly-min Lift has substantial uncertainty. It remains an important monitoring
metric but is not treated as a precisely estimated model advantage.

Detailed evidence:

- [Cluster-bootstrap protocol](../issues/phase-3a/03-cluster-bootstrap.md)
- [Cluster-bootstrap closeout](../issues/phase-3a/03-cluster-bootstrap-closeout.md)

## Audit 4 — Predefined Validation Slices

### Research question

Does pooled validation performance hide a model that works only for a narrow
group of visitors?

### Predefined slice families

- Previous purchase history
- Last observed device category
- Thirty-day session activity

Every validation row belongs to exactly one group within each slice family.
Empty and low-support slices are retained rather than silently removed.

### Supported slices

| Slice | Rows | Positives | R4 AP | Logistic AP | Delta AP | R4 Lift | Logistic Lift |
|---|---:|---:|---:|---:|---:|---:|---:|
| No prior purchase | 201,025 | 286 | 0.036400 | 0.033201 | +0.003199 | 26.202 | 22.359 |
| Prior purchase | 4,087 | 117 | 0.133045 | 0.096226 | +0.036819 | 10.822 | 6.660 |
| Desktop | 136,183 | 390 | 0.065158 | 0.048583 | +0.016576 | 23.553 | 19.713 |
| Exactly 1 session | 176,089 | 194 | 0.021117 | 0.016209 | +0.004908 | 25.227 | 21.108 |
| 2–3 sessions | 24,801 | 138 | 0.066540 | 0.038857 | +0.027682 | 14.386 | 12.228 |
| 4+ sessions | 4,222 | 71 | 0.166532 | 0.147472 | +0.019059 | 16.185 | 12.138 |

Within all six supported slices, R4 exceeded Logistic on every reported metric:

- average precision;
- ROC AUC;
- log loss;
- Brier score;
- Precision@1%;
- Recall@1%;
- Lift@1%.

These are descriptive slice comparisons. Separate confidence intervals were not
estimated for every slice, so the results are not presented as formal
slice-level significance tests.

### Low-support and empty slices

| Slice | Rows | Positives | Interpretation |
|---|---:|---:|---|
| Mobile | 60,996 | 13 | Insufficient positive support |
| Tablet | 7,933 | 0 | Ranking and recall metrics undefined |
| Unknown/other | 0 | 0 | Empty predefined slice retained |

Mobile AP and Lift produced different model directions, but only 13 positive
labels are available. No model winner is declared for mobile.

### Interpretation

The supported slices provide no evidence that R4's pooled advantage comes from
only one user group.

Evidence is insufficient for mobile, tablet, and unknown-device visitors. These
groups require support-aware monitoring rather than strong performance claims.

Detailed evidence:

- [Validation-slice protocol](../issues/phase-3a/04-validation-slices.md)
- [Validation-slice closeout](../issues/phase-3a/04-validation-slices-closeout.md)

## Combined Decision

Phase 3A increases confidence in the existing R4 selection but does not remove
all uncertainty.

### Evidence supporting R4

- R4 exceeded Logistic in all four rolling-origin folds.
- R4 pooled performance was stable across five seeds.
- Visitor-cluster bootstrap supported stable Lift@1% and log-loss improvements.
- R4 exceeded Logistic in every sufficiently supported predefined slice.

### Remaining uncertainty

- R4 did not win every individual week.
- Weekly-min Lift was more seed-sensitive than pooled metrics.
- The bootstrap AP interval included zero.
- The bootstrap weekly-min Lift interval was wide.
- Mobile, tablet, and unknown-device slices lacked sufficient positive support.
- The public dataset covers approximately one year, limiting long-term drift
  assessment.

### Model-governance consequence

Phase 3A does not modify:

- the selected R4 model;
- seed 42;
- 168 trees;
- the mixed 7-day and 30-day representation;
- raw probability output;
- the Phase 3 validation scorecard;
- the locked final-test estimate.

No Phase 3A result authorizes post-test tuning.

## Implications for Phase 4 Monitoring

Phase 3A directly determines what the production-style monitoring design must
check.

### Immediate batch checks without mature labels

Every scoring batch should record:

- scoring cutoff and maximum feature event date;
- input row count and distinct visitor count;
- duplicate visitor-cutoff count;
- missing-value rates;
- unknown and unseen category rates;
- feature distribution summaries;
- predicted-score distribution and quantiles;
- selected visitor counts at each campaign capacity;
- model version, source run, configuration hash, and feature-contract version;
- scoring duration and batch completion status.

### Delayed performance checks after the 14-day label window matures

After outcomes become available, every cutoff should report:

- observed purchase prevalence;
- average precision;
- ROC AUC as a secondary ranking metric;
- log loss;
- Brier score;
- Precision@K, Recall@K, and Lift@K;
- weekly-min and weekly-max Lift across reporting periods;
- performance by purchase-history, activity, and device slices.

### Support-aware slice monitoring

Every slice report must include:

- row count;
- positive count;
- prevalence;
- support status;
- reason for undefined metrics.

Low-support slices must be labeled `insufficient_support`. Empty slices must
remain visible as `empty_slice`.

The system must not generate a severe performance alert from an unstable metric
based on only a few positive outcomes.

### Alerting principles

- Pooled metrics must not replace per-cutoff monitoring.
- Drift does not automatically prove model-quality degradation.
- A single weak week does not automatically trigger retraining.
- Retraining requires mature labels and a documented review.
- A changed model requires new future-period evaluation data.
- The consumed Phase 3 test set cannot be reused as a production acceptance set.

## Final Phase 3A Conclusion

The selected R4 model has credible evidence of temporal robustness, pooled seed
stability, useful Lift@1% improvement, and performance across supported
validation slices.

The evidence is strongest for campaign ranking and log-loss improvement. It is
weaker for definitive AP superiority, worst-week stability, and low-support
device slices.

Phase 3A is therefore complete. The project should proceed to Phase 4 with the
frozen R4 artifact and monitoring requirements derived from the limitations
documented above.
