# Phase 3A Issue #58 closeout — Paired visitor-cluster bootstrap

## Status

**Accepted.** The frozen paired visitor-cluster bootstrap completed with all
2,000 predeclared replicates, and the independent validator passed. This is a
retrospective uncertainty audit. It does not refit either model, select a new
model or seed, or alter the locked Issue #26 test result.

## Frozen protocol and provenance

- Protocol: `phase3a-paired-cluster-bootstrap-v1`
- Protocol commit: `deb4de3b97f3fac09f7439fee45942e3699b6979`
- MLflow run: `709af8f5af1d44b299f064cfa3a88803`
- R4 source run: `85a0150d05bf4961a892b1379bdc88b0`
- Logistic source run: `44c516593d2c49d398f796a8115d5c1c`
- Evaluation data: complete validation only
- Validation rows / positives: 205,112 / 403
- Unique visitors: 86,535
- Visitors represented at multiple cutoffs: 64,215
- Maximum rows per visitor: 4
- Resampling unit: `visitor_id`
- Replicates: 2,000
- Bootstrap seed: 2026
- Interval: two-sided 95% percentile interval
- Delta definition: R4 minus Logistic
- Test access: `false`
- Git state at the MLflow run: `git.dirty=false`

Approximately 74.2% of validation visitors occur at more than one cutoff, so
independent visitor-cutoff row resampling would not preserve the observed
dependence structure.

## Process acceptance evidence

The independent validator reported:

```text
Issue #58 process acceptance passed.
Exactly 2,000 paired visitor-cluster replicates were retained.
Cluster draws and sample hashes reproduced from bootstrap seed 2026.
R4 and Logistic used the same row multiplicities in every replicate.
No confidence-interval direction was required for acceptance.
No model was fit or selected.
test_accessed=false
```

Additional checks established that:

- frozen R4 and Logistic predictions reproduced their source-run metrics to
  numerical precision before resampling;
- all 205,112 paired prediction rows have unique
  `(visitor_id, cutoff_date)` keys;
- replicate IDs are exactly 0 through 1,999;
- all 2,000 sample hashes are unique and replay from seed 2026;
- every replicate draws 86,535 visitor clusters and represents all four
  validation cutoffs;
- no replicate, including unfavorable or extreme results, was discarded;
- the distribution has no missing or non-finite metric value;
- every stored delta recomputes as R4 minus Logistic;
- percentile summaries recompute from the complete distribution;
- no winner or best model was emitted;
- the MLflow run is finished, current, test-free, and contains the paired
  prediction snapshot and all required evidence artifacts.

## Source prediction reproduction

The new prediction snapshot reproduced both source artifacts. The largest
absolute discrepancy was approximately `7.1e-15`, which is floating-point
roundoff rather than substantive drift.

| Model | AP | Lift@1% | Log loss | Brier | Weekly-min Lift |
|---|---:|---:|---:|---:|---:|
| Logistic | 0.047894 | 25.287 | 0.010563 | 0.00191292 | 23.649 |
| R4 seed 42 | 0.063404 | 29.998 | 0.010212 | 0.00189498 | 24.724 |

## Bootstrap results

All intervals are paired visitor-cluster 95% percentile intervals. Positive
deltas favor R4 for AP and Lift; negative deltas favor R4 for log loss and
Brier.

| Metric | Observed delta | 2.5% | Median | 97.5% | R4-favorable fraction | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| AP | +0.015510 | -0.000801 | +0.016049 | +0.037400 | 97.00% | Direction mostly favors R4; interval narrowly crosses zero |
| Lift@1% | +4.710 | +0.958 | +4.714 | +8.577 | 99.20% | Robust R4 business-ranking advantage |
| Log loss | -0.000350 | -0.000515 | -0.000353 | -0.000189 | 100.00% | Robustly lower for R4 |
| Brier | -0.00001793 | -0.00003806 | -0.00001788 | +0.00000094 | 96.85% | Small improvement; interval narrowly crosses zero |
| Weekly-min Lift | +1.075 | -3.702 | +2.569 | +9.429 | 76.45% | Exploratory and highly uncertain |

Relative to Logistic's observed point estimate, R4 improves AP by 32.38% and
Lift@1% by 18.63%, lowers log loss by 3.32%, lowers Brier by 0.94%, and raises
weekly-min Lift by 4.55%.

## Interpretation

### Capacity-constrained ranking

Lift@1% is the primary operational result. The observed R4-minus-Logistic
difference is +4.710, and the complete 95% percentile interval is positive
([+0.958, +8.577]). R4 has higher Lift@1% in 99.2% of the 2,000 paired cluster
replicates.

This supports the claim that R4's advantage for a capacity-constrained top-1%
marketing list is robust to visitor-level resampling uncertainty in the current
validation population.

### Probability loss

Log loss is lower for R4 in every replicate, with a 95% interval entirely below
zero. The ranking gain therefore does not require a trade-off in overall log
probability quality.

Brier improvement is much smaller. Although 96.85% of replicates favor R4, the
upper endpoint is slightly positive. The audit supports a favorable Brier point
estimate, not a strong two-sided 95% superiority claim.

### Average precision

R4's AP point estimate is 0.015510 higher, and 97% of replicates have positive
AP delta. However, the lower 2.5th percentile is -0.000801. A two-sided 95%
interval therefore narrowly includes zero.

The correct statement is that AP strongly tends to favor R4 under visitor
resampling but retains boundary-level sampling uncertainty. An interval
containing zero does not prove the models equivalent.

### Worst-week performance

Weekly-min Lift is explicitly exploratory. Its interval is wide and crosses
zero substantially. Only 76.45% of replicates favor R4. This does not support a
robust claim that R4 improves the worst validation week.

This limitation is consistent with Issue #57: seed 42 was the only one of five
R4 seeds whose weekly-min Lift exceeded Logistic. Pooled top-1% performance is
robust, while worst-week performance remains sensitive to both seed and visitor
sampling.

## Claims supported

- R4 has a robust validation Lift@1% advantage over Logistic under paired
  visitor-cluster resampling.
- R4 has robustly lower validation log loss.
- AP and Brier usually favor R4, but their two-sided 95% percentile intervals
  narrowly include zero.
- Worst-week Lift remains an unresolved robustness limitation.
- Treating repeated visitor-cutoff rows as independent would be inappropriate
  for this uncertainty audit.

## Claims not supported

- R4 is proven better on every metric.
- AP or Brier superiority is established by a two-sided 95% interval excluding
  zero.
- An interval containing zero proves model equivalence.
- R4 is guaranteed to beat Logistic in every future week.
- The bootstrap measures future time drift, causal marketing uplift, or
  uncertainty in the locked test estimate.
- The result justifies changing the model, seed, threshold, calibration, or
  feature representation.

## Decision and close rationale

Issue #58 is accepted because the frozen protocol completed without fitting or
test access, all paired visitor clusters and all 2,000 replicates were retained,
the complete distribution and prediction snapshot are reproducible, and the
independent validator passed without a performance-direction gate.

The substantive result strengthens the business case for the existing R4
selection while making its limits explicit:

> Across 2,000 paired visitor-cluster bootstrap replicates, R4 showed robust
> improvements over Logistic in Lift@1% and log loss. AP and Brier generally
> favored R4, but their two-sided 95% percentile intervals narrowly crossed
> zero. Exploratory weekly-min Lift remained highly uncertain.

The selected model and locked test evidence remain unchanged:

```text
Final selected model: lgbm_r4_stochastic_regularized
Final selected seed: 42
Locked final-test AP: 0.053201
Locked final-test Lift@1%: 29.198
Locked final-test run: 2163929eb79444a3907508c54be514dc
```

Issue #58 may close after the five generated evidence files and this closeout
document are committed and pushed.
