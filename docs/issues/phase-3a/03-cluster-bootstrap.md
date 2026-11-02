# Quantify paired model uncertainty with visitor-cluster bootstrap

## Purpose

Quantify uncertainty in the validation differences between frozen R4 and the
approved Logistic baseline while respecting repeated visitor-cutoff rows.

## Locked protocol

- Data: complete Phase 3 validation split only.
- Predictions: fixed R4 seed-42 and fixed Logistic artifacts; prediction only, no fit.
- Pairing key: `(visitor_id, cutoff_date)` with identical labels and row order after join.
- Resampling unit: `visitor_id`; retain all cutoff rows belonging to each sampled visitor.
- Resamples: 2,000.
- Bootstrap seed: 2026.
- Interval: two-sided 95% percentile interval.
- Metrics: paired delta AP, delta Lift@1%, delta log loss and delta Brier.
- Weekly-min Lift difference is exploratory and must be labelled as such.
- Test access: forbidden.

When a visitor cluster is sampled more than once, create a unique bootstrap
replicate identifier so duplicated clusters remain distinct scoring occasions.

## Required outputs

- Observed R4, Logistic and paired-delta metrics.
- 2.5th, 50th and 97.5th percentiles for every paired delta.
- Fraction of bootstrap deltas above zero, reported descriptively.
- Distribution CSV or Parquet with all 2,000 replicates.
- Compact JSON summary and reproducible plot.

## Deliverables

- Versioned bootstrap configuration.
- Prediction-alignment and cluster-resampling implementation.
- Tests for pairing, cluster integrity, reproducibility and duplicate-cluster handling.
- MLflow audit run tagged `experiment_family=paired_cluster_bootstrap`,
  `test_accessed=false`, and Git metadata.
- Documentation that distinguishes point estimate, interval and practical meaning.

## Acceptance criteria

- [ ] R4 and Logistic predictions align one-to-one on every visitor-cutoff and label.
- [ ] No model or preprocessor is fit during bootstrap execution.
- [ ] Resampling occurs by visitor cluster, not independent rows.
- [ ] Exactly 2,000 successful replicates are retained.
- [ ] Re-running with seed 2026 reproduces the saved summary within numerical tolerance.
- [ ] AP, Lift@1%, log loss and Brier deltas use the same sampled rows for both models.
- [ ] Interval endpoints and the fraction above zero are computed from all replicates.
- [ ] The report does not require intervals to exclude zero.
- [ ] If an interval includes zero, the conclusion explicitly states the uncertainty.
- [ ] MLflow stores configuration, summary and distribution artifacts.
- [ ] No test data or final-test predictions are read.
- [ ] Results cannot change the frozen final model or final-test result.

## Non-acceptance triggers

- Independent row bootstrap that treats repeated visitor rows as independent.
- Separate resamples for R4 and Logistic.
- Dropping unfavorable replicates or changing the seed/resample count after inspection.
- Treating an interval containing zero as proof of equivalence.
