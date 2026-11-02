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

## Frozen implementation clarifications

- Row-level predictions are generated once from the approved Logistic MLflow
  artifact and selected R4 seed-42 MLflow artifact. No estimator or
  preprocessor is fit.
- Both prediction vectors must reproduce their existing source-run validation
  metrics before resampling starts.
- Cluster sampling draws the original number of unique visitors with
  replacement. All cutoff rows for a selected visitor receive the same integer
  multiplicity.
- Integer multiplicity weighting is the computational representation of
  physically repeating a sampled cluster with unique occurrence IDs. Tests
  must demonstrate metric equivalence to physical expansion.
- Every replicate records a hash of its cluster multiplicity vector. The
  validator replays all hashes from seed 2026.
- All deltas are `R4 - Logistic`. Positive deltas favor R4 for AP and Lift;
  negative deltas favor R4 for log loss and Brier.
- `fraction_delta_gt_zero` is always reported. A separate direction-aware
  favorable fraction may also be reported to prevent loss-direction errors.
- Percentile calculations use all 2,000 replicates and linear quantile
  interpolation. No replicate may be retried or silently discarded.

## Method references

- Efron (1979), “Bootstrap Methods: Another Look at the Jackknife,”
  <https://doi.org/10.1214/aos/1176344552>
- Field and Welsh (2007), “Bootstrapping Clustered Data,”
  <https://doi.org/10.1111/j.1467-9868.2007.00593.x>
- Rifkin and Klautau (2004), paired classifier bootstrap in Appendix A,
  <https://www.jmlr.org/papers/volume5/rifkin04a/rifkin04a.pdf>
- SciPy bootstrap reference for paired resampling and percentile intervals,
  <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html>
