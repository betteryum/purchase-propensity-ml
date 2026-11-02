# Phase 3A Issue #58 — Paired visitor-cluster bootstrap

## Status and decision boundary

This issue quantifies sampling uncertainty in the validation differences
between the already-selected R4 seed-42 model and the approved Logistic
baseline. It is a retrospective uncertainty audit, not a model-selection or
retraining exercise.

The protocol is frozen before prediction scoring or resampling. Acceptance is
based on prediction identity, cluster integrity, pairing, complete retention of
2,000 replicates, correct percentile calculations, MLflow evidence, and no test
access. Confidence intervals are not required to exclude zero.

R4 seed 42 remains selected regardless of the bootstrap result. The locked
Issue #26 test result cannot be loaded, rescored, sliced, or changed.

## Research question

> After accounting for repeated visitor-cutoff rows, how uncertain are the
> validation metric differences between frozen R4 seed 42 and frozen Logistic?

The validation unit is a visitor at a weekly cutoff. The same visitor can occur
at more than one cutoff, so those rows are not independent observations. An
independent row bootstrap would break that dependence and generally understate
uncertainty. This audit samples complete visitor clusters instead.

## Frozen protocol

| Component | Frozen value |
|---|---|
| Data | Complete validation only |
| R4 source run | `85a0150d05bf4961a892b1379bdc88b0` |
| R4 seed | 42 |
| Logistic source run | `44c516593d2c49d398f796a8115d5c1c` |
| Resampling unit | `visitor_id` |
| Replicates | 2,000 |
| Bootstrap seed | 2026 |
| Interval | Two-sided 95% percentile |
| Delta | R4 minus Logistic |
| Business capacity | Top 1% within each cutoff |
| Test access | Forbidden |

Required deltas are AP, Lift@1%, log loss, and Brier score. Weekly-min
Lift@1% is retained as explicitly exploratory evidence.

## Frozen predictions: score once, never fit

The repository does not contain committed row-level predictions for the
selected R4 and approved Logistic artifacts. The runner therefore creates a
new validation-only paired prediction snapshot by:

1. loading the complete validation rows through the train-validation-only
   manifest;
2. downloading the two hash- and run-ID-pinned model artifacts from the local
   MLflow store;
3. calling `predict_proba` exactly once for each model;
4. aligning both probabilities to the same
   `(visitor_id, cutoff_date, target)` rows;
5. recomputing the five audited metrics;
6. requiring both models to reproduce their existing source-run validation
   evidence within absolute tolerance `1e-12` or relative tolerance `1e-10`;
7. hashing and storing the paired snapshot as an MLflow artifact.

No estimator or preprocessor is fit. If either source metric fails to
reproduce, execution stops before bootstrap inference.

## Cluster resampling and model pairing

Let the validation data contain `G` unique visitors. For every replicate:

1. draw `G` visitor indices with replacement from the original `G` visitors;
2. convert those draws into an integer multiplicity for each visitor;
3. give every row belonging to that visitor the same multiplicity;
4. apply that one multiplicity vector to the target, R4 score, and Logistic
   score arrays;
5. calculate both models and their difference on the same weighted rows.

If one visitor is selected three times, all of that visitor's cutoff rows are
present three times. The implementation uses integer multiplicity weights
rather than allocating three physical copies. Unit tests prove that this gives
the same AP, log loss, Brier, tie-aware Lift@1%, and weekly-min Lift as physical
cluster expansion with unique occurrence IDs.

Every replicate stores a SHA-256 hash of its full cluster multiplicity vector.
The independent validator recreates all 2,000 samples from seed 2026 and checks
their hashes, selected-cluster counts, expanded row counts, and expanded
positive counts. This guards against accidental row bootstrap, separate model
samples, or skipped replicates.

## Metric definitions and direction

All differences are:

```text
delta = metric(R4) - metric(Logistic)
```

| Metric | R4-favorable direction |
|---|---|
| AP | delta > 0 |
| Lift@1% | delta > 0 |
| Log loss | delta < 0 |
| Brier score | delta < 0 |
| Weekly-min Lift@1% | delta > 0; exploratory |

The required `fraction_delta_gt_zero` is reported for every metric. The report
also records a direction-aware `favorable_fraction`; this prevents a positive
loss difference from being mislabelled as favorable to R4.

AP is computed from weighted score groups and is exactly equivalent to
physically duplicated rows. Log loss and Brier are multiplicity-weighted means.
Lift is recomputed at 1% of each replicate's own expanded cutoff size, using the
project's frozen tie-aware boundary policy. Pooled Lift aggregates expected
true positives and random-baseline expected positives across cutoffs.

## Percentile interval

For each delta, the complete 2,000-value distribution is retained. The report
contains:

- observed, unresampled R4-minus-Logistic difference;
- 2.5th percentile;
- median;
- 97.5th percentile;
- fraction of deltas greater than zero;
- direction-aware favorable fraction.

Percentiles use NumPy's linear quantile interpolation. The method is not changed
after results are observed. A percentile interval containing zero means the
point estimate favors one model but the current validation data leave material
sampling uncertainty. It does not prove model equivalence.

## Output files

Generated under `reports/phase3a/`:

- `paired_cluster_bootstrap_distribution.csv`: exactly 2,000 replicates,
  sample hashes, diagnostics, both model values, and paired deltas;
- `paired_cluster_bootstrap_summary.json`: observed differences, intervals,
  medians, and directional proportions;
- `paired_cluster_bootstrap_observed.json`: prediction identities, source
  reproduction, population counts, and observed metrics;
- `paired_cluster_bootstrap_plot.png`: five complete delta distributions;
- `paired_cluster_bootstrap_registry.json`: exact MLflow run and fingerprint.

The validation prediction snapshot is stored in MLflow as compressed Parquet,
not committed as another large repository data file.

## MLflow evidence

One independent audit run is recorded in
`purchase-propensity-phase3-validation` with:

- `phase=phase-3a`;
- `experiment_family=paired_cluster_bootstrap`;
- `test_accessed=false`;
- `selection_eligible=false`;
- `may_change_final_selection=false`;
- `record_status=current`;
- `git.commit` and `git.dirty=false`;
- source model run IDs;
- protocol, manifest, contract, scorecard, and prediction identities;
- all five report artifacts, prediction snapshot, config, manifest, contract,
  and source scorecard.

A semantic fingerprint prevents duplicate current evidence for the same frozen
protocol and source identities.

## Process acceptance

Issue #58 passes only if all of the following are true:

- only validation rows are loaded;
- R4 and Logistic source artifacts match the frozen run IDs;
- neither source run reports test access or dirty Git state;
- no `fit` call exists in the runner;
- both prediction vectors align one-to-one to all 205,112 validation rows and
  403 positives;
- both recomputed source metrics pass the frozen tolerance;
- `visitor_id` is the resampling unit;
- every visitor's cutoff rows receive one common multiplicity;
- both models use the same multiplicity vector in every replicate;
- exactly 2,000 ordered replicates are retained;
- all 2,000 cluster-sample hashes replay from seed 2026;
- all five distribution columns are finite and deltas recompute exactly;
- percentile summaries recompute from the complete distribution;
- the exploratory weekly-min result is clearly labelled;
- exactly one finished current MLflow run and all required artifacts exist;
- no winner or best model is selected;
- `test_accessed=false` throughout.

## Valid outcomes

All of these outcomes can pass:

- every required interval excludes zero in R4's favorable direction;
- one or more intervals contain zero;
- AP favors R4 while Lift remains uncertain;
- probability losses and ranking metrics disagree;
- exploratory weekly-min Lift is highly uncertain;
- a directional proportion is near 0.5;
- the observed point difference is near one interval endpoint.

Acceptance never depends on favorable performance.

## Non-acceptance triggers

- independent visitor-cutoff row resampling;
- separately resampling R4 and Logistic;
- fitting either model, preprocessor, calibrator, or threshold;
- dropping failed, unfavorable, or extreme replicates;
- rerunning with a different seed or replicate count after inspecting results;
- switching interval methods after inspecting results;
- treating an interval containing zero as proof of equality;
- any access to test data or test predictions;
- using the result to change seed 42 or the final model.

## References

- Efron, B. (1979), “Bootstrap Methods: Another Look at the Jackknife,”
  *The Annals of Statistics*, 7(1), 1–26. DOI:
  <https://doi.org/10.1214/aos/1176344552>
- Field, C. A. and Welsh, A. H. (2007), “Bootstrapping Clustered Data,”
  *Journal of the Royal Statistical Society: Series B*, 69(3), 369–390. DOI:
  <https://doi.org/10.1111/j.1467-9868.2007.00593.x>
- Rifkin, R. and Klautau, A. (2004), “In Defense of One-Vs-All
  Classification,” Appendix A: paired bootstrap comparison of classifiers,
  *Journal of Machine Learning Research*, 5, 101–141:
  <https://www.jmlr.org/papers/volume5/rifkin04a/rifkin04a.pdf>
- SciPy, `scipy.stats.bootstrap`: paired resampling and percentile confidence
  intervals: <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html>
- MLflow Tracking documentation: runs, parameters, metrics, tags, and artifacts:
  <https://mlflow.org/docs/latest/ml/tracking/>

## Observed Issue #58 result

The audit completed at protocol commit
`deb4de3b97f3fac09f7439fee45942e3699b6979`. The independent validator
replayed all 2,000 visitor-cluster samples from seed 2026, verified common R4
and Logistic multiplicities, and reported `test_accessed=false`.

R4's observed Lift@1% improvement was +4.710 with a paired visitor-cluster 95%
percentile interval of [+0.958, +8.577]; 99.2% of replicates favored R4. Log
loss delta was -0.000350 with interval [-0.000515, -0.000189], and all 2,000
replicates favored R4.

AP delta was +0.015510, but its interval narrowly crossed zero
([-0.000801, +0.037400]) despite 97.0% of replicates favoring R4. Brier showed
the same boundary pattern: 96.85% favored R4, while the interval was
[-0.00003806, +0.00000094]. Exploratory weekly-min Lift remained highly
uncertain, with interval [-3.702, +9.429].

The evidence supports a robust capacity-constrained ranking advantage and
lower log loss for R4. It does not support strong AP, Brier, or worst-week
superiority claims at the frozen two-sided 95% interval. No model or seed was
changed. Full evidence and limitations are recorded in
`docs/issues/phase-3a/03-cluster-bootstrap-closeout.md`.
