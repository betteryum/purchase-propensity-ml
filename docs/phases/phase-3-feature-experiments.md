# Phase 3 — Feature and data experiments

## Purpose

Issue #22 tests whether the current Logistic Regression benchmark depends on
unreliable, redundant, or overly sparse inputs. It does not unlock the test
split and it does not yet select the final model.

The controlled sequence is:

1. training-only feature-quality and zero-variance audit;
2. time-on-site measurement audit and removal experiment;
3. rare-category grouping experiment;
4. predefined feature-group ablations.

All model variants use the same train split, validation rows, estimator,
regularization, preprocessing contract, probability metrics, within-cutoff
Top-K protocol, and MLflow experiment as the approved Logistic benchmark.

## Why this order

The audit runs before model comparison because a constant feature is a data
contract issue, not a hyperparameter. The time-on-site field is audited next
because it accounted for 43.6% of the default LightGBM gain importance, yet
the staging SQL converted source NULL values to zero. Rare grouping then tests
whether fragile one-hot levels can be pooled. Group ablations finally estimate
the incremental value of coherent business feature families.

## Fixed decisions and hypotheses

- Zero-variance detection uses train only and ignores the target.
- `distinct_device_categories_30d` is expected to be constant, but the code
  verifies rather than hard-codes that result.
- Rare grouping uses `OneHotEncoder(min_frequency=500,
  handle_unknown="infrequent_if_exist")`. The threshold is a project
  hypothesis: 500 rows are about 0.0226% of the training data. It is not a
  scikit-learn or Google recommendation.
- Every model experiment also removes train-zero-variance features. That
  cleaned representation is the shared base for the later variants.
- The original Logistic benchmark remains the external comparison anchor:
  AP `0.0478944905`, expected Lift@1% `25.287389`.
- Test remains locked. No experiment may fit or evaluate on test.

## Time-on-site limitation

Google's Universal Analytics export defines `totals.timeOnSite` as total
session time in seconds. The project's session staging used
`IFNULL(totals.timeOnSite, 0)` and then summed the value over the 30-day
history. Therefore the current modeling table cannot distinguish an observed
zero from a source NULL. The Python audit can detect zeros, skew, extremes,
class-conditional differences, and correlations, but it cannot reconstruct
the lost missingness indicator. A future data-contract version should preserve
`time_on_site_observed_sessions_30d` if this distinction proves important.

## Feature groups

The groups in `configs/phase3_feature_experiments.yaml` form an exact,
non-overlapping partition of all 25 raw predictors. An ablation removes one
entire group and retrains the same Logistic pipeline. A drop in AP and Lift@1%
is evidence that the group contains useful incremental signal; no change means
the remaining correlated features can substitute for it. It does not prove
that every field in the group is individually causal or important.

## Commands

Run tests first:

```bash
pytest tests/test_feature_experiments.py tests/test_preprocessing.py tests/test_evaluation.py
```

Create the two train-only audit artifacts:

```bash
python -m purchase_propensity.experiments.feature_quality
```

Run stages separately so each result can be reviewed before the next:

```bash
python -m purchase_propensity.experiments.run_feature_experiments --stage zero-variance
python -m purchase_propensity.experiments.run_feature_experiments --stage time-on-site
python -m purchase_propensity.experiments.run_feature_experiments --stage rare-category
python -m purchase_propensity.experiments.run_feature_experiments --stage feature-ablation
```

`--stage all` is available only after the individual stages have been
understood. Existing fingerprints are reused unless `--force` is supplied.
The registry merges stage results by run name, so running a later stage does
not erase evidence from an earlier one.

## Outputs

- `reports/data_quality/feature_quality_train.csv`
- `reports/data_quality/time_on_site_audit_train.json`
- `reports/metrics/feature_experiment_registry.json`
- one MLflow run per model variant in
  `purchase-propensity-phase3-validation`
- each run logs its spec, dropped columns, model artifact, probability metrics,
  weekly metrics, Top-K metrics, Git state, and comparison with Logistic

## Acceptance criteria

1. The unit tests pass.
2. Audit row count equals 25, one per raw model feature.
3. The audit reports `distinct_device_categories_30d` as zero variance.
4. The time audit reports no negative duration and records the NULL-to-zero
   provenance caveat.
5. Feature groups are an exact partition: no missing, unknown, or duplicated
   feature names.
6. Every experiment uses 2,216,532 train rows / 3,635 positives and 205,112
   validation rows / 403 positives.
7. Every MLflow run has `evaluation_split=validation`,
   `test_accessed=false`, `selection_eligible=true`, and a non-dirty Git tag
   before it is used as final evidence.
8. Each model converges before `max_iter` and logs AP, ROC AUC, log loss, Brier,
   expected Precision/Recall/Lift@1%, and weekly minimum/maximum Lift@1%.
9. Rare grouping reports fewer transformed columns than the cleaned reference;
   otherwise the treatment did not actually group a level.
10. Ablation conclusions use both pooled AP and weekly Top-K stability. A single
    favorable week is not enough.
11. No test Parquet file is loaded and no test metric exists in any run.

## Decision rule

Do not accept a treatment merely because one metric increases. Prefer a change
when AP and Lift@1% improve or remain practically unchanged, weekly behavior is
not materially less stable, and the change improves robustness or simplicity.
Record mixed outcomes explicitly; they become inputs to the regularized
LightGBM and CatBoost experiments rather than being hidden.

## Official references

- Google Analytics Universal Analytics BigQuery Export Schema (legacy):
  <https://support.google.com/analytics/answer/3437719>
- scikit-learn VarianceThreshold:
  <https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.VarianceThreshold.html>
- scikit-learn OneHotEncoder (`min_frequency`, `infrequent_if_exist`):
  <https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html>
- scikit-learn pipelines and leakage prevention:
  <https://scikit-learn.org/stable/common_pitfalls.html>
- scikit-learn correlated-feature importance warning:
  <https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html>
- MLflow Tracking:
  <https://mlflow.org/docs/latest/ml/tracking/>
