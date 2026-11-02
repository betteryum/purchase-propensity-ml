# Phase 3A Issue #56 — Purged rolling-origin temporal backtest

## Status and decision boundary

This issue is a retrospective robustness audit of the already-selected Phase 3
model. It asks whether frozen R4's validation advantage over the approved
Logistic baseline appears at several earlier time origins.

It does **not** reopen model selection. R4 seed 42 remains the selected model,
and the one-time final-test evidence from Issue #26 remains authoritative.
Neither favorable nor unfavorable backtest results can replace that result.

The protocol is frozen before the eight model-fold fits. Acceptance evaluates
process correctness and evidence completeness, not whether R4 wins.

## Why rolling-origin evaluation

Ordinary shuffled cross-validation would train on later observations and score
earlier observations. That does not represent weekly production scoring and can
produce optimistic evidence when behavior changes over time.

The four folds use expanding training windows. Each fold fits on all approved
training cutoffs through a predeclared origin, omits two weekly cutoffs, and
scores the following four weeks. Later folds therefore contain all earlier
training history plus newly available history.

This design provides four distinct historical evaluation periods. It reduces
dependence on the special circumstances of one four-week validation period,
but it does not make the folds statistically independent: visitors can recur at
different cutoffs and expanding training windows overlap.

## Why train-only

The Phase 3 validation interval was already reused for model development and
final selection. Using it again as a rolling-origin fold would not create new
historical evidence. The locked test was consumed once in Issue #26 and cannot
be reopened for robustness analysis.

Issue #56 therefore uses only records whose `data_split` is `train`. A dedicated
manifest, `data/manifests/modeling_v1_train_only.json`, contains only the 34
approved training-cutoff records. The runner never opens the mixed manifest and
the local loader is still required to accept only the `train` split.

## Why two purge cutoffs

Each label is `future_purchase_14d`. Weekly cutoffs are seven days apart, so
adjacent visitor-cutoff labels have overlapping future outcome windows. The two
omitted weekly cutoffs create a 14-day separation between the last training
origin and the first evaluation origin. This prevents training labels at the
boundary from using outcome time that belongs to the evaluation period.

The purge is fixed in the protocol. It is not adjusted after metrics are seen.

## Why models and preprocessing are fixed

The comparison isolates temporal robustness rather than conducting a second
model search.

- Logistic uses the approved Phase 3 baseline builder and its original
  representation.
- R4 uses seed 42, 168 trees, the selected regularized hyperparameters, the
  24-feature representation, and rare-category threshold 500.
- Each model gets a fresh preprocessor in each fold.
- A fold preprocessor is fit only on that fold's training rows and only
  transforms the evaluation rows.
- Both models score the exact same evaluation visitor-cutoff rows and targets.

Changing tree count, seed, features, category threshold, calibration, or any
other hyperparameter would turn the audit into post-selection tuning and is
forbidden.

## Frozen folds

| Fold | Last training cutoff | Purged cutoffs | Evaluation cutoffs |
|---|---|---|---|
| 1 | 2016-11-14 | 2016-11-21, 2016-11-28 | 2016-12-05, 12-12, 12-19, 12-26 |
| 2 | 2017-01-09 | 2017-01-16, 2017-01-23 | 2017-01-30, 02-06, 02-13, 02-20 |
| 3 | 2017-02-13 | 2017-02-20, 2017-02-27 | 2017-03-06, 03-13, 03-20, 03-27 |
| 4 | 2017-03-13 | 2017-03-20, 2017-03-27 | 2017-04-03, 04-10, 04-17, 04-24 |

The runner validates these values against hard-coded protocol constants and the
train-only manifest. Editing the YAML fold definitions causes a failure.

## Metrics

For every model-fold pair, the audit reports:

- training rows and positives;
- evaluation rows, positives, and prevalence;
- average precision;
- ROC AUC;
- log loss;
- Brier score;
- tie-aware expected Precision, Recall, and Lift at 1%;
- minimum and maximum weekly tie-aware expected Lift at 1%;
- fit time and transformed feature count.

The tie-aware Top-K policy is the same policy used in Phase 3: rank within each
weekly cutoff, select `ceil(rows × 0.01)`, and use expected positives when the
boundary score is tied. Complete weekly evidence is retained.

For every fold, R4-minus-Logistic differences are reported. A positive
difference favors R4 for AP, ROC AUC, Precision, Recall, and Lift; a negative
difference favors R4 for log loss and Brier. The report does not collapse these
different directions into a single win flag.

Across the four folds, the runner reports mean, sample standard deviation
(`ddof=1`), minimum, and maximum for both models and for paired differences.

## Execution and evidence flow

1. Unit tests validate the frozen protocol, train-only manifest, chronology,
   two-cutoff purge, partition isolation, selected R4 specification,
   fingerprint stability, paired differences, and sample SD.
2. The implementation and protocol are committed so the final runner begins
   from a clean worktree.
3. The runner validates hashes and Git state, then loads only the complete
   `train` split through the train-only manifest.
4. Each fold is fit independently for Logistic and R4.
5. Each model-fold result becomes an independent MLflow run.
6. A semantic fingerprint prevents a duplicate current run. An interrupted
   execution can reuse complete current runs and continue.
7. CSV and JSON evidence is written only after all eight results are available.
8. The validator recomputes paired differences and summaries, checks every
   MLflow run and artifact, and passes independently of metric direction.

## Output files

Generated under `reports/phase3a/`:

- `rolling_origin_results.json`: complete machine-readable evidence;
- `rolling_origin_fold_scorecard.csv`: eight model-fold rows;
- `rolling_origin_fold_differences.csv`: four paired R4-minus-Logistic rows;
- `rolling_origin_summary.csv`: mean, sample SD, min, and max;
- `rolling_origin_weekly_metrics.csv`: all 32 model-fold-week ranking rows;
- `rolling_origin_registry.json`: exact MLflow run IDs and fingerprints.

Each MLflow run records:

- `phase=phase-3a`;
- `experiment_family=rolling_origin_backtest`;
- model and fold identity;
- `test_accessed=false`;
- `record_status=current`;
- `selection_eligible=false`;
- `git.commit` and `git.dirty=false`;
- protocol, feature-contract, and train-only-manifest identities;
- resolved parameters and representation;
- metrics, complete result JSON, weekly CSV, and protocol artifacts.

## Process acceptance

Acceptance requires all of the following:

- the YAML and code constants match the four predeclared folds;
- every fold uses an expanding prefix of train cutoffs;
- exactly two intervening weekly cutoffs are purged;
- train, purge, and evaluation cutoff sets do not overlap;
- preprocessing is newly fit on fold training rows only;
- Logistic and R4 use identical evaluation identities in a fold;
- the approved Logistic and frozen R4 parameters are unchanged;
- all eight model-fold results and all 32 weekly rows are retained;
- paired differences and four-fold summaries recompute exactly;
- exactly one current MLflow run exists per semantic fingerprint;
- every current run records a clean Git commit and `test_accessed=false`;
- the train-only manifest contains no non-train file record;
- the validator does not impose any performance threshold.

## Performance outcomes that remain valid

All of these outcomes are acceptable evidence:

- R4 wins every fold;
- R4 wins only some folds;
- mean R4-minus-Logistic AP is zero or negative;
- R4 improves ranking but worsens probability loss;
- one or more periods are materially less stable;
- Logistic is more temporally stable.

The correct conclusion describes the observed pattern and uncertainty. It must
not replace R4 seed 42, alter the locked final-test result, or trigger new tuning
inside Issue #56.

## References

- scikit-learn, `TimeSeriesSplit`: expanding training sets and the `gap`
  parameter for excluding observations before each evaluation block:
  <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html>
- scikit-learn, cross-validation guidance for time-ordered data:
  <https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split>
- Tashman, L. J. (2000), “Out-of-sample tests of forecasting accuracy: an
  analysis and review,” *International Journal of Forecasting*, 16(4), 437–450.
  DOI: <https://doi.org/10.1016/S0169-2070(00)00065-0>
- LightGBM classifier parameters, including row/column sampling,
  regularization, and `random_state`:
  <https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html>
- LightGBM parameter reference for deterministic CPU behavior and sampling
  seeds: <https://lightgbm.readthedocs.io/en/stable/Parameters.html>
- MLflow Tracking concepts for runs, parameters, metrics, tags, and artifacts:
  <https://mlflow.org/docs/latest/ml/tracking/>

## Observed Issue #56 result

The frozen audit completed at protocol commit
`9c6db30c250cc3847b51dd96b561b1b3b93d6794`. All eight model-fold runs were
created from `git.dirty=false`, the independent validator passed, and
`test_accessed=false`.

R4 exceeded Logistic on pooled AP, ROC AUC, Lift@1%, and weekly-min Lift@1% in
all four folds. It also had lower log loss and Brier score in every fold.

Across the four folds:

| Metric | Logistic mean | R4 mean | R4 − Logistic |
|---|---:|---:|---:|
| AP | 0.048049 | 0.063755 | +0.015706 |
| ROC AUC | 0.944902 | 0.950981 | +0.006078 |
| Log loss | 0.009643 | 0.009319 | -0.000324 |
| Brier | 0.001755 | 0.001732 | -0.00002282 |
| Lift@1% | 29.617 | 33.465 | +3.848 |
| Weekly-min Lift@1% | 25.331 | 30.324 | +4.993 |

At the individual-week level, R4 Lift@1% was higher in 13 of 16 weeks, equal
in one week, and lower in two weeks. R4's AP varied materially across time and
its AP sample SD was slightly higher than Logistic's, so the result does not
support a claim of uniformly lower variance.

The point estimates support temporal robustness of the existing R4 selection,
but the four expanding-window folds are not independent and this issue did not
compute statistical significance. The selected R4 seed 42 artifact and locked
Issue #26 test result remain unchanged. Full evidence and limitations are in
`docs/issues/phase-3a/01-rolling-origin-backtest-closeout.md`.
