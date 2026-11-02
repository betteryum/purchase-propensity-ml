# Run purged rolling-origin temporal backtest

## Purpose

Test whether the fixed R4 configuration's advantage over Logistic Regression is
present across several earlier time origins rather than only the four-week Phase 3
validation period.

This is a retrospective robustness audit. It cannot change the final model or the
locked test result.

## Locked scope

- Data: `data_split=train` only.
- Models: approved Logistic baseline and fixed R4 configuration only.
- R4 tree count: 168; all features, preprocessing and hyperparameters frozen.
- Label horizon: future 14-day purchase.
- Purge: two weekly cutoffs between fold training and fold evaluation.
- Test access: forbidden.

## Predeclared folds

| Fold | Last training cutoff | Purged cutoffs | Evaluation cutoffs |
|---|---|---|---|
| 1 | 2016-11-14 | 2016-11-21, 2016-11-28 | 2016-12-05 through 2016-12-26 |
| 2 | 2017-01-09 | 2017-01-16, 2017-01-23 | 2017-01-30 through 2017-02-20 |
| 3 | 2017-02-13 | 2017-02-20, 2017-02-27 | 2017-03-06 through 2017-03-27 |
| 4 | 2017-03-13 | 2017-03-20, 2017-03-27 | 2017-04-03 through 2017-04-24 |

Training is expanding: each fold may use every approved train cutoff on or before
its last training cutoff. Fit preprocessing independently inside each fold.

## Required metrics

For each model and fold report:

- rows, positives and prevalence;
- AP, ROC AUC, log loss and Brier score;
- Precision@1%, Recall@1% and Lift@1%;
- minimum and maximum weekly Lift@1%;
- R4-minus-Logistic paired differences.

Also report mean, standard deviation, minimum and maximum across the four folds.

## Deliverables

- Versioned YAML protocol containing the exact folds.
- Reusable backtest runner and validator.
- Unit tests for fold chronology, two-cutoff purge and train/evaluation isolation.
- CSV/JSON fold scorecard.
- MLflow runs tagged `experiment_family=rolling_origin_backtest`, fold, model,
  `test_accessed=false`, and Git metadata.
- Documentation of results without changing the final selection.

## Acceptance criteria

- [ ] The four folds exactly match this issue; no fold is added or removed after results.
- [ ] Every training cutoff precedes its purge and evaluation cutoffs.
- [ ] No preprocessing or estimator is fit on a fold's evaluation rows.
- [ ] R4 and Logistic use identical rows and targets within each fold.
- [ ] Fixed R4 parameters are identical across folds; only training data changes.
- [ ] All predeclared pooled and weekly metrics are finite or explicitly marked undefined with a valid reason.
- [ ] All eight model-fold results are retained, including unfavorable results.
- [ ] MLflow records clean Git state, configuration, metrics and scorecard artifact.
- [ ] No test file, manifest record, prediction or metric is read.
- [ ] The validator passes independently of which model wins individual folds.
- [ ] Results are documented as robustness evidence, not a new selection decision.

## Non-acceptance triggers

- Fold definitions changed after observing results.
- Ordinary shuffled K-fold or random splitting used.
- Missing purge, overlapping train/evaluation rows, or preprocessing leakage.
- Any final-test access or attempt to replace the Phase 3 winner.
