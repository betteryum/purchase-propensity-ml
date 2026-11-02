# Run one-time locked final test evaluation

## Goal

Evaluate the exact model frozen by Issue #25 once on the untouched temporal test
split. Report the result regardless of quality and prohibit post-test tuning.

## Frozen model

```text
Model: lgbm_r4_stochastic_regularized
Source run: 85a0150d05bf4961a892b1379bdc88b0
Selection run: 6975f1898cd94aeaae9b142b3defc623
Model URI: runs:/85a0150d05bf4961a892b1379bdc88b0/model
Evaluation mode: frozen train-only artifact; no refit
```

## Access control

- Protocol and code must be committed before test materialization.
- Test download requires the existing explicit `--allow-test` flag.
- Scoring requires an explicit environment authorization value.
- The runner atomically creates an access receipt before reading test Parquet.
- A second scoring attempt is refused even if the first result is poor.
- A failed attempt remains consumed and requires a documented incident review; do
  not delete the receipt and silently rerun.

## Metrics

- AP and ROC AUC;
- log loss and Brier score;
- Precision@K, Recall@K, and Lift@K;
- per-cutoff metrics;
- weekly-min and weekly-max Lift@1%;
- test prevalence;
- descriptive test-minus-validation and test/validation ratios.

Metric quality is not an acceptance gate. Acceptance concerns integrity,
reproducibility, and one-time access.

## Acceptance criteria

- [ ] Exact frozen source and selection run IDs match Issue #25.
- [ ] Selected artifact checksum is recorded.
- [ ] No `fit` or `fit_transform` occurs.
- [ ] Test contains 259,007 rows, 551 positives, and five cutoffs.
- [ ] Exactly one receipt with `attempt=1` exists.
- [ ] Exactly one current Issue #26 MLflow run exists.
- [ ] MLflow discloses `test_accessed=true` and `one_time_access=true`.
- [ ] Metrics and weekly artifacts are retained.
- [ ] No model or feature changes are made after viewing test.
- [ ] Validator passes regardless of whether performance improves or degrades.

## References

- Google ML Crash Course, *Datasets: Dividing the original dataset*:
  <https://developers.google.com/machine-learning/crash-course/overfitting/dividing-datasets>
- scikit-learn, *Common pitfalls and recommended practices*:
  <https://scikit-learn.org/stable/common_pitfalls.html>
- scikit-learn, *Metrics and scoring*:
  <https://scikit-learn.org/stable/modules/model_evaluation.html>
- MLflow, *Experiment Tracking*:
  <https://mlflow.org/docs/latest/tracking/>
