# Phase 3 — Dummy prior baseline

## Research question

Can a model using behavioral features outperform a classifier that knows only
the training-period purchase prevalence?

## Fixed decision

Use `DummyClassifier(strategy="prior")` as the deterministic no-information
probability baseline.

The model ignores feature values. During `fit`, it learns only the empirical
class distribution in the training target. During validation it assigns that
same training purchase probability to every row.

## Why preprocessing is intentionally skipped

The dummy estimator ignores `X`. Transforming 2.2 million rows into the
339-column sparse matrix cannot change its output. The run therefore loads only
`cutoff_date`, `data_split`, and `future_purchase_14d`, and supplies a one-column
placeholder to the sklearn estimator.

This is not a different evaluation population: manifest checks require the
complete versioned train and validation splits. It is a resource optimization
that preserves row counts and targets.

The Logistic Regression baseline will use the complete preprocessing pipeline.

## Leakage controls

- Fit only on `train` labels.
- Evaluate only on `validation` labels.
- Refuse incomplete train or validation manifests.
- Refuse `test` and `purged` in the local loader.
- Store `test_accessed: false` in the run record.
- Do not tune the dummy model.

## Metrics and interpretation

The baseline records:

- average precision (PR-AUC summary);
- ROC AUC;
- log loss;
- Brier score;
- accuracy at threshold 0.5;
- confusion matrix at threshold 0.5;
- weekly prevalence and metrics by cutoff.

For constant scores, average precision equals validation prevalence and ROC AUC
equals 0.5. Accuracy will be very high because the 0.5 threshold predicts every
row as the negative class. That high accuracy is evidence of class imbalance,
not useful ranking performance.

Lift@K is deliberately deferred. With identical scores, top-K selection is
determined only by tie order, so reporting a single top-K lift would imply a
ranking ability the dummy classifier does not have.

## Expected dataset-specific results

From the versioned feature contract:

- train: 2,216,532 rows and 3,635 positives;
- validation: 205,112 rows and 403 positives;
- learned train probability: approximately `0.0016399493`;
- validation prevalence / average precision: approximately `0.0019647802`;
- ROC AUC: `0.5`;
- accuracy at 0.5: approximately `0.9980352198`;
- true positives at 0.5: `0`;
- false negatives at 0.5: `403`.

## Acceptance criteria

- [ ] Existing feature-contract and preprocessing tests still pass.
- [ ] Dummy-specific unit tests pass.
- [ ] Complete train and validation manifest totals are verified before fit.
- [ ] Model strategy is exactly `prior`.
- [ ] Fit split is train and evaluation split is validation.
- [ ] Test and purged splits are not read.
- [ ] Train probability equals `3635 / 2216532` within floating tolerance.
- [ ] There is exactly one unique validation score.
- [ ] Validation AP equals validation prevalence within floating tolerance.
- [ ] Validation ROC AUC equals 0.5 within floating tolerance.
- [ ] Confusion matrix at 0.5 is `TN=204709, FP=0, FN=403, TP=0`.
- [ ] JSON metrics and serialized model artifacts are created.
- [ ] JSON includes pooled and per-cutoff validation results.
- [ ] Results are interpreted as a no-information floor, not as a candidate
      production model.

## Commands

```bash
pytest \
  tests/test_feature_contract.py \
  tests/test_preprocessing.py \
  tests/test_dummy_baseline.py
```

```bash
python -m purchase_propensity.models.train_dummy
```
