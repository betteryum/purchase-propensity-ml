# Phase 3A — Robustness & Uncertainty Audit

## Purpose

This addendum strengthens the evidence around the already-selected Phase 3 model.
It does not reopen model selection and cannot replace the one-time final-test
result.

## Immutable decisions

- Final model: `lgbm_r4_stochastic_regularized`, seed 42.
- Source run: `85a0150d05bf4961a892b1379bdc88b0`.
- Selection decision run: `6975f1898cd94aeaae9b142b3defc623`.
- Final-test run: `2163929eb79444a3907508c54be514dc`.
- Final test is consumed and forbidden for every Phase 3A task.

## Research questions

1. Does fixed R4 outperform Logistic across several earlier temporal origins?
2. Is fixed R4 sensitive to stochastic training seeds?
3. How uncertain are the paired validation differences between R4 and Logistic?
4. Does performance vary across three predefined, business-relevant slices?

## Governance

- Use only train and validation data explicitly authorized by each issue.
- Do not add model families, tune parameters, or choose a new winner.
- Do not access, load, score, aggregate, slice, or inspect test rows or predictions.
- Register every completed run in the existing MLflow validation experiment.
- Report every predeclared result, including null, unstable, or unfavorable results.
- Acceptance depends on protocol integrity and complete evidence, not performance.

## Execution order

1. Purged rolling-origin temporal backtest.
2. Five-seed R4 stability audit.
3. Paired visitor-cluster bootstrap.
4. Predefined validation-slice audit.

## References

- scikit-learn, TimeSeriesSplit:
  <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html>
- scikit-learn, cross-validation for time-series data:
  <https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split>
- scikit-learn, statistical comparison of models:
  <https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html>
- Google, Good Data Analysis — slicing and temporal consistency:
  <https://developers.google.com/machine-learning/guides/good-data-analysis>
- Google, Production ML monitoring:
  <https://developers.google.com/machine-learning/crash-course/production-ml-systems/monitoring>
