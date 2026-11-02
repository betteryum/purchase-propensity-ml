# Run symmetric observation-window experiments

## Question

How much user history is most useful for predicting purchase in the next 14
days?

## Why the existing columns are not a fair comparison

`modeling_dataset_v1` contains only two 7-day fields (`sessions_7d` and
`pageviews_7d`) but a much richer 30-day feature set. Dropping columns from the
current table would change both the history length and the available feature
semantics. That cannot isolate an observation-window effect.

## Preregistered experiment

Use a read-only, parameterized BigQuery query over the existing audited
visitor-cutoff-label spine and `sessions_v1`. For every requested cutoff,
create 7-, 14-, and 30-day rows with the same 17 numeric and 6 categorical
feature definitions, then write the validated result directly to local
Parquet. No intermediate cloud table or DML is required, so the workflow is
compatible with BigQuery Sandbox. All windows end at the existing
`feature_window_end_exclusive`, so the availability gap remains unchanged.

Fit one LightGBM R4 model per pure window. Hold fixed:

- the future-14-day label;
- visitor-cutoff population and train/validation split;
- point-in-time boundary and availability gap;
- R4 learner parameters and rare-category threshold;
- train-only temporal early stopping protocol;
- validation metrics and within-cutoff Top-K semantics.

The number of trees may differ because it is selected independently inside the
training period. Test and purged rows remain locked.

## Compared representations

- symmetric 7-day history;
- symmetric 14-day history;
- symmetric 30-day history;
- existing mixed 7+30-day R4 benchmark (comparison only).

## Primary and safety metrics

- primary: validation average precision;
- business: expected Precision, Recall, and Lift@1%, computed within cutoff;
- temporal stability: minimum weekly Lift@1%;
- probability quality: log loss and Brier score;
- diagnostics: ROC AUC and history coverage.

## Decision rule fixed before running

Among symmetric windows, select the highest-AP result. If results are within
`0.0005` AP, prefer the shorter window. Replace the mixed R4 representation
only when the selected symmetric window:

1. improves AP by at least `0.001`;
2. loses no more than `0.5` Lift@1%;
3. loses no more than `1.0` minimum weekly Lift;
4. has clean Git and MLflow evidence;
5. never accesses test.

Otherwise retain the existing mixed 7+30-day R4 representation.

## Definition of done

- [ ] Read-only query snapshots contain exactly three windows for every
      downloaded visitor-cutoff.
- [ ] Local validation passes for keys, schema, nulls, label identity, split
      totals, and nested-window counts.
- [ ] Train and validation snapshots have checksums and are versioned by a
      committed manifest.
- [ ] Exactly three current MLflow runs exist for Issue #23.
- [ ] Each run has the full metric set, inner early-stopping evidence,
      feature importance, fitted model, clean Git metadata, and
      `test_accessed=false`.
- [ ] The preregistered validator passes and writes a decision record.
- [ ] Results and the retain/adopt decision are documented before closing.

## References

- Feast point-in-time feature retrieval:
  <https://docs.feast.dev/getting-started/concepts/point-in-time-joins>
- scikit-learn time-series cross-validation:
  <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html>
- LightGBM early stopping:
  <https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.early_stopping.html>
- MLflow Tracking:
  <https://mlflow.org/docs/latest/ml/tracking/>
