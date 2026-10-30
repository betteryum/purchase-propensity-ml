# Phase 3 — Python Modeling and Controlled Experiments

## Objective

Build a reproducible Python classification pipeline and compare baseline and
tree-based candidates under one fixed temporal validation protocol.

## Non-negotiable contracts

- BigQuery `modeling_dataset_v1` is the source of truth.
- Python preserves the existing chronological split; it never randomly
  re-splits rows.
- Only columns in `numeric_features` and `categorical_features` enter an
  estimator.
- Preprocessing is fitted on train only.
- Purged rows are excluded from all modeling.
- Test is isolated until the final model and operating policy are frozen.
- Every experiment records data version, features, preprocessing, parameters,
  metrics, cutoff-level results, and artifacts.

## Work sequence

1. Validate the feature contract against the BigQuery schema.
2. Download one training cutoff as a smoke test.
3. Validate local row grain, label, schema, and checksum.
4. Download all train and validation cutoffs.
5. Verify local totals against Phase 2 acceptance counts.
6. Build a shared scikit-learn preprocessing pipeline.
7. Run DummyClassifier.
8. Run Logistic Regression.
9. Run one tree-based candidate selected by a recorded decision.
10. Implement pooled and per-cutoff PR-AUC and Lift@K.
11. Configure MLflow and rerun baselines as tracked runs.
12. Run pre-registered feature-group and window experiments.
13. Evaluate calibration using validation data only.
14. Freeze the final model, feature set, and operating policy.
15. Unlock test, run exactly one final evaluation, and document the result.

## First acceptance gate: data interface

The data interface is accepted only when:

- contract tests pass;
- exactly 25 model features are approved;
- exactly 29 columns are downloaded;
- audit and future columns are absent from local Parquet;
- visitor-cutoff keys are unique;
- target values are binary;
- split and cutoff values match the request;
- local train and validation totals match BigQuery;
- every file has a manifest entry and checksum; and
- test cannot be downloaded without explicit override.

## Model-selection policy

Validation is used for all feature, model, hyperparameter, calibration, and
Top-K policy decisions. Test is not used to revise the project. If final test
performance is disappointing, the result is reported honestly rather than
using test feedback for another selection cycle.

