# Phase 1 — Closeout

**Status:** Technical work completed; documentation ready for review

## Phase Goal

Define a defensible prediction problem and produce a reproducible, leakage-safe
modeling dataset before comparing Python machine-learning models.

## What Was Completed

1. Reproduced Google's same-session BigQuery ML logistic-regression baseline.
2. Evaluated the baseline on a later time period.
3. Audited the baseline's prediction time and pageview availability.
4. Defined a weekly user-level future-purchase prediction contract.
5. Tested whether the proposed windows produce enough positive examples.
6. Built and validated a session-level staging table.
7. Detected and resolved session-key collisions.
8. Detected and resolved Sandbox historical-partition expiration.
9. Built a point-in-time user-cutoff modeling dataset.
10. Created chronological train, validation, purge, and test periods.
11. Executed data-quality and leakage acceptance tests.

## Final Data Flow

`Google daily session tables`

→ `sessions_v1`: one row per empirically unique session

→ `modeling_dataset_v1`: one row per eligible visitor and weekly cutoff

→ chronological train / validation / test datasets

→ Python preprocessing and modeling in Phase 2

## Key Design Decisions

| Decision | Version 1 choice | Status |
|---|---|---|
| Entity | Anonymous visitor ID | Fixed for v1 |
| Scoring cadence | Weekly | Provisional |
| Observation window | 30 days | Provisional |
| Availability gap | 1 day | Provisional |
| Prediction horizon | 14 days | Provisional |
| Prior purchasers | Included | Provisional |
| Split strategy | Chronological with purged cutoffs | Fixed for v1 |
| Primary evaluation family | Ranking and Top-K metrics | Fixed for v1 |

## Important Findings

- Same-session transaction classification is easier than future purchase
  prediction and answers a different business question.
- Complete-session pageviews strongly separate transaction and non-transaction
  sessions but must be aligned with prediction time.
- The future-purchase target has an overall prevalence of only 0.1738%.
- Accuracy is unsuitable as a primary metric.
- Weekly traffic, engagement, and target prevalence drift over time.
- Repeated visitors and overlapping weekly label windows create correlated rows.

## Phase 2 Entry Conditions

Before Python training begins:

- Use only rows where `data_split` is `train`, `validation`, or `test`.
- Exclude `purged` rows from all model development and metrics.
- Never pass `visitor_id`, timestamps, window boundaries, future dates, future
  counts, or the label into the feature matrix.
- Fit preprocessing only on training rows.
- Use validation for model, hyperparameter, calibration, and Top-K decisions.
- Use test only for the final selected pipeline.

## Next Phase

Phase 2 will:

1. Define an explicit feature allowlist and audit-column denylist.
2. Export or retrieve only the required columns from BigQuery.
3. Build a scikit-learn `ColumnTransformer` and `Pipeline`.
4. Establish simple ranking baselines.
5. Train logistic regression as the first Python ML model.
6. Evaluate pooled and per-cutoff PR AUC, Precision@K, Recall@K, and Lift@K.
7. Add MLflow tracking only after the first deterministic pipeline is verified.

