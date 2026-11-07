# Phase 4 Data and Model Monitoring

**Status:** Implemented

**Issue:** #34

## Monitoring boundary

Monitoring is split by label availability.

### Immediate, unlabeled checks

- exact scoring-input schema and label exclusion;
- unique visitor-cutoff identity and row preservation;
- finite numeric values and prediction probabilities;
- batch-size ratio against the accepted initial scoring batch;
- missing-rate increases;
- numeric-feature Jensen-Shannon divergence;
- categorical-feature L-infinity distance;
- purchase-probability distribution drift;
- exact deterministic top-1% selection count.

### Delayed performance checks

When production labels mature after the 14-day outcome window, a separate
evaluation may report average precision, Lift@1%, log loss, and Brier score.
Until at least 100 positives are available and alert thresholds are approved,
these metrics are report-only. The unlabeled Issue #34 evidence must state
`pending_labels` and cannot make a performance claim.

## Reference choice

The accepted Issue #29 smoke-scoring batch is versioned as the initial
production-distribution baseline. Future scoring batches can be compared with
this fixed profile. This implements inference drift monitoring; it does not
claim to replace the Phase 3 training-serving and robustness audits.

Thresholds are configuration, not universal scientific constants. The current
warning and failure values are deliberately separated, committed, and expected
to be reviewed as more production batches accumulate.

## Distance measures

The implementation follows the monitoring split described by Google/TensorFlow
Data Validation:

- numerical histograms use Jensen-Shannon divergence;
- categorical distributions use L-infinity distance;
- missingness and hard schema violations remain separate checks.

## Artifacts and traceability

One clean-worktree run produces:

- `reports/phase4/monitoring_reference.json`;
- `reports/phase4/monitoring_report.json`;
- `reports/phase4/monitoring_receipt.json`;
- an MLflow run in `purchase-propensity-phase4-pipeline`.

The receipt binds model, artifact hash, batch, cutoff, reference hash, report
hash, Git commit, alert counts, and label/test policy.

## Authoritative references

- [Google Cloud model monitoring overview](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/model-monitoring/overview)
- [BigQuery model monitoring overview](https://docs.cloud.google.com/bigquery/docs/model-monitoring-overview)
- [TensorFlow Data Validation](https://www.tensorflow.org/tfx/guide/tfdv)
- [Amazon SageMaker model monitoring concepts](https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor.html)
- [MLflow experiment tracking](https://mlflow.org/docs/latest/ml/tracking/)

## Acceptance criteria

- hard schema and identity violations fail before drift calculation;
- the reference and report are versioned and hash-bound by a receipt;
- numeric, categorical, missingness, prediction, row-count, and selection checks
  are covered by tests;
- synthetic shifted batches demonstrate alert/failure behavior;
- accepted baseline run has no warning or failure;
- MLflow records parameters, metrics, tags, and monitoring artifacts;
- labels remain unavailable and delayed performance remains pending;
- test is not accessed and no new model-quality claim is made;
- shared repository quality gate and GitHub Actions pass.

