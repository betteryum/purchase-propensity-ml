# Phase 3 — Logistic Regression baseline

## Research question

Do the 25 point-in-time behavioral features provide validation-period ranking
and probability information beyond the training purchase prevalence?

## Fixed baseline

The estimator is fixed before looking at validation results:

- preprocessing: the approved numeric and categorical `ColumnTransformer`;
- estimator: `LogisticRegression`;
- solver: `newton-cholesky`;
- regularization: default L2 behavior, `C=1.0`, `l1_ratio=0.0`;
- intercept: enabled;
- class weights: none;
- tolerance: `1e-4`;
- maximum iterations: `100`;
- fit rows: train only;
- evaluation rows: validation only;
- test access: forbidden.

`newton-cholesky` is selected because the dataset has far more rows than
transformed columns and contains one-hot categorical features. Its Hessian has
quadratic memory growth in transformed feature count, so the actual transformed
width is recorded and must be reviewed.

## Why class weighting is excluded

The baseline estimates probabilities under the observed training prevalence.
`class_weight="balanced"` changes the optimization objective by giving positive
rows much greater weight. It may improve a threshold metric while shifting
probability calibration. It is therefore a later controlled experiment, not a
silent baseline default.

## Why threshold 0.5 is not the business decision

The positive rate is below 0.2 percent. A 0.5 threshold may produce very few or
zero positive classifications even when ranking quality is useful. The 0.5
confusion matrix is stored only as a diagnostic. The marketing action will
eventually use a capacity-based top-K list and Lift@K.

## Resource plan for a 16 GB laptop

1. Load the complete train split.
2. Fit preprocessing and Logistic Regression.
3. Delete train frames and request garbage collection.
4. Load validation only after train fitting finishes.
5. Score validation without refitting.
6. Preserve sparse preprocessing output; never call `.toarray()`.

Train and validation are intentionally not retained together during fitting.

## Outputs

- `reports/metrics/logistic_baseline_validation.json`
- `reports/model_diagnostics/logistic_baseline_coefficients.csv`
- `artifacts/models/logistic_baseline.joblib`

The coefficient table is diagnostic. Numeric coefficients correspond to a
one-standard-deviation change after scaling. One-hot coefficients describe the
penalized encoding basis. They are associations, not causal effects, and should
not be presented as treatment effects.

## Evaluation

Record pooled and per-cutoff validation:

- average precision;
- ROC AUC;
- log loss;
- Brier score;
- score quantiles;
- accuracy and confusion matrix at 0.5;
- comparison with the version-matched Dummy baseline.

Average precision is the primary ranking diagnostic for this rare outcome.
Log loss and Brier score assess probability quality. Lift@K remains a separate
metric implementation task.

## Engineering acceptance criteria

- [ ] All existing tests and Logistic-specific tests pass.
- [ ] Complete train and validation manifest totals are verified.
- [ ] The saved object is a Pipeline containing preprocessing and classifier.
- [ ] Only train is passed to `fit`.
- [ ] Validation uses `predict_proba` without refitting.
- [ ] Test and purged splits are not read.
- [ ] Raw input has exactly 25 model features.
- [ ] Transformed feature count is recorded and greater than 25.
- [ ] Validation probabilities are finite, in `[0, 1]`, and nonconstant.
- [ ] Prediction row count is exactly 205,112.
- [ ] No `ConvergenceWarning` occurs.
- [ ] `actual_iterations < max_iter`.
- [ ] Pooled and four per-cutoff validation results are saved.
- [ ] Model, metrics, and coefficient artifacts are created.
- [ ] JSON records `test_accessed: false`.

## Scientific interpretation criteria

These are outcomes to interpret, not conditions the code is allowed to force:

- AP should be compared with Dummy AP `0.0019647802`.
- ROC AUC should be compared with `0.5`.
- Log loss should be compared with Dummy `0.0142383830`.
- Brier score should be compared with Dummy `0.0019610254`.
- Per-cutoff metrics should be inspected for temporal instability.

If Logistic Regression fails to beat Dummy, the experiment is still valid. It
means the current features or model do not generalize sufficiently and must be
diagnosed; it does not justify touching the test set.

## Commands

```bash
pytest \
  tests/test_feature_contract.py \
  tests/test_preprocessing.py \
  tests/test_dummy_baseline.py \
  tests/test_logistic_baseline.py
```

```bash
python -m purchase_propensity.models.train_logistic
```

If and only if a convergence error is raised:

```bash
python -m purchase_propensity.models.train_logistic --max-iter 300
```

Increasing `max_iter` to reach the same stopping tolerance is convergence
repair, not validation-based hyperparameter tuning. Do not change `C`, class
weights, features, or solver in this baseline run.

## Observed baseline results

The full training run used 2,216,532 visitor-cutoff rows with 3,635 positive
labels. The held-out validation period contained 205,112 rows and 403 positive
labels. Twenty-five raw model features produced 514 transformed columns.

The solver converged in 9 Newton iterations. The final version-controlled run
uses the pre-specified `max_iter=100`; this value is an upper bound, not the
number of iterations actually performed.

| Metric | Dummy prior | Logistic baseline | Change |
|---|---:|---:|---:|
| Average precision | 0.0019648 | 0.0478945 | 24.38x |
| ROC AUC | 0.500000 | 0.940923 | +0.440923 |
| Log loss | 0.0142384 | 0.0105628 | -25.81% |
| Brier score | 0.0019610 | 0.0019129 | -2.45% |

The model therefore learned ranking and probability information beyond the
training-period purchase prevalence. The relatively small Brier improvement
is expected because more than 99.8 percent of rows are negative and already
receive low error from the prior baseline.

### Threshold diagnostic

At the non-operational threshold of 0.5, the validation confusion matrix was:

| | Predicted negative | Predicted positive |
|---|---:|---:|
| Actual negative | 204,708 | 1 |
| Actual positive | 401 | 2 |

Only three rows were classified positive. This confirms that a 0.5 threshold
is inappropriate for the marketing use case. The intended decision rule is a
capacity-based top-K ranking, to be evaluated in the dedicated metric task.

### Temporal validation

| Cutoff | Rows | Positives | Average precision | ROC AUC | Log loss |
|---|---:|---:|---:|---:|---:|
| 2017-05-15 | 52,012 | 101 | 0.080629 | 0.950371 | 0.010063 |
| 2017-05-22 | 53,332 | 99 | 0.043133 | 0.938121 | 0.010150 |
| 2017-05-29 | 50,586 | 93 | 0.032321 | 0.939179 | 0.010236 |
| 2017-06-05 | 49,182 | 110 | 0.048964 | 0.935602 | 0.011875 |

Every cutoff outperformed its no-information positive-rate baseline. ROC AUC
was comparatively stable, while average precision varied materially. Future
experiments must report both pooled and per-cutoff metrics rather than optimize
only the pooled result.

## Coefficient and support audit

The largest absolute coefficients were mainly country and traffic-source
indicators. Several high coefficients had low support, for example:

| Category | Train rows | Positives | Positive rate |
|---|---:|---:|---:|
| `connect.googleforwork.com` | 204 | 5 | 0.024510 |
| `seroundtable.com` | 63 | 2 | 0.031746 |
| Nicaragua | 388 | 2 | 0.005155 |
| Kuwait | 1,494 | 4 | 0.002677 |
| Dealspotr | 930 | 9 | 0.009677 |

These coefficients are predictive associations, not causal effects. They are
also not conventional odds ratios relative to one omitted reference category:
the model uses a full one-hot basis, an intercept, correlated predictors, and
L2 regularization. Rare-category grouping and geography/traffic-source feature
ablations are therefore required controlled experiments.

The numeric coefficient directions included plausible recency and engagement
signals: `days_since_last_session` and `bounce_rate_30d` were negative, while
`prior_purchase_sessions_30d`, `active_days_30d`, and recent sessions were
positive. Individual coefficients should still not be interpreted causally
because many numeric features overlap or are derived from one another.

## Constant device-diversity feature audit

`distinct_device_categories_30d` was constant at 1 across all 2,216,532
training visitor-cutoff rows:

| Statistic | Value |
|---|---:|
| Missing values | 0 |
| Unique values | 1 |
| Mean | 1.0 |
| Standard deviation | 0.0 |

A source-level audit of `sessions_v1` found:

| Source statistic | Value |
|---|---:|
| Distinct visitors | 714,167 |
| Visitors with one device category | 714,167 |
| Visitors with multiple device categories | 0 |
| Maximum categories per visitor | 1 |

The SQL construction was correct: it used
`COUNT(DISTINCT s.device_category)` over the point-in-time history window. The
constant result therefore reflects the source identity/data structure rather
than an aggregation bug. Because modeling rows require at least one historical
session, the count is necessarily one for every modeled row.

After standardization this feature becomes an all-zero column, so its fitted
coefficient is exactly zero and it cannot affect predictions.

Decision:

- preserve the field in the completed modeling_v1 baseline for reproducibility;
- remove it from the next versioned Python model-feature contract;
- keep `last_device_category`, which still varies between visitors;
- add zero-variance profiling to future training workflows;
- do not interpret `visitor_id` as a verified cross-device human identity.
