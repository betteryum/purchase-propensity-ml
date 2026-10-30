# Phase 3 — LightGBM tree-based candidate

## Research question

Holding the data, preprocessing, temporal split, and metrics fixed, does a
nonlinear boosted-tree estimator improve validation performance over the
Logistic Regression baseline?

## Authoritative references

- LightGBM Python API — `LGBMClassifier`:
  <https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html>
- LightGBM parameter reference:
  <https://lightgbm.readthedocs.io/en/stable/Parameters.html>
- LightGBM algorithm features:
  <https://lightgbm.readthedocs.io/en/stable/Features.html>

## Controlled comparison

The first tree candidate intentionally reuses the approved 25-feature sklearn
preprocessor. This holds the model matrix constant and changes only the final
estimator. Numeric scaling is unnecessary for tree split ordering, but it is a
monotonic transformation and does not prevent the controlled comparison.

Native LightGBM categorical handling is a separate future experiment because
changing both estimator and representation would make the source of any gain
ambiguous.

## Fixed candidate configuration

- estimator: `LGBMClassifier`;
- boosting: `gbdt`;
- trees: 100;
- learning rate: 0.1;
- leaves: 31;
- maximum depth: unlimited;
- minimum child samples: 20;
- row sampling: none;
- column sampling: none;
- L1/L2 tree regularization: 0/0;
- class weights: none;
- random seed: 42;
- deterministic CPU mode: enabled;
- column-wise histogram construction: forced;
- early stopping: not used;
- fit: train only;
- evaluation: validation only;
- test: locked.

These are an untuned near-default LightGBM baseline. In particular, validation
is not used to choose the number of trees. Later experiments may vary one
factor at a time.

## Why class weighting is excluded

As with Logistic Regression, weighting the rare positive class changes the
optimization target and may distort raw probabilities. It is a controlled
experiment, not part of the fixed candidate.

## Why early stopping is excluded

Using validation for early stopping chooses the tree count based on validation.
Reporting the same validation score as if it came from a fully fixed model then
understates model-selection optimism. The baseline therefore fixes 100 trees.

## Outputs

- `reports/metrics/lightgbm_baseline_validation.json`
- `reports/model_diagnostics/lightgbm_feature_importance.csv`
- `artifacts/models/lightgbm_baseline.joblib`

Gain importance measures how much LightGBM's training objective improved at
splits using each transformed feature. It is not causal, may favor features
with more splitting opportunities, and must not replace held-out ablation.

## Engineering acceptance criteria

- [ ] LightGBM is installed from the project optional dependency.
- [ ] All prior tests and three LightGBM tests pass without skips.
- [ ] Complete train and validation manifest totals are verified.
- [ ] The saved object contains preprocessing and LightGBM in one Pipeline.
- [ ] Configuration matches the fixed candidate above.
- [ ] Exactly 100 trees are fitted.
- [ ] Fit occurs on train only.
- [ ] Validation is scored without refitting.
- [ ] Test and purged splits are not read.
- [ ] Transformed width matches the Logistic baseline.
- [ ] All 205,112 validation probabilities are finite and in `[0, 1]`.
- [ ] Scores are nonconstant.
- [ ] Pooled and four per-cutoff metrics are saved.
- [ ] Comparisons to both Dummy and Logistic are saved.
- [ ] Feature-importance rows match transformed feature count.
- [ ] JSON records `test_accessed: false`.

## Scientific interpretation

Tree performance is an experimental result, not an engineering pass condition.
Compare AP, ROC AUC, log loss, Brier score, and every validation cutoff with the
fixed Logistic baseline. A higher pooled AP does not justify selection if the
gain is unstable across weeks or probability quality deteriorates materially.

## Commands

```bash
python -m pip install -e ".[dev,tree-lightgbm]"
```

```bash
pytest \
  tests/test_feature_contract.py \
  tests/test_preprocessing.py \
  tests/test_dummy_baseline.py \
  tests/test_logistic_baseline.py \
  tests/test_lightgbm_baseline.py
```

```bash
python -m purchase_propensity.models.train_lightgbm --verbosity 1
```

## Observed results

The fixed candidate trained 100 trees on 2,216,532 rows in 25.16 seconds.
Twenty-five raw features produced 514 transformed columns. LightGBM retained
408 columns as potentially usable and assigned positive gain to 105 columns.

| Metric | Dummy prior | Logistic baseline | LightGBM baseline |
|---|---:|---:|---:|
| Average precision | 0.001965 | **0.047894** | 0.034298 |
| ROC AUC | 0.500000 | **0.940923** | 0.917706 |
| Log loss | 0.014238 | **0.010563** | 0.018794 |
| Brier score | 0.001961 | **0.001913** | 0.002300 |

Relative to Logistic Regression, LightGBM average precision was 28.39 percent
lower, log loss was 77.93 percent higher, and Brier score was 20.22 percent
higher. LightGBM still ranked substantially better than the prior baseline,
but its probability losses were worse even than the prior baseline.

### Threshold and probability diagnostics

At threshold 0.5, LightGBM produced 13 true positives, 97 false positives,
390 false negatives, and 204,612 true negatives. This threshold is not the
marketing operating rule, but it shows that the model produced more extreme
positive scores than Logistic Regression.

Validation probability quantiles were:

| Quantile | Probability |
|---:|---:|
| Minimum | 0.000000 |
| 50% | 0.0000299 |
| 90% | 0.0036576 |
| 99% | 0.0325776 |
| 99.9% | 0.1920624 |
| Maximum | 1.000000 |

The observed range reached both numerical endpoints zero and one. Together
with the poor log loss, this indicates that probability confidence requires
substantial attention; a useful ranking model can still receive poor log loss
when some incorrect predictions are too confident.

### Temporal validation

| Cutoff | Average precision | ROC AUC | Log loss |
|---|---:|---:|---:|
| 2017-05-15 | 0.044659 | 0.930834 | 0.016852 |
| 2017-05-22 | 0.027990 | 0.898105 | 0.019034 |
| 2017-05-29 | 0.031866 | 0.922251 | 0.017217 |
| 2017-06-05 | 0.040671 | 0.917703 | 0.022212 |

LightGBM underperformed Logistic Regression on average precision, ROC AUC,
and log loss in every validation cutoff. The pooled result is therefore not
caused by one anomalous week.

## Feature-importance audit

Only 105 of 514 transformed columns received positive gain. The first two
features accounted for approximately 64.35 percent of total gain, and the
first nine accounted for approximately 92.27 percent.

The dominant features were:

| Feature | Gain fraction | Split count |
|---|---:|---:|
| `time_on_site_seconds_30d` | 0.436278 | 371 |
| `days_since_last_session` | 0.207219 | 330 |
| `last_traffic_medium_organic` | 0.058054 | 16 |
| `last_operating_system_Macintosh` | 0.054226 | 79 |
| `hits_30d` | 0.044922 | 190 |
| `last_operating_system_Windows` | 0.038815 | 36 |

Low-support countries appeared in the importance table, but they did not
dominate total gain. The result therefore does not support a simple explanation
that rare traffic-source categories alone caused the performance gap.

Gain importance is a training diagnostic and is biased toward features with
more possible split points. The heavy use of continuous time-on-site and
recency features must be investigated with held-out ablation and distribution
audits rather than interpreted as causal importance.

## Experiment decision

The fixed default LightGBM candidate is not promoted over Logistic Regression.
Logistic remains the leading baseline because it performed better on every
pooled metric and every validation cutoff, while also producing substantially
better probability losses.

This result does not reject all boosted-tree models. It rejects this exact
pre-registered configuration. Any subsequent tree experiment must be recorded
as a new run and change one major factor at a time, such as minimum child size,
regularization, rare-category grouping, or native categorical representation.

The test split remains locked.
