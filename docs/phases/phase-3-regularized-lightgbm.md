# Phase 3 — Issue #50 Regularized LightGBM

## Objective

Determine whether a deliberately regularized boosted-tree model can improve
the fixed default LightGBM candidate while remaining competitive with the
Logistic benchmark under the same temporal validation and Top-K protocol.

The default LightGBM is not the null benchmark. Logistic remains the model to
beat: validation AP `0.0478944905` and expected Lift@1% `25.287389`.

## Inputs fixed by Issue #22

- remove `distinct_device_categories_30d` because it is constant in train;
- use `OneHotEncoder(min_frequency=500,
  handle_unknown="infrequent_if_exist")`;
- retain time-on-site provisionally;
- retain all nonconstant feature groups;
- fit on train and evaluate on validation only;
- keep test locked.

## Why default LightGBM failed

The default model used 31 leaves, unlimited depth, 20 observations per leaf,
no row or column sampling, and no L1/L2 regularization. On only 3,635 positive
training rows, this permits splits based on narrow patterns. It produced AP
`0.034298`, below Logistic, and log loss `0.018794`, worse than both Logistic
and the dummy prior. Scores reached exactly zero and one, indicating damaging
overconfidence on some validation rows.

This result rejects that configuration, not the LightGBM family.

## Internal temporal early stopping

The outer validation set is not used to choose the number of trees. Within the
train split:

1. the last four training cutoffs form the early-stopping tail;
2. the immediately preceding cutoff is purged;
3. all earlier cutoffs fit the temporary model and preprocessor;
4. early stopping maximizes average precision;
5. the selected tree count is fixed;
6. preprocessing and LightGBM are refit on the complete train split;
7. outer validation is scored once without refitting.

This does not create a new independent test set. It prevents the outer
validation result from directly choosing boosting rounds.

## Candidate chain

| Candidate | Main changed factor | Hypothesis |
|---|---|---|
| R0 | Issue #22 representation, fixed 100 trees | isolate representation change |
| R1 | internal early stopping | select tree count without outer validation |
| R2 | 15 leaves, depth 5, 500 rows/leaf | prevent narrow rare-pattern leaves |
| R3 | L1 0.5 and L2 5.0 | shrink noisy split contributions |
| R4 | 80% row and column sampling | improve temporal generalization |
| R5 | square-root imbalance weight | ranking sensitivity, not probability default |

The sequence is diagnostic. It is not a large hyperparameter search and does
not claim globally optimal values.

## Probability warning for R5

LightGBM documents that imbalance weighting can improve aggregate
classification performance while producing poor individual class probability
estimates. R5 is therefore eligible only as a ranking sensitivity result. Its
raw log loss and Brier score must be reported, and calibration would be a
separate later step.

## Commands

Install and test:

```bash
python -m pip install -e ".[dev,tree-lightgbm]"
pytest tests/test_regularized_lightgbm.py tests/test_evaluation.py tests/test_mlflow_tracking.py
```

Run all candidates once from a clean Git worktree:

```bash
python -m purchase_propensity.experiments.run_regularized_lightgbm \
  --candidate all \
  --verbosity 1
```

Validate the six current MLflow runs:

```bash
python -m purchase_propensity.experiments.validate_regularized_lightgbm
```

Run one named candidate only when debugging:

```bash
python -m purchase_propensity.experiments.run_regularized_lightgbm \
  --candidate lgbm_r2_leaf_constrained \
  --verbosity 1
```

## MLflow outputs

Each candidate enters `purchase-propensity-phase3-validation` with:

- candidate parameters and hypothesis;
- selected tree count and inner temporal cutoffs;
- pooled and per-cutoff probability metrics;
- within-cutoff Precision/Recall/Lift@K;
- weekly minimum and maximum Lift@1%;
- differences from Logistic and default LightGBM;
- early-stopping history;
- feature importance;
- fitted Pipeline artifact;
- Git commit and dirty status;
- `test_accessed=false`.

## Acceptance criteria

### Engineering

- [ ] All new and existing selected tests pass.
- [ ] The modeling contract contains 24 nonconstant raw features.
- [ ] The transformed width reflects rare-category grouping.
- [ ] Inner fit, purge, and early-stopping cutoff sets are non-overlapping.
- [ ] The outer validation set never enters early stopping.
- [ ] Every selected tree count is inside `[1, max_estimators]`.
- [ ] Final models are refit on all 2,216,532 train rows.
- [ ] Validation contains 205,112 rows and 403 positives.
- [ ] Every run logs `git.dirty=false` and `test_accessed=false`.
- [ ] All scores are finite and inside `[0, 1]`.
- [ ] Registry contains one current run per six candidate names.

### Scientific

- [ ] Compare every candidate with Logistic and default LightGBM.
- [ ] Primary metric is validation average precision.
- [ ] Business metric is within-cutoff expected Lift@1%.
- [ ] Report log loss and Brier score; do not hide weighting damage.
- [ ] Inspect all four weekly cutoffs and minimum weekly Lift@1%.
- [ ] Do not select a candidate from one favorable week.
- [ ] Treat gain importance as diagnostic, not causal evidence.
- [ ] Do not open test even if no candidate beats Logistic.

## Decision rule

A LightGBM candidate is shortlisted only if it materially improves default
LightGBM and is competitive with Logistic on AP and Lift@1%, without severe
weekly instability. A weighted model with better ranking but poor probability
quality may advance only to the later calibration experiment, never directly
as the final probability model.

## Official references

- LightGBM parameters:
  <https://lightgbm.readthedocs.io/en/stable/Parameters.html>
- LightGBM early stopping:
  <https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.early_stopping.html>
- LightGBM Python package introduction:
  <https://lightgbm.readthedocs.io/en/stable/Python-Intro.html>
- LightGBM scikit-learn API:
  <https://lightgbm.readthedocs.io/en/stable/Python-API.html>

## Observed validation results

All six current MLflow runs passed the Issue #50 acceptance checks with
`git.dirty=false` and `test_accessed=false`.

| Candidate | Trees | AP | ROC AUC | Log loss | Brier | Lift@1% | Weekly minimum Lift@1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0 rare fixed 100 | 100 | 0.031555 | 0.925800 | 0.028183 | 0.002681 | 24.792 | 19.349 |
| R1 internal early stopping | 49 | 0.035492 | 0.926310 | 0.011853 | 0.001984 | 26.031 | 21.499 |
| R2 leaf constrained | 145 | 0.055201 | 0.946177 | 0.010298 | 0.001908 | 29.006 | **25.799** |
| R3 L1/L2 regularized | 354 | 0.059395 | 0.946506 | 0.010270 | 0.001900 | 28.138 | 20.424 |
| R4 stochastic regularized | 168 | **0.063404** | **0.946933** | **0.010212** | **0.001895** | **29.998** | 24.724 |
| R5 weighted sensitivity | 362 | 0.040748 | 0.932000 | 0.049211 | 0.010082 | 29.502 | 23.649 |

The Logistic benchmark had AP `0.047894`, ROC AUC `0.940923`, log loss
`0.010563`, Brier `0.001913`, expected Lift@1% `25.287`, and minimum weekly
Lift@1% `23.649`.

### Sequential interpretation

R0 showed that rare-category grouping alone did not repair the default tree
model. R1 showed that an internally selected tree count substantially repaired
probability loss but did not make ranking competitive with Logistic.

R2 was the structural turning point. Increasing minimum leaf support and
limiting tree depth raised AP from `0.035492` to `0.055201`, raised Lift@1%
from `26.031` to `29.006`, and produced the strongest minimum weekly Lift.
This supports the hypothesis that the default candidate overfit narrow local
patterns.

R3 improved pooled AP and probability losses but reduced Lift@1% and reduced
minimum weekly Lift from `25.799` to `20.424`. L1/L2 regularization was useful
in aggregate but did not provide acceptable temporal stability by itself.

R4 added row and column sampling and produced the best pooled result on every
reported probability and ranking metric. Its minimum weekly Lift remained
above Logistic, although it was lower than R2. R4 is therefore the leading
validation candidate and R2 remains the stability-oriented comparator.

R5 demonstrated the documented probability cost of class weighting. Although
its Lift@1% remained high, AP fell below Logistic and log loss and Brier became
substantially worse. Calibration cannot repair its weaker ranking, so R5 is
not shortlisted.

## Issue #50 decision

- Shortlist R4 `lgbm_r4_stochastic_regularized` as the validation leader.
- Retain R2 `lgbm_r2_leaf_constrained` as a stability comparator.
- Reject R0, R1, R3, and R5 from the final-model shortlist.
- Do not access test.
- Compare the shortlisted LightGBM candidates with CatBoost, the ranking
  candidate, and later observation-window experiments before final selection.
