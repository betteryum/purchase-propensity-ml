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
