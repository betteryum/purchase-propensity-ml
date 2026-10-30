# Phase 3 — scikit-learn preprocessing contract

## Objective

Convert the 25 approved point-in-time features into a reproducible matrix for
the linear baseline without allowing identifiers, labels, split markers, or
future audit fields to enter the estimator.

This is a preprocessing baseline, not the final feature-engineering decision.

## Data roles

| Role | Columns | Treatment |
|---|---:|---|
| Numeric predictors | 19 | Median imputation, then standardization |
| Categorical predictors | 6 | Most-frequent imputation, then one-hot encoding |
| Row identity | 2 | Retained as metadata; never passed to the estimator |
| Split marker | 1 | Controls the workflow; never passed to the estimator |
| Target | 1 | Passed separately as `y`; never transformed with `X` |
| Audit/future columns | 8 | Not downloaded for modeling and forbidden by contract |

## Fixed baseline design

### Numeric features

`SimpleImputer(strategy="median")` is robust to extreme positive values such
as revenue, hits, and time-on-site relative to mean imputation. The statistic
is learned only from training rows.

`StandardScaler()` puts counts, rates, recency, and revenue on comparable
scales. This matters for Logistic Regression because the optimization and L2
penalty operate on coefficient magnitudes. The scaler's means and standard
deviations are learned only from training rows.

### Categorical features

`SimpleImputer(strategy="most_frequent")` is a defensive fallback. The SQL
staging table is expected to contain `unknown`, so material missingness should
be investigated rather than silently accepted.

`OneHotEncoder(handle_unknown="ignore")` creates the numeric indicators needed
by a linear model. A category first observed in validation or later production
data becomes all zeros for that field instead of crashing or changing the
trained column layout.

The encoder returns a sparse matrix because the one-hot block is mostly zero.
Do not call `.toarray()` on the full dataset.

### Column control

`ColumnTransformer(remainder="drop")` selects columns by the versioned feature
contract. An accidental new column cannot silently enter the model.

## Fit/transform rule

1. Build the split in SQL before preprocessing.
2. Fit the preprocessor on `data_split == "train"` only.
3. Transform validation using that already-fitted object.
4. Use validation for model and experiment decisions.
5. Keep test locked until the final model is selected.
6. Transform test once with the selected, train-fitted pipeline.

Calling `fit`, `fit_transform`, or a combined train+validation fit before model
selection on validation/test data is a leakage failure.

## Deliberately deferred experiments

The following choices are not part of the fixed baseline:

- `log1p` transforms for skewed count/revenue variables;
- rare-category grouping or `min_frequency`;
- missing-value indicators;
- hand-built interaction terms;
- target encoding;
- SMOTE or other resampling;
- class weighting;
- preprocessing for the tree-based candidate.

Each potentially useful change must be tested as one controlled experiment
against the same temporal validation protocol. Class weighting belongs to the
model configuration. A tree model may use a different compatible preprocessor;
fair comparison means identical rows, labels, splits, and metrics, not forcing
all model families through an inappropriate transform.

## Acceptance criteria

The task is complete only if all are true:

- [ ] The contract exposes exactly 19 numeric and 6 categorical predictors.
- [ ] `X` contains exactly those 25 predictors and no forbidden column.
- [ ] `y` is binary and stored separately from `X`.
- [ ] `(visitor_id, cutoff_date)` is unique and retained only as metadata.
- [ ] Missing numeric and categorical values transform without NaN or infinity.
- [ ] A category unseen during fit transforms without an exception.
- [ ] Validation transformation has the same output width as training.
- [ ] Output is sparse and row count is unchanged.
- [ ] Output feature names are unique and match matrix width.
- [ ] Unit tests pass.
- [ ] The 2016-09-05 smoke snapshot passes the integration command.
- [ ] No validation or test frame is passed to `fit` or `fit_transform`.
- [ ] The design and deferred experiments are documented here.

## Commands

```bash
pytest tests/test_feature_contract.py tests/test_preprocessing.py
```

```bash
python -m purchase_propensity.features.validate_preprocessor \
  --split train \
  --cutoff 2016-09-05
```

Expected integration result:

- input shape is `(59752, 25)`;
- output row count is `59752`;
- output is sparse;
- all stored values are finite;
- positive target count is `115`;
- transformed feature-name count equals output width.

The exact output width is intentionally not hard-coded because it is learned
from the training categories. It must be fixed after fitting and remain
identical for validation and later test transformations.
