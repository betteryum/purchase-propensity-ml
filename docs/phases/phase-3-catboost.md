# Phase 3 — Issue #51: CatBoost native-categorical candidate

## Outcome sought

This issue asks a controlled question:

> Does a tree model that consumes the six categorical fields natively rank
> future purchasers better than the regularized LightGBM leader, while keeping
> the same leakage-safe temporal protocol?

This is not an unrestricted hyperparameter search. It introduces one new model
family, then changes regularization and row sampling in two explicit steps.

## Evidence inherited from earlier issues

The approved validation benchmarks are:

| Model | AP | Lift@1% | Weekly minimum Lift@1% | Role |
|---|---:|---:|---:|---|
| Logistic Regression | 0.047894 | 25.287 | 23.649 | linear benchmark |
| LightGBM R2 | 0.055201 | 29.006 | 25.799 | stable tree comparator |
| LightGBM R4 | 0.063404 | 29.998 | 24.724 | current validation leader |

Issue #22 also established that:

- `distinct_device_categories_30d` is constant and must be dropped;
- `time_on_site_seconds_30d` is retained with its measurement caveat;
- all six feature groups remain useful enough to retain;
- rare grouping was useful for one-hot models, but CatBoost must receive raw
  category strings because native categorical handling is the experiment.

## Why CatBoost is a legitimate industrial candidate

CatBoost is gradient boosting designed to handle categorical predictors without
requiring a manually one-hot-encoded matrix. Its ordered target statistics were
designed to reduce target leakage in category encoding. The official algorithm
description states that category statistics for an object use preceding objects
in a permutation rather than that object's own label.

References:

- [CatBoost categorical-feature transformation](https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic)
- [CatBoostClassifier API](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier)
- [CatBoost fit and early stopping](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier_fit)
- [CatBoost `has_time`](https://catboost.ai/docs/en/references/training-parameters/common#has_time)
- [CatBoost PRAUC metric](https://catboost.ai/docs/en/concepts/loss-functions-classification#PRAUC)

Native categorical handling does not make time leakage impossible by itself.
This dataset contains repeated weekly rows for a visitor. A random order could
put a later cutoff for visitor A before an earlier cutoff for visitor A while
constructing ordered category statistics. Therefore this implementation:

1. sorts rows by `cutoff_date`, then `visitor_id`;
2. sets `has_time=True`, so CatBoost uses the supplied order instead of a random
   permutation;
3. performs early stopping only on the last four training cutoffs;
4. leaves one weekly cutoff purged between inner fit and early stopping;
5. never reads the outer test split.

This is a conservative project decision built on CatBoost's documented
`has_time` behavior and our repeated visitor-cutoff data structure.

## Representation

CatBoost receives 24 raw predictors:

- 18 numeric fields;
- 6 categorical fields;
- no constant device-diversity field;
- no one-hot encoding;
- no class weighting.

Numeric missing values are filled with medians learned on the relevant training
partition only. Categorical missing values become the literal
`__MISSING__`. The adapter returns a named pandas DataFrame, and the classifier
is told the six categorical feature names.

Why no class weighting? Issue #50 showed that moderate positive weighting
damaged AP, log loss and Brier score. This issue changes the model family, not
the training objective's implied class prior.

## Controlled candidate sequence

| Candidate | Main change | Hypothesis |
|---|---|---|
| C0 native time baseline | native categories + ordered time | native category statistics beat one-hot trees |
| C1 depth regularized | depth 6→5, stronger L2/random strength | simpler trees reduce sparse category overfit |
| C2 Bernoulli stochastic | Bayesian bootstrap→80% row sampling | sampling improves temporal generalization |

All candidates use CPU, `Plain` boosting, learning rate 0.05, fixed seed 42,
and a maximum of 1,500 iterations. CPU is intentional: Issue #53 owns the GPU
challenger, and changing both algorithm and hardware path here would weaken the
controlled comparison.

## Training protocol

For each candidate:

1. Load only complete `train` and `validation` snapshots.
2. Sort both splits by cutoff and visitor.
3. Use early training cutoffs for fitting.
4. Purge one cutoff.
5. Use the final four train cutoffs for early stopping with CatBoost PRAUC.
6. Record the selected iteration count.
7. Refit on all training rows with that fixed count.
8. Score validation without refitting.
9. Calculate the shared sklearn AP, ROC AUC, log loss, Brier score and Top-K
   metrics.
10. Register metrics, parameters, ordering rules, model and feature importance
    in the existing MLflow validation experiment.

CatBoost PRAUC selects the iteration count inside training only. The final
comparison uses the project's shared sklearn average precision implementation,
so all model families remain comparable.

## Decision rule

Do not select a candidate from AP alone. Compare:

1. validation AP (primary ranking quality);
2. expected Lift@1% (marketing shortlist value);
3. minimum weekly Lift@1% (temporal stability);
4. log loss and Brier score (probability quality);
5. complexity and fit time.

A CatBoost result below R4 is still useful evidence: it means native categorical
statistics did not compensate for this dataset's small number of categorical
fields and extreme label sparsity under the fixed protocol. It must not trigger
test access or an uncontrolled search.

## Acceptance criteria

The issue is complete only when:

- all CatBoost/unit tests pass;
- exactly three current Issue #51 MLflow runs exist;
- every run has `git.dirty=false` and `test_accessed=false`;
- every run reports 205,112 validation rows and 403 positives;
- every run reports 24 raw, 18 numeric and 6 native categorical features;
- `has_time=True` and the ordering columns are logged;
- selected iterations are between 1 and 1,500;
- shared probability, Top-K and weekly metrics are present;
- model, early-stopping evidence, candidate spec and feature importance are
  stored as MLflow artifacts;
- results are compared with Logistic and LightGBM R4, not silently promoted;
- the test split remains locked.

Run the mechanical acceptance check with:

```bash
python -m purchase_propensity.experiments.validate_catboost
```

Expected first line:

```text
Issue #51 acceptance checks passed
```
