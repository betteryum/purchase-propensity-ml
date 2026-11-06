# Phase 3 — Unified probability and Top-K evaluation

## Objective

Replace model-specific metric implementations with one tested protocol, then
compare all saved baselines on the same validation rows without refitting or
accessing test.

## Probability metrics

The common module computes pooled and per-cutoff average precision, ROC AUC,
log loss, Brier score, threshold diagnostics, and score quantiles. Average
precision is the main whole-ranking summary for this rare outcome. Accuracy at
0.5 remains diagnostic only.

## Operational Top-K metrics

Ranking occurs independently within each weekly cutoff. For each cutoff:

```text
selected_count = max(1, ceil(cutoff_rows * top_fraction))
```

Fixed fractions are 0.1%, 0.5%, 1%, 5%, and 10%.

```text
Precision@K = positives in selected list / selected list size
Recall@K = positives in selected list / all cutoff positives
Lift@K = Precision@K / cutoff prevalence
```

The primary operational comparison is Lift@1%, accompanied by Precision@1%
and Recall@1%.

## Tie policy

The operational list orders by descending score and then a stable hash of
`visitor_id`. The evaluator records the score and size of the tie group crossing
the K boundary.

Deterministic selection can give a no-information model an accidental lift
above or below one. Therefore tie-aware expected metrics are also reported. If
a tie group crosses the boundary, expected positives equal the remaining slots
times the positive fraction within the tied group. A model with identical
scores for every row therefore has expected Lift@K exactly one.

Both are retained:

- deterministic metrics describe the reproducible operational list;
- tie-aware expected metrics support fair model comparison.

## Aggregation

- Micro metrics combine selected counts and true positives across cutoffs. Micro
  lift divides total model true positives by the sum of each cutoff's
  `selected_count × cutoff prevalence`. This is the expected number of hits from
  making a random list with the same capacity in every week.
- Macro metrics average weekly metrics equally.
- Every weekly result is retained to expose temporal instability.

Global ranking across validation weeks is prohibited because the product
creates one new list independently at each scoring cutoff.

## Scorecard outputs

The evaluator loads saved Dummy, Logistic, and LightGBM artifacts, reads
validation once, and calls only `predict_proba`:

- `reports/metrics/model_scorecard.json`;
- `reports/metrics/model_scorecard.csv`;
- `reports/metrics/model_weekly_topk.csv`.

No model is fitted and test remains locked.

Model artifact locations are stored as repository-relative paths. Absolute
home-directory paths such as `<HOME_DIRECTORY>/...` are never written to
shareable scorecards.

## Acceptance criteria

- [ ] Probability metrics live in one shared module.
- [ ] Top-K is calculated independently within each cutoff.
- [ ] Capacity uses ceiling and a minimum of one row.
- [ ] Fractions are 0.1%, 0.5%, 1%, 5%, and 10%.
- [ ] Deterministic tie-breaking is independent of input row order.
- [ ] Boundary tie information is recorded.
- [ ] All-tied scores have expected Lift@K equal to one.
- [ ] Perfect ranking produces expected precision, recall, and lift.
- [ ] Micro, macro, and per-cutoff metrics are saved.
- [ ] All saved models use exactly the same validation rows.
- [ ] Existing pooled metrics reproduce prior values within tolerance.
- [ ] Test is not loaded or scored.
- [ ] JSON and two CSV scorecards are generated.
- [ ] Generated scorecards do not contain local absolute paths.

## References

- <https://scikit-learn.org/stable/modules/model_evaluation.html>
- <https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html>

## Commands

```bash
pytest \
  tests/test_feature_contract.py \
  tests/test_preprocessing.py \
  tests/test_dummy_baseline.py \
  tests/test_logistic_baseline.py \
  tests/test_lightgbm_baseline.py \
  tests/test_evaluation.py
```

```bash
python -m purchase_propensity.evaluation.evaluate_saved_models
```

