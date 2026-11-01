# Phase 3 — Issue #52: Cutoff-group ranking candidate

## Business question

The production action is not “classify every user at probability 0.5.” Each
week, marketing ranks eligible visitors and selects a limited top fraction.
Issue #52 therefore tests whether a learning-to-rank objective, trained with one
query group per weekly cutoff, improves the Top-1% list over the strongest
binary classifiers.

## Why the business group is `cutoff_date`

One row is one visitor-cutoff scoring occasion. Visitors scored on the same
cutoff compete for the same weekly marketing capacity. Therefore:

- query = `cutoff_date`;
- item = one visitor-cutoff row;
- relevance label = `future_purchase_14d` in `{0, 1}`;
- score = an arbitrary ranking margin;
- business evaluation = rank independently inside each cutoff.

LightGBM requires ranking rows to be contiguous by query and receives a `group`
array whose values are the number of rows in each query. Its official API also
requires a corresponding `eval_group` whenever an evaluation set is supplied.

## Discovered LightGBM query-size constraint

The first direct implementation used one whole cutoff as one LightGBM query.
It failed before fitting with:

```text
Number of rows 59752 exceeds upper limit of 10000 for a query
```

This is a LightGBM hard limit, while our weekly cutoffs contain approximately
45,000–99,000 rows. It is not a data error and cannot be changed through a
documented training parameter.

The corrected design keeps the business evaluation group unchanged but uses
deterministic training micro-queries:

1. order rows by cutoff;
2. inside each cutoff, order by a stable hash of `visitor_id`;
3. split the ordered rows into contiguous chunks of at most 10,000;
4. never use the target to form a chunk;
5. train LightGBM on the chunks;
6. early-stop and evaluate on the original complete weekly cutoff boundaries.

This is an explicit approximation: the training objective compares visitors
within deterministic subsets of a week, while final ranking metrics still rank
all visitors together within the full week. The shared model function can still
generalize across chunks, but the approximation must remain documented.

During the interface migration required by LightGBM 4.7, `eval_X` and `eval_y`
were initially passed as Python lists. The new API expects one validation matrix
directly, or a tuple when several validation matrices are supplied. Passing a
list containing a scipy sparse matrix caused `Data list can only be of ndarray
or Sequence`. The corrected implementation passes the single sparse matrix and
label vector directly, while `eval_group` remains a list aligned to the one
validation set. A small sparse-matrix fit test now protects this contract.

References:

- [LightGBM `LGBMRanker` API](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRanker.html)
- [LightGBM ranking parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html)
- [LightGBM LambdaRank advanced topics](https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html#lambdarank)

## Controlled experiment

The feature representation and tree-capacity controls are inherited from the
accepted LightGBM R4 candidate:

- 24 raw predictors;
- rare-category grouping threshold 500;
- 182 transformed predictors;
- 15 leaves, depth 5, and at least 500 rows per leaf;
- L1 0.5 and L2 5.0;
- 80% row and column sampling;
- no class weighting.

Only the objective changes:

| Candidate | Objective | Purpose |
|---|---|---|
| Q0 | `lambdarank` | pairwise ranking focused on the top of each weekly list |
| Q1 | `rank_xendcg` | official faster XE-NDCG alternative under the same tree controls |

For Q0, `lambdarank_truncation_level=110` is slightly above the Top-1% capacity
of a maximum-size 10,000-row training query. LightGBM documents this parameter
as the number of top results emphasized by LambdaRank and recommends relating
it to the desired NDCG cutoff.

## Temporal model-selection protocol

1. Sort train rows by `cutoff_date`, then `visitor_id`.
2. Fit the preprocessing representation on the inner-fit period only.
3. Form deterministic, label-free query chunks of at most 10,000 rows inside
   every inner-fit cutoff.
4. Purge one weekly cutoff.
5. Use the final four training cutoffs for early stopping.
6. Select tree count using a custom macro mean weekly NDCG@1% metric.
7. Refit the selected tree count on the complete training split.
8. Score validation once without refitting.
9. Keep test locked.

The custom early-stopping metric reconstructs the original weekly boundaries
and calculates `k = ceil(cutoff_rows * 0.01)` for each cutoff. Therefore model
training respects LightGBM's query limit while early stopping continues to
follow the actual weekly business capacity. LightGBM officially allows a
ranking custom metric with the signature `(y_true, y_pred, weight, group)`.

## Ranking margins are not probabilities

`LGBMRanker.predict()` produces ordering scores. They can be negative or greater
than one. They are valid for AP, ROC AUC, Precision@K, Recall@K and Lift@K, but
they are not purchase probabilities.

Therefore Issue #52 deliberately does not report:

- log loss;
- Brier score;
- a 0.5 classification threshold;
- probability calibration claims.

If a ranker reaches the final shortlist, probability calibration would require
a separate, explicitly validated mapping. Silently applying a sigmoid would
not make the margins calibrated probabilities.

## Selection criteria

The primary business metric is expected Lift@1%. Because a ranking objective
only identifies order within a query, raw margin levels are not guaranteed to
be directly comparable across different weeks. Pooled AP is therefore
descriptive; macro weekly AP and the within-cutoff Top-K metrics are more
faithful ranking diagnostics.

Supporting criteria are:

1. expected Recall@1%;
2. minimum weekly Lift@1%;
3. macro weekly and pooled average precision;
4. weekly consistency;
5. model complexity and fit time.

The ranker must beat LightGBM R4 on Lift@1% without causing an unacceptable
decline in worst-week lift. A higher AP alone is not sufficient.

## Detailed acceptance criteria

Issue #52 passes mechanically only when:

- unit tests for group construction and fractional NDCG pass;
- ranking rows are ordered by cutoff and stable visitor hash;
- the original data has 34 train cutoffs and 4 validation cutoffs;
- deterministic chunking produces 237 train queries and 23 validation queries;
- no training query exceeds 10,000 rows;
- query construction does not use the target;
- each group contains at least one positive label;
- both Q0 and Q1 have exactly one current MLflow run;
- both runs use 205,112 validation rows and 403 positives;
- both runs have `git.dirty=false` and `test_accessed=false`;
- both runs use 24 raw and 182 transformed features;
- the selected tree count is inside `[1, 2000]`;
- pooled and macro-weekly AP, ROC AUC, Precision@1%, Recall@1%, Lift@1%, and weekly min/max lift are logged;
- no log loss or Brier score is claimed for raw ranking margins;
- model, feature importance, candidate specification, and early-stopping evidence are MLflow artifacts;
- results are compared with R4, R2, and CatBoost C2;
- the locked test split remains unread.

Run:

```bash
python -m purchase_propensity.experiments.validate_ranking
```

Expected first line:

```text
Issue #52 acceptance checks passed
```

## Close condition

Do not close Issue #52 merely because the script finishes. Close it only if:

1. the mechanical validator passes;
2. the MLflow runs are clean and test-free;
3. the strongest ranking candidate is identified;
4. its Lift@1%, Recall@1%, AP, and weekly minimum are compared with R4/R2/C2;
5. a decision record states whether the ranker is shortlisted or rejected;
6. that decision record is committed and pushed.

After the results are reviewed, add the decision record, commit it, push it,
and close GitHub Issue #52 with a comment containing the metrics, decision,
takeaways, and confirmation that test was not accessed.
