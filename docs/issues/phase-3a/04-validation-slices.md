# Audit predefined validation slices

## Research question

Does pooled validation performance hide a model that works mainly for a subset
of visitor-cutoff rows, or materially weaker behavior in a predeclared business
segment?

This is a descriptive robustness audit. It does not search for slices, tune a
subgroup model, estimate causal marketing uplift, or reopen model selection.

## Frozen scope

- Data: complete Phase 3 validation split only, 205,112 rows and 403 positives.
- Predictions: the frozen paired R4 seed-42 and Logistic prediction snapshot
  from MLflow run `709af8f5af1d44b299f064cfa3a88803`.
- Slice features: only the three columns named below.
- Training, preprocessing, calibration and threshold selection: forbidden.
- Test data and test predictions: forbidden.
- Delta: R4 minus Logistic.
- Performance gate: none.

## Predefined partitions

Every validation row must belong to exactly one group within each family.

| Family | Source | Frozen groups |
|---|---|---|
| Purchase history | `prior_purchase_sessions_30d` | `no_prior_purchase_30d` for 0; `prior_purchase_30d` for values above 0 |
| Last device | `last_device_category` | `desktop`, `mobile`, `tablet`, `unknown_other` |
| Thirty-day activity | `sessions_30d` | `exactly_1_session`, `2_to_3_sessions`, `4_plus_sessions` |

Device values are stripped and lowercased. Anything other than the three known
device values, including missing or empty values, is retained in
`unknown_other`. Numeric slice columns must be finite non-negative or positive
integer counts as applicable. Missing, fractional, negative or out-of-contract
numeric values fail closed rather than being silently discarded.

No group may be added, removed, merged or split after metrics are observed.

## Metric semantics

For each of the nine slices, R4 and Logistic use the same rows. Report for each
model:

- rows, unique visitors, positives, prevalence and represented cutoffs;
- average precision;
- ROC AUC when both target classes are present;
- log loss and Brier score;
- tie-aware expected Precision@1%, Recall@1% and Lift@1%;
- support status.

Top 1% is calculated **within each slice and within each cutoff**. For each
represented cutoff, select `ceil(slice-cutoff rows × 0.01)`, with a minimum of
one row. This keeps the weekly decision timing and gives each slice the same
one-percent capacity interpretation. It is not the composition of the pooled
global top-one-percent list.

For every metric, report R4, Logistic and R4-minus-Logistic. Positive deltas
favor R4 for AP, ROC AUC, precision, recall and lift. Negative deltas favor R4
for log loss and Brier score.

Undefined metrics remain null with an explicit reason. They are never replaced
with zero.

If a predefined group has zero observed validation rows, it is still retained
in both model scorecards with `rows=0`,
`insufficient_positive_support`, and null metrics carrying the explicit reason
`empty_slice`. An empty declared group is a valid data-composition result, not
a reason to delete the group or fail the audit.

## Positive-support rule

Any slice with fewer than 30 positives is marked exactly:

```text
insufficient_positive_support
```

Metrics may be displayed, but that slice cannot support a strong comparative
conclusion. This is a predeclared interpretation rule, not a rule for deleting
the slice.

## Required evidence

- `configs/phase3a_validation_slices.yaml`
- reusable assignment and metric module;
- runner that loads validation-only features and frozen predictions;
- independent validator;
- unit tests for partition coverage, unknown handling, metric undefinedness,
  paired rows, delta direction and the absence of model fitting;
- 18-row model-slice scorecard in CSV and JSON;
- nine-row R4-minus-Logistic difference table;
- coverage and support summary JSON;
- compact AP and Lift@1% visualization;
- MLflow assignment snapshot, protocol files, metrics, tags and artifacts.

## Process acceptance

Issue #59 passes only if:

- the protocol remains bound to validation and the frozen Issue #58 prediction
  artifact;
- all 205,112 validation rows and all 403 positives are accounted for exactly
  once inside every family;
- all nine declared slices remain in the report;
- all 18 model-slice rows are retained;
- R4 and Logistic use identical rows within every slice;
- pooled predictions reproduce their source metrics within numerical tolerance;
- unknown device values are retained in `unknown_other`;
- invalid numeric slice values fail closed;
- low-support slices are flagged using the frozen 30-positive rule;
- undefined metrics remain null with explicit reasons;
- MLflow records a single current clean-worktree run and all artifacts;
- no model fitting, calibration, threshold optimization or subgroup tuning
  occurs;
- no result is used to change the selected model or seed;
- `test_accessed=false` throughout.

Acceptance does not require equal performance across slices, sufficient support
in every slice, or R4 superiority in any slice.

## Non-acceptance triggers

- adding or deleting a slice after inspecting results;
- silently dropping unknown devices or invalid feature values;
- evaluating R4 and Logistic on different rows;
- converting undefined metrics to zero;
- presenting a slice with fewer than 30 positives as strong evidence;
- subgroup-specific model or threshold changes;
- treating purchase propensity as incremental campaign response;
- reading test data, final-test predictions or the final-test receipt;
- replacing the selected R4 seed-42 artifact or locked Issue #26 result.
