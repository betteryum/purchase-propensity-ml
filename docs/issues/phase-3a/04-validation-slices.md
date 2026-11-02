# Audit predefined validation slices

## Purpose

Check whether pooled performance hides materially weaker behavior in three
predefined, business-relevant validation slices. This is descriptive robustness
analysis, not subgroup-specific model tuning.

## Locked scope

- Data: complete Phase 3 validation split only.
- Models: fixed R4 seed-42 and approved Logistic baseline.
- Predictions: frozen artifacts only; no fit or threshold selection.
- Test access: forbidden.

## Predefined slice families

1. Purchase history:
   - `prior_purchase_sessions_30d = 0`
   - `prior_purchase_sessions_30d > 0`
2. Last device category:
   - desktop
   - mobile
   - tablet
   - unknown/other, if present
3. Thirty-day activity:
   - exactly 1 session
   - 2 to 3 sessions
   - 4 or more sessions

Do not add or redefine slices after viewing metrics. Values not matching a declared
category must be reported as unknown/other rather than silently dropped.

## Required metrics

For each model and slice report:

- rows, unique visitors, positives and prevalence;
- AP, ROC AUC when both classes are present, log loss and Brier;
- Precision@1%, Recall@1% and Lift@1%;
- number of represented cutoffs;
- R4-minus-Logistic difference.

Any slice with fewer than 30 positives must be flagged `insufficient_positive_support`.
Its metrics may be shown but cannot support a strong comparative conclusion.

## Deliverables

- Versioned slice definitions.
- Reusable slice-audit runner and validator.
- Tests that every validation row is accounted for exactly once within each slice family.
- CSV/JSON scorecard and compact visualization.
- MLflow audit run tagged `experiment_family=validation_slice_audit`,
  `test_accessed=false`, and Git metadata.
- Written limitations, including the distinction between propensity and causal uplift.

## Acceptance criteria

- [ ] Slice definitions exactly match this issue and were not chosen from results.
- [ ] Every validation row belongs to exactly one group per slice family.
- [ ] R4 and Logistic are evaluated on identical rows within every slice.
- [ ] No fitting, calibration, threshold optimization or subgroup-specific tuning occurs.
- [ ] Counts, positives, prevalence and represented cutoffs are reported before performance metrics.
- [ ] Slices with fewer than 30 positives are flagged and interpreted cautiously.
- [ ] Undefined metrics are preserved with an explicit reason, not converted to zero.
- [ ] All declared slices are retained, including unfavorable results.
- [ ] MLflow stores configuration, scorecard, plots and Git metadata.
- [ ] No test data or final-test evidence is read.
- [ ] Acceptance does not require equal slice performance or R4 superiority.
- [ ] The final model and final-test conclusion remain unchanged.

## Non-acceptance triggers

- Adding slices because they make results look interesting.
- Removing low-performing groups without a documented data-quality reason.
- Claiming that high propensity implies incremental marketing treatment effect.
- Any subgroup-specific model change based on this audit.
