# Phase 3A Issue #59 closeout — Predefined validation slices

## Status

**Accepted.** The frozen validation-slice audit retained all nine predefined
slices and all 18 model-slice rows. The independent validator passed after
recomputing assignments and metrics from the MLflow assignment snapshot.

This is a descriptive robustness audit. It does not estimate statistical
significance for individual slices, causal marketing uplift, or future-period
performance. It does not reopen model selection.

## Provenance

- Initial protocol commit: `bbebf4c`
- Pre-result empty-slice correction: `690c92c`
- Validator CSV round-trip correction: `f7387ea`
- MLflow run: `cf0560c621a8400b921d8ed1e1cb300c`
- Source prediction run: `709af8f5af1d44b299f064cfa3a88803`
- Source prediction identity:
  `11f1d7796ff85975491cb56d5ea8103ed35bf62e63e62ecac9f5dba2a2821e42`
- Assignment identity:
  `162721fe6053b0f9311f6c6f1b449f00974f8189f5d914d4a99a313a166ac39c`
- Evaluation split: validation only
- Rows / positives / cutoffs: 205,112 / 403 / 4
- Test access: `false`

The first execution stopped before producing metrics because the implementation
incorrectly rejected an empty predefined group. The correction retained empty
groups with zero counts and explicit `empty_slice` reasons, as required by the
predeclared protocol. No slice definition, support threshold, model or metric
was changed. The runner then completed from clean Git commit `690c92c`.

The first validator pass attempt exposed only a CSV representation difference:
an empty cutoff list was read as `NaN` rather than an empty string. The validator
was corrected to normalize that display column before comparing the complete
recomputed scorecard. No evidence metric was changed and the runner was not
rerun.

## Process acceptance

The independent validator reported:

```text
Issue #59 process acceptance passed.
All 205,112 validation rows belong to exactly one group per family.
All nine predefined slices and all 18 model-slice rows were retained.
R4 and Logistic used identical rows within every slice.
Undefined metrics retain explicit reasons; low-support slices are flagged.
No performance-direction or cross-slice-equality gate was applied.
No model was fit, tuned, calibrated, or selected.
test_accessed=false
```

Additional evidence confirms:

- each family accounts for all 205,112 rows and all 403 positives exactly once;
- frozen pooled R4 and Logistic metrics reproduce their Issue #58 source values
  to floating-point tolerance;
- all six repository reports match their MLflow artifacts;
- the row-level assignment snapshot matches the frozen prediction identity;
- all undefined metrics retain explicit machine-readable reasons;
- all slices with fewer than 30 positives are flagged;
- the run is finished, current and records `git.dirty=false`;
- no test data, final-test predictions or locked-test receipt was read.

## Support overview

| Family | Slice | Rows | Positives | Prevalence | Support |
|---|---|---:|---:|---:|---|
| Purchase history | No prior purchase | 201,025 | 286 | 0.1423% | Sufficient |
| Purchase history | Prior purchase | 4,087 | 117 | 2.8627% | Sufficient |
| Last device | Desktop | 136,183 | 390 | 0.2864% | Sufficient |
| Last device | Mobile | 60,996 | 13 | 0.0213% | Insufficient |
| Last device | Tablet | 7,933 | 0 | 0.0000% | Insufficient |
| Last device | Unknown/other | 0 | 0 | Undefined | Empty slice |
| Activity | Exactly 1 session | 176,089 | 194 | 0.1102% | Sufficient |
| Activity | 2–3 sessions | 24,801 | 138 | 0.5564% | Sufficient |
| Activity | 4+ sessions | 4,222 | 71 | 1.6817% | Sufficient |

Six slices have at least 30 positives. Mobile, tablet and unknown/other cannot
support strong comparative conclusions.

## Sufficient-support results

All values use the frozen within-slice, within-cutoff top-one-percent ranking
definition. Delta is R4 minus Logistic.

| Slice | R4 AP | Logistic AP | Δ AP | R4 Lift@1% | Logistic Lift@1% | Δ Lift |
|---|---:|---:|---:|---:|---:|---:|
| No prior purchase | 0.036400 | 0.033201 | +0.003199 | 26.202 | 22.359 | +3.843 |
| Prior purchase | 0.133045 | 0.096226 | +0.036819 | 10.822 | 6.660 | +4.162 |
| Desktop | 0.065158 | 0.048583 | +0.016576 | 23.553 | 19.713 | +3.840 |
| Exactly 1 session | 0.021117 | 0.016209 | +0.004908 | 25.227 | 21.108 | +4.119 |
| 2–3 sessions | 0.066540 | 0.038857 | +0.027682 | 14.386 | 12.228 | +2.158 |
| 4+ sessions | 0.166532 | 0.147472 | +0.019059 | 16.185 | 12.138 | +4.046 |

Within every sufficiently supported slice, R4 also has higher ROC AUC and
Precision@1%/Recall@1%, and lower log loss and Brier score. This is descriptive
directional consistency, not a slice-level confidence-interval claim.

## Purchase-history interpretation

Visitors with a prior purchase represent only 1.99% of validation rows but
29.03% of positives. Their prevalence is approximately twenty times that of
visitors without a prior purchase.

R4 improves AP by 0.036819 and Lift@1% by 4.162 in the prior-purchase slice.
Top-one-percent precision is 30.95% for R4 versus 19.05% for Logistic. In the
much larger no-prior-purchase slice, R4 improves Lift@1% from 22.359 to 26.202.

The lower absolute lift in prior purchasers does not mean the slice is less
valuable. Lift is normalized by slice prevalence; this segment has far higher
base purchase probability and much higher absolute top-one-percent precision.

## Device interpretation

Desktop contains 66.39% of rows and 96.77% of all positives. In this supported
slice, R4 improves AP from 0.048583 to 0.065158 and Lift@1% from 19.713 to
23.553.

Mobile contains 29.74% of rows but only 13 positives. Its metrics conflict:

- R4 AP is lower: 0.010006 versus 0.063834;
- R4 Lift@1% is higher: 38.275 versus 22.965;
- R4 Brier is slightly worse while log loss is slightly better.

With only 13 positives, these differences are unstable and cannot support a
strong winner claim. The correct conclusion is that mobile performance needs
more positive outcomes or a future monitoring window, not subgroup retuning on
this validation sample.

Tablet has 7,933 rows and no positives. AP, ROC AUC, recall and lift are
undefined. Its probability losses describe only negative examples and do not
establish ranking performance for future purchasers. Unknown/other has no rows
and remains explicitly represented as an empty slice.

## Activity interpretation

Purchase prevalence rises sharply with activity:

- exactly one session: 0.1102%;
- two to three sessions: 0.5564%;
- four or more sessions: 1.6817%.

R4 improves Lift@1% in every supported activity slice. Its relative Lift gain
over Logistic is approximately 19.5% for one session, 17.6% for two to three
sessions, and 33.3% for four or more sessions. AP is also higher in each group.

Absolute Lift values should not be compared naively across groups because each
slice has a different prevalence and independently allocated one-percent
capacity. The supported comparison is R4 versus Logistic within the same slice.

## Claims supported

- R4's directional advantage is not confined to one purchase-history or
  activity segment.
- Across all six sufficiently supported slices, R4 improves every reported
  ranking and probability metric relative to Logistic.
- Prior purchase and higher activity identify much higher-prevalence segments.
- Pooled device performance is dominated by desktop positives.
- The predefined audit exposes important support limitations hidden by pooled
  metrics.

## Claims not supported

- Slice-level differences are statistically significant.
- R4 is proven superior for mobile, tablet or unknown/other.
- Tablet users never purchase outside this four-week validation period.
- Lower cross-slice Lift means a segment has lower business value.
- Purchase propensity measures incremental response to marketing.
- These results justify subgroup-specific thresholds, models or features.
- The audit predicts future temporal drift or changes the locked test result.

## Decision and close rationale

Issue #59 is accepted because the frozen slices were retained, every row was
accounted for, both models used identical frozen predictions, support and
undefinedness were handled explicitly, and the independent validator passed
without a performance-direction gate.

The substantive conclusion is:

> R4 shows consistent descriptive advantages over Logistic in every
> sufficiently supported purchase-history, desktop and activity slice. Device
> robustness outside desktop remains unresolved because mobile has only 13
> positives, tablet has none and unknown/other is absent.

No model, seed, calibration, threshold or feature definition changes. The
selected artifact and locked test evidence remain:

```text
Final selected model: lgbm_r4_stochastic_regularized
Final selected seed: 42
Locked final-test AP: 0.053201
Locked final-test Lift@1%: 29.198
Locked final-test run: 2163929eb79444a3907508c54be514dc
```

Issue #59 may close after the six evidence files, this closeout document and
the updated phase document are committed and pushed.
