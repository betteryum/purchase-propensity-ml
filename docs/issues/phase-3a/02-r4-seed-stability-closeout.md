# Phase 3A Issue #57 closeout — Frozen R4 five-seed stability audit

## Status

**Accepted.** The five predeclared R4 seed runs completed and the independent
validator passed. This is retrospective robustness evidence only. It does not
select a new seed, reopen Phase 3 model selection, or alter the locked Issue
#26 test result.

## Frozen protocol and provenance

- Protocol: `phase3a-r4-seed-stability-v1`
- Protocol commit: `cd8efa90209bbf37fddf33c25bb4f7cf4bf42595`
- Selected R4 source run: `85a0150d05bf4961a892b1379bdc88b0`
- Selected seed retained: `42`
- Seeds, in execution order: `42`, `628`, `2026`, `3407`, `2027`
- Train rows / positives: 2,216,532 / 3,635
- Validation rows / positives: 205,112 / 403
- Raw / transformed feature counts: 24 / 182
- Trees: 168
- Only permitted model change: `random_state`
- Git state recorded by every run: `git.dirty=false`
- Test access: `false`
- Final-selection changes allowed: `false`

The dedicated manifest contains train and validation records only. Every seed
used the same train and validation row-identity hashes and the same transformed
feature matrix.

## Process acceptance evidence

The independent validator reported:

```text
Issue #57 process acceptance passed.
All five predeclared seeds have independent current MLflow runs.
Only random_state changed across R4 runs.
Seed 42 reproduced the selected source run within tolerance.
No seed selection or performance-direction gate was applied.
test_accessed=false
```

Additional evidence checks established that:

- all five MLflow run IDs and semantic fingerprints are unique;
- all resolved non-seed parameter dictionaries are identical;
- the non-seed parameter SHA-256 fingerprint is identical across runs;
- all five runs use 168 trees and the selected R4 representation;
- the scorecard contains exactly one result for every predeclared seed;
- all 20 seed-by-validation-week ranking rows are retained without duplicates;
- the CSV summaries reproduce the JSON evidence using sample SD (`ddof=1`);
- the approved Logistic comparison is descriptive only;
- no `winner` or `best_seed` field was produced;
- no validation result was used to replace seed 42.

## Seed 42 reproduction

The new seed-42 audit run is:

```text
97338397d2ac40f998420860a6b26a5c
```

It was compared against selected source run:

```text
85a0150d05bf4961a892b1379bdc88b0
```

AP, ROC AUC, log loss, Brier score, Precision@1%, Recall@1%, Lift@1%,
weekly-min Lift@1%, and weekly-max Lift@1% all reproduced with an absolute
difference of exactly zero. This is stronger than merely passing the frozen
absolute `1e-6` / relative `1e-4` tolerance.

## Five-seed results

All Top-K values use the frozen within-cutoff tie-aware expected policy.

| Seed | AP | ROC AUC | Log loss | Brier | Lift@1% | Weekly-min Lift | Weekly-max Lift |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.063404 | 0.946933 | 0.010212 | 0.0018950 | 29.998 | 24.724 | 34.595 |
| 628 | 0.065736 | 0.946627 | 0.010234 | 0.0018955 | 29.254 | 22.574 | 34.595 |
| 2026 | 0.064387 | 0.946505 | 0.010253 | 0.0018980 | 29.006 | 20.424 | 35.583 |
| 3407 | 0.064237 | 0.946753 | 0.010233 | 0.0018973 | 29.006 | 21.499 | 36.572 |
| 2027 | 0.063215 | 0.946697 | 0.010243 | 0.0018967 | 29.502 | 22.574 | 35.583 |

## Across-seed summaries

| Metric | Mean | Sample SD | CV | Minimum | Maximum |
|---|---:|---:|---:|---:|---:|
| AP | 0.064196 | 0.001000 | 1.56% | 0.063215 | 0.065736 |
| ROC AUC | 0.946703 | 0.000159 | 0.017% | 0.946505 | 0.946933 |
| Log loss | 0.010235 | 0.0000149 | 0.146% | 0.010212 | 0.010253 |
| Brier | 0.00189649 | 0.00000123 | 0.065% | 0.00189498 | 0.00189795 |
| Precision@1% | 0.057672 | 0.000815 | 1.41% | 0.056990 | 0.058938 |
| Recall@1% | 0.293797 | 0.004152 | 1.41% | 0.290323 | 0.300248 |
| Lift@1% | 29.353 | 0.415 | 1.41% | 29.006 | 29.998 |
| Weekly-min Lift@1% | 22.359 | 1.594 | 7.13% | 20.424 | 24.724 |
| Weekly-max Lift@1% | 35.386 | 0.827 | 2.34% | 34.595 | 36.572 |

## Comparison with Logistic

All five R4 seeds exceeded the approved Logistic reference on pooled AP, ROC
AUC, Precision@1%, Recall@1%, Lift@1%, and weekly-max Lift@1%. All five also
had lower log loss and Brier score.

Worst-week Lift is the important exception:

| Model / seed | Weekly-min Lift@1% |
|---|---:|
| Logistic | 23.649 |
| R4 seed 42 | 24.724 |
| R4 seed 628 | 22.574 |
| R4 seed 2026 | 20.424 |
| R4 seed 3407 | 21.499 |
| R4 seed 2027 | 22.574 |

Only seed 42 exceeded Logistic on weekly-min Lift. The audit therefore does
not support a seed-robust claim that R4 has better worst-week Lift than
Logistic.

## Interpretation

The evidence supports three distinct conclusions:

1. **Pooled validation performance is seed-stable at the scale observed.** AP
   CV is 1.56%, Lift@1% CV is 1.41%, and probability-loss CVs are below 0.15%.
   All five seeds preserve R4's pooled advantage over Logistic.
2. **Worst-week performance is more seed-sensitive.** Weekly-min Lift has a
   7.13% CV and spans 20.424 to 24.724, a range equal to 19.23% of its mean.
3. **Seed 42 is favorable on business metrics but is not uniformly best.** It
   ranks fourth of five on AP and weekly-max Lift, but first on Lift@1%,
   weekly-min Lift, ROC AUC, log loss, and Brier. Its Lift@1% is approximately
   2.2% above the five-seed mean and its weekly-min Lift is approximately
   10.6% above the mean.

The correct portfolio claim is therefore:

> R4's pooled validation advantage over Logistic is robust across the five
> predeclared seeds, while its worst-week Lift advantage is not seed-robust.
> Seed 42 remains the frozen selected artifact and lies at the favorable end of
> the observed business-metric distribution.

This is not a reason to replace seed 42 or average validation-selected seeds.
Doing so would convert the audit into post-selection tuning.

## Limits and claims not supported

- Five predeclared seeds provide a bounded sensitivity audit, not a precise
  estimate of the full seed distribution.
- The seeds are fixed design points, not an inferential random sample.
- All runs share the same train and validation observations, implementation,
  environment, and preprocessing result.
- CV and sample SD are descriptive; they are not confidence intervals or
  statistical-significance tests.
- Fit-time variation is machine-load evidence, not model-quality evidence.
- The audit does not address future time drift, visitor dependence, or data
  sampling uncertainty. Paired visitor-cluster uncertainty is reserved for
  Issue #58.
- No result can justify a new seed, model, feature set, calibration method, or
  threshold.

## Decision and close rationale

Issue #57 is accepted because the exact predeclared protocol completed, seed
42 reproduced the selected source run, only `random_state` changed, all five
runs and all weekly evidence were retained, the independent validator passed,
and no test data was accessed.

The selected model and locked test evidence remain unchanged:

```text
Final selected model: lgbm_r4_stochastic_regularized
Final selected seed: 42
Locked final-test AP: 0.053201
Locked final-test Lift@1%: 29.198
Locked final-test run: 2163929eb79444a3907508c54be514dc
```

Issue #57 may close after the seven generated evidence files and this closeout
document are committed and pushed.

## MLflow run IDs

| Seed | Run ID |
|---:|---|
| 42 | `97338397d2ac40f998420860a6b26a5c` |
| 628 | `b4b5f3ecc6c149f091b1de4bb7deced4` |
| 2026 | `a7e8032fbf924ac18bb44979b600e086` |
| 3407 | `f55f7f78d34443f989153c1797583e90` |
| 2027 | `7d70dbde727e48ceaa550525cf233f0a` |
