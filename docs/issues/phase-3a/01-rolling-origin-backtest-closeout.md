# Phase 3A Issue #56 closeout — Purged rolling-origin temporal backtest

## Status

**Accepted.** The frozen rolling-origin protocol completed successfully and the
independent validator passed. This is retrospective robustness evidence only;
it does not reopen Phase 3 model selection or replace the locked Issue #26 test
result.

## Frozen protocol and provenance

- Protocol: `phase3a-rolling-origin-v1`
- Protocol commit: `9c6db30c250cc3847b51dd96b561b1b3b93d6794`
- Git state at every MLflow run: `git.dirty=false`
- Feature contract: `modeling_v1`
- Train-only manifest SHA-256:
  `a13457c1263170c79b9273969d4ae2c2c0d7d587de0ac0b254a1bdbbd9f47878`
- Evaluation data: four predeclared rolling-origin folds drawn only from
  `data_split=train`
- Purge: two weekly cutoffs between training and evaluation in every fold
- Models: approved Logistic baseline and frozen R4 seed 42 with 168 trees
- Test access: `false`
- Final-selection changes allowed: `false`

## Process acceptance evidence

The runner completed all eight model-fold runs. The validator reported:

```text
Issue #56 process acceptance passed.
All four locked folds and eight model-fold runs are present.
No performance direction was required for acceptance.
test_accessed=false
```

Additional evidence checks:

- all eight MLflow run IDs are unique;
- all eight semantic experiment fingerprints are unique;
- each fold contains exactly one current Logistic run and one current R4 run;
- the two models have identical training and evaluation identity hashes within
  every fold;
- preprocessing fit rows and cutoffs equal the fold training partition;
- all 32 predeclared model-fold-week ranking rows are retained;
- CSV paired differences and four-fold summaries reproduce the JSON evidence;
- no validation or test record entered fold fitting or evaluation.

## Fold results

All Top-K values use the frozen within-cutoff tie-aware expected policy.

| Fold | Model | AP | ROC AUC | Log loss | Brier | Lift@1% | Weekly-min Lift@1% |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Logistic | 0.034485 | 0.949183 | 0.009145 | 0.001671 | 29.538 | 25.882 |
| 1 | R4 | 0.043453 | 0.953902 | 0.008915 | 0.001653 | 30.706 | 29.643 |
| 2 | Logistic | 0.028455 | 0.937141 | 0.008886 | 0.001548 | 24.446 | 17.035 |
| 2 | R4 | 0.047082 | 0.945763 | 0.008493 | 0.001518 | 30.863 | 25.882 |
| 3 | Logistic | 0.070873 | 0.946212 | 0.010527 | 0.001965 | 34.517 | 30.090 |
| 3 | R4 | 0.086618 | 0.951428 | 0.010206 | 0.001939 | 38.578 | 34.471 |
| 4 | Logistic | 0.058384 | 0.947073 | 0.010013 | 0.001835 | 29.967 | 28.317 |
| 4 | R4 | 0.077869 | 0.952829 | 0.009661 | 0.001818 | 33.713 | 31.298 |

## Paired R4-minus-Logistic results

Negative differences favor R4 for log loss and Brier; positive differences
favor R4 for AP, ROC AUC, and Lift.

| Metric | Mean difference | Sample SD | Minimum | Maximum |
|---|---:|---:|---:|---:|
| AP | +0.015706 | 0.004768 | +0.008968 | +0.019485 |
| ROC AUC | +0.006078 | 0.001748 | +0.004719 | +0.008623 |
| Log loss | -0.000324 | 0.000069 | -0.000393 | -0.000230 |
| Brier | -0.00002282 | 0.00000618 | -0.00002972 | -0.00001702 |
| Lift@1% | +3.848 | 2.148 | +1.168 | +6.417 |
| Weekly-min Lift@1% | +4.993 | 2.633 | +2.982 | +8.848 |

Across fold means, R4 improved AP by 32.69%, Lift@1% by 12.99%, and
weekly-min Lift@1% by 19.71% relative to Logistic. Mean log loss was 3.36%
lower and mean Brier score was 1.30% lower.

## Interpretation

The point estimates show a consistent temporal pattern:

1. R4 exceeded Logistic on pooled AP, ROC AUC, Precision@1%, Recall@1%, and
   Lift@1% in all four folds.
2. R4 had lower log loss and Brier score in all four folds, so the observed
   ranking gains did not require a pooled probability-loss tradeoff.
3. R4's weekly minimum Lift@1% was higher in every fold. Its mean weekly
   minimum was 30.324 versus 25.331 for Logistic, and its sample SD was lower
   (3.575 versus 5.794).
4. At the individual-week level, R4 Lift@1% was higher in 13 of 16 weeks,
   equal in one week, and lower in two weeks. The result is therefore strong
   but not universal week by week.
5. R4 did not have lower variability on every metric. In particular, its AP
   sample SD across folds was slightly higher than Logistic's. The evidence
   supports stronger average and downside ranking performance, not a claim of
   uniformly lower variance.

The magnitude of the mean AP improvement (+0.015706, or +32.69% relative) is
close to the Phase 3 validation comparison (+32.38% relative). This increases
confidence that the selected R4 advantage was not unique to the final
four-week validation period.

## Limits and claims not supported

- The four folds share expanding training history and are not independent.
- The same visitor may appear at multiple cutoffs.
- Four folds are too few for a reliable normal-theory significance claim.
- This issue did not compute a confidence interval or p-value.
- These results do not establish causal effects or guarantee future production
  performance.
- These results cannot be used to choose a new model, seed, feature set,
  calibration method, or threshold.

Paired visitor-cluster uncertainty is reserved for Phase 3A Issue #58. Seed
sensitivity is reserved for Issue #57.

## Decision and close rationale

Issue #56 is accepted because the predeclared process completed without data
leakage, all evidence is retained and reproducible, and the validator passed
without a performance-direction gate.

The observed outcome supports the robustness of the existing R4 selection
across four earlier time periods. It does **not** modify the selected model,
the seed 42 artifact, or the locked test result:

```text
Final selected model: lgbm_r4_stochastic_regularized
Final selected seed: 42
Locked final-test AP: 0.053201
Locked final-test Lift@1%: 29.198
Locked final-test run: 2163929eb79444a3907508c54be514dc
```

Issue #56 may close after the six generated evidence files and this closeout
document are committed and pushed, the validator is rerun from the final
evidence state, and the GitHub close comment records the protocol commit,
evidence commit, eight MLflow run IDs, and `test_accessed=false`.

## MLflow run IDs

| Fold | Logistic | R4 |
|---:|---|---|
| 1 | `4b4c2b3294874569abe1c33e1d12698e` | `20c43b6f75644ed0bdfe03bb151b0a22` |
| 2 | `4eee67601b9e4cf8a7a0a23d949d741c` | `50e70ee38eab4a16931dde73e04432c8` |
| 3 | `de78f579e326415b9e64e4a5a4e81fab` | `0db77b88bc714f458b6c58e9a8d120ae` |
| 4 | `ba04cb64797f4616a2cb3234dc9c7f0e` | `1cc574382d6d4a988e99781bb44e281b` |

