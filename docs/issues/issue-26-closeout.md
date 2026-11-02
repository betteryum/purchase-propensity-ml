# Issue #26 closeout — one-time locked final test

## Outcome

The frozen `lgbm_r4_stochastic_regularized` artifact was evaluated exactly once
on the untouched temporal test split. The integrity validator passed. The test is
now consumed and must not be used for any further model, feature, calibration,
threshold, or hyperparameter decision.

## Audit evidence

- Final-test run: `2163929eb79444a3907508c54be514dc`
- Source model run: `85a0150d05bf4961a892b1379bdc88b0`
- Selection decision run: `6975f1898cd94aeaae9b142b3defc623`
- Git commit at scoring: `f09ad5a26e99c1d7311c28131c3b64adb0526a58`
- Git dirty at scoring: `false`
- Model SHA-256: `a4e6acc3e3344ea7630f4e263e28ae37bc78d7580c1df0904c9739e1bd720d17`
- Receipt: `attempt=1`, `status=completed`, `test_accessed=true`
- Test rows: 259,007
- Test positives: 551
- Test prevalence: 0.00212736

## Final test metrics

| Metric | Test |
|---|---:|
| Average precision | 0.053201 |
| ROC AUC | 0.950665 |
| Log loss | 0.010915 |
| Brier score | 0.002063 |
| Precision@1% | 0.062114 |
| Recall@1% | 0.292196 |
| Lift@1% | 29.198 |
| Weekly minimum Lift@1% | 20.146 |
| Weekly maximum Lift@1% | 34.931 |

At the 1% campaign capacity, the model concentrates approximately 161 of the
551 future purchasers into the selected weekly audiences. Their expected purchase
rate is about 6.21%, compared with the 0.213% overall test prevalence. This is
approximately 29.2 times random targeting.

The test AP of 0.053201 is about 25.0 times the random-ranking AP baseline of
0.002127 (the test positive prevalence). At 1% capacity, random targeting would
recover about 1% of purchasers, whereas R4 recovers 29.22%.

## Improvement over development baselines

All model-family comparisons were made on the common validation set before test
access. Against Logistic Regression, selected R4 improved AP by 0.015510 (32.38%)
and Lift@1% by 4.711 (18.63%), while reducing log loss by 3.32%. Against the Dummy
prior, R4 achieved 32.27 times the AP and 30.00 times the Lift@1%.

Only R4 was evaluated on test. Scoring every candidate would turn the locked test
into another model-comparison set and would allow test results to influence which
model is presented as the winner. CatBoost, ranking, deep-learning and other
challengers therefore remain validation-only evidence. The project does not claim
a test-set improvement over Logistic Regression because Logistic Regression was
intentionally not scored on test.

## Validation-to-test comparison

| Metric | Validation | Test | Test minus validation | Relative change |
|---|---:|---:|---:|---:|
| Average precision | 0.063404 | 0.053201 | -0.010203 | -16.09% |
| ROC AUC | 0.946933 | 0.950665 | +0.003732 | +0.39% |
| Log loss | 0.010212 | 0.010915 | +0.000703 | +6.88% |
| Brier score | 0.001895 | 0.002063 | +0.000168 | +8.87% |
| Lift@1% | 29.998 | 29.198 | -0.800 | -2.67% |
| Weekly minimum Lift@1% | 24.724 | 20.146 | -4.578 | -18.52% |

The model retains strong top-of-list business value, but AP, probability loss,
and the worst weekly lift deteriorate. ROC AUC alone would hide this nuance.

## Decision

Accept this as the only Phase 3 final-test estimate. Do not tune or rescore on
this test set. Any later deployment refit, monitoring threshold, or model update
belongs to Phase 4 and requires new future evaluation data.

Closes #26.
