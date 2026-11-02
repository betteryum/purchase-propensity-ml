# Phase 3 closeout — Python modeling and controlled experiments

## Final outcome

Phase 3 produced a leakage-safe, time-aware and reproducible model-selection
workflow. The final model is `lgbm_r4_stochastic_regularized`; its one-time locked
test evaluation passed all integrity checks.

## Experimental path

| Family or study | Best validation result / decision |
|---|---|
| Dummy prior | AP 0.001965; ranking baseline |
| Logistic regression | AP 0.047894; strong interpretable baseline |
| Default LightGBM | Underperformed logistic; not promoted |
| Regularized LightGBM | R4 selected: AP 0.063404, Lift@1% 29.998 |
| CatBoost | Best AP 0.059287; not promoted |
| LambdaRank | AP 0.063596 but weaker Lift@1% and weekly stability |
| FT-Transformer | Three-seed mean AP 0.056360; not promoted |
| Tabular ResNet | Screening AP 0.030165; stopped by protocol |
| Feature ablations | Recency, purchase history and geography informative |
| Observation windows | Mixed 7d+30d retained over symmetric windows |
| Calibration | Raw R4 probability retained |
| Final selection | R4 won precommitted validation guardrails |
| Locked test | AP 0.053201, Lift@1% 29.198; accepted once |

## Improvement over the baselines

The fair model-family comparison uses the common validation split because all
model choices had to finish before test access.

| Comparison | AP result | Lift@1% result | Additional evidence |
|---|---:|---:|---|
| R4 vs Dummy prior | 32.27x | 30.00x | log loss 28.28% lower |
| R4 vs Logistic Regression | 32.38% higher | 18.63% higher | weekly-min Lift 4.54% higher; log loss 3.32% lower |
| R4 final test vs random | AP/random AP = 25.01x | 29.20x | Recall@1% is 29.22x random recall |

The test comparison is against random targeting, not against every rejected model.
Only the frozen winner entered test. Scoring all candidates and then emphasizing
the best test result would reuse test for model selection and invalidate its role
as a one-time confirmation set. Therefore the project makes no unsupported claim
about Logistic, CatBoost, LambdaRank or neural-network performance on test.

## Final business interpretation

The test population contains 551 purchasers among 259,007 scoring occasions
(0.213%). At a 1% weekly campaign capacity, R4 reaches an expected precision of
6.21% and recall of 29.22%, or approximately 161 expected purchasers. Random
targeting at the same capacity would capture only about 5.51 purchasers in
expectation. The resulting Lift@1% is 29.198.

The model is therefore valuable as a ranking system for constrained outreach.
It is not evidence that a 0.5 classification threshold is operationally useful,
nor that probabilities remain perfectly calibrated over time.

## Generalization result

Test AP is 16.09% below validation, while Lift@1% is only 2.67% lower. This means
top-capacity targeting generalized better than the full precision-recall ranking.
The weekly minimum lift falls 18.52%, revealing temporal variability that pooled
metrics alone would conceal. Log loss and Brier also worsen, so Phase 4 should
include probability and prevalence monitoring.

## Reproducibility evidence

- point-in-time feature and label contracts;
- temporal train/validation/test split with purged boundaries;
- local Parquet manifests and hashes;
- shared preprocessing Pipeline;
- shared AP, probability, and tie-aware Lift@K evaluation;
- MLflow parameters, metrics, code state and artifacts;
- clean-Git requirements for final evidence;
- precommitted model-selection and final-test protocols;
- atomic one-time test receipt;
- final model and test artifact SHA-256 values.

## Phase 4 handoff

Phase 4 may address deployment packaging, train+validation refit, batch scoring,
monitoring, and scheduled retraining. It must preserve the Phase 3 test result and
must use new future labels to evaluate any changed model.

Recommended monitoring dimensions:

1. input schema and missingness;
2. feature and category drift;
3. scoring-population prevalence;
4. AP and Lift@K after labels mature;
5. calibration, log loss, and Brier score;
6. per-cutoff worst-week performance;
7. campaign capacity and realized conversion outcomes.
