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

## Campaign-Capacity Sensitivity

The final model produces a ranking rather than requiring a fixed 0.5 probability
threshold. The number of visitors selected therefore depends on campaign
capacity.

The following five capacity levels were written into the locked-test protocol
before test materialization:

| Campaign capacity | Visitors selected | Purchasers captured | Precision | Recall | Lift |
|---:|---:|---:|---:|---:|---:|
| 0.1% | 262 | 33 | 12.60% | 5.99% | 59.20 |
| 0.5% | 1,297 | 108 | 8.33% | 19.60% | 39.14 |
| 1.0% | 2,592 | 161 | 6.21% | 29.22% | 29.20 |
| 2.0% | 5,183 | 240 | 4.63% | 43.56% | 21.77 |
| 5.0% | 12,953 | 355 | 2.74% | 64.43% | 12.88 |

These results show the expected capacity tradeoff:

- Smaller campaigns concentrate more likely purchasers and therefore have
  higher precision and lift.
- Larger campaigns capture more total purchasers and therefore have higher
  recall.
- Increasing capacity from 1% to 5% raises recall from 29.22% to 64.43%, while
  precision declines from 6.21% to 2.74%.
- The model remains more concentrated than random targeting at every reported
  capacity.

The 1% operating point is the project's predeclared primary reporting scenario.
It was not chosen after observing the test results, and it is not presented as
a measured budget from a real marketing organization.

A production stakeholder should select campaign capacity using contact cost,
available budget, expected purchase value, channel constraints, and incremental
treatment evidence. Those inputs are unavailable in the public dataset.

Because this is a propensity model rather than an uplift model, the table
estimates how many future purchasers are concentrated in each ranked segment.
It does not estimate how many purchases would be caused by sending a campaign.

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
