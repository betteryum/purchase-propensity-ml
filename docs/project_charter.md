# Purchase Propensity ML — Project Charter

**Status:** Accepted
**Last updated:** 2026-11-06
**Current stage:** Phase 3A completed; Phase 4 preparation

## 1. Project Objective

Build a reproducible batch machine-learning system that ranks eligible website
visitors by their probability of purchasing during the next 14 days.

The intended user is a hypothetical growth, CRM, or lifecycle-marketing team
with limited outreach capacity. The system therefore produces a prioritized
visitor list rather than relying on a fixed 0.5 classification threshold.

This is a portfolio project based on the public Google Analytics sample. It is
not a real customer deployment.

## 2. Business Decision

At the beginning of each scoring week, the model answers:

> Which currently eligible visitors should receive priority when marketing
> capacity is limited?

The output includes:

- predicted purchase probability;
- rank within the current scoring population;
- selection at capacity levels such as the top 0.1%, 0.5%, 1%, 2%, and 5%.

The model estimates purchase propensity. It does not estimate the incremental
causal effect of sending a campaign.

## 3. Prediction Unit

One row represents one:

`visitor_id × cutoff_date`

The same visitor may appear at multiple weekly cutoffs. Each row is a separate
historical scoring occasion and may use only information available before that
row's cutoff.

`visitor_id` is a browser-derived identifier, not a verified human or durable
customer identity.

## 4. Prediction Timing

Scoring occurs weekly at a Monday cutoff.

For cutoff date `t`:

| Component | Definition |
|---|---|
| Core observation history | 30 days |
| Feature interval | `[t - 31 days, t - 1 day)` |
| Availability gap | One day |
| Latest included day | Saturday |
| Label interval | `[t, t + 14 days)` |
| Target | At least one transaction during the label interval |

The one-day gap is a conservative engineering assumption for finalized daily
tables. It is not presented as a guaranteed source-system SLA.

## 5. Eligible Population

A visitor is eligible when at least one session exists in the permitted
observation history.

Additional rules:

- prior purchasers remain eligible;
- visitors without permitted history are excluded;
- label windows must be fully observable;
- test data remains inaccessible during model development and selection.

## 6. Feature and Label Boundary

Features may use only information strictly before the cutoff and permitted by
the feature contract.

The label uses future transactions during the next 14 days.

Same-session transaction outcomes, future activity, and data at or after the
cutoff are prohibited as features.

## 7. Evaluation Strategy

The positive class is extremely rare, so accuracy at a 0.5 threshold is not a
model-selection metric.

Primary statistical metric:

- average precision.

Primary business-ranking metrics:

- Precision@K;
- Recall@K;
- Lift@K;
- weekly minimum Lift@K;
- capacity results from 0.1% through 5%.

Supporting metrics:

- ROC AUC;
- log loss;
- Brier score;
- per-cutoff metrics;
- calibration diagnostics;
- temporal, seed, bootstrap, and slice stability.

## 8. Model-Selection Governance

All candidate models use the same temporal validation contract.

Model selection is based on validation only. The test split cannot be used for
feature selection, hyperparameter tuning, calibration choice, model-family
selection, or threshold selection.

Every promoted experiment records:

- feature and data contract;
- model parameters;
- random seed;
- Git commit and dirty-state flag;
- MLflow run;
- pooled and weekly metrics;
- test-access status.

## 9. Selected Model

| Property | Selected value |
|---|---|
| Model | `lgbm_r4_stochastic_regularized` |
| Family | LightGBM |
| Random seed | 42 |
| Trees | 168 |
| Feature representation | Mixed 7-day and 30-day history |
| Probability representation | Raw, uncalibrated |
| MLflow source run | `85a0150d05bf4961a892b1379bdc88b0` |

The model was selected on validation evidence before the final test was
accessed.

## 10. Locked Final-Test Result

| Metric | Final test |
|---|---:|
| Rows | 259,007 |
| Positives | 551 |
| Average precision | 0.053201 |
| ROC AUC | 0.950665 |
| Log loss | 0.010915 |
| Brier score | 0.002063 |
| Precision@1% | 0.062114 |
| Recall@1% | 0.292196 |
| Lift@1% | 29.198 |
| Weekly minimum Lift@1% | 20.146 |

The final test has been consumed. These results are a final estimate and must
not be used to tune or replace the selected model.

## 11. Scope

Included:

- point-in-time-correct SQL;
- temporal training, validation, purge, and test splits;
- reproducible Python preprocessing and training;
- baseline and challenger comparisons;
- MLflow experiment tracking;
- capacity-based evaluation;
- stability and slice audits;
- production-style batch interfaces.

Excluded:

- real customer activation;
- personally identifiable information;
- causal uplift modeling;
- real-time online inference;
- automated retraining without governance;
- tuning after the locked final test;
- claims that a public tutorial dataset proves production readiness.

## 12. Known Limitations

- Browser identifiers do not necessarily represent unique people.
- Repeated visitor-cutoff rows are correlated.
- Adjacent historical windows overlap.
- The public dataset contains only 551 final-test positives.
- Propensity is not the same as campaign incrementality.
- The availability gap is an engineering assumption.
- Slice estimates can be uncertain for small groups.

## 13. Canonical Documentation

- [Prediction contract](prediction_contract.md)
- [Modeling data dictionary](modeling_data_dictionary.md)
- [Leakage audit](leakage_audit.md)
- [Phase 3 experiment-selection ledger](phases/phase-3-experiment-selection-ledger.md)
- [Phase 3 closeout](phases/phase-3-closeout.md)
- [Phase 3A closeout](phases/phase-3a-closeout.md)
