# Decision 0003: Do not promote the default LightGBM candidate

**Status:** Accepted  
**Date:** 2026-10-30  
**Applies to:** Phase 3 fixed baseline comparison

## Context

A fixed, untuned LightGBM candidate was compared with the Logistic Regression
baseline using the same modeling_v1 rows, preprocessing, temporal validation
cutoffs, and metrics. The only intended experimental change was the estimator.

## Evidence

| Metric | Logistic | LightGBM |
|---|---:|---:|
| Average precision | 0.047894 | 0.034298 |
| ROC AUC | 0.940923 | 0.917706 |
| Log loss | 0.010563 | 0.018794 |
| Brier score | 0.001913 | 0.002300 |

LightGBM underperformed Logistic Regression on AP, ROC AUC, and log loss in
all four validation cutoffs. Its validation scores reached numerical endpoints
zero and one, and its probability losses were worse than the Dummy prior even
though its ranking remained better than Dummy.

## Options considered

1. Promote LightGBM because it is nonlinear and trained faster.
2. Tune LightGBM repeatedly on the same validation results immediately.
3. Retain Logistic as the leading baseline and preserve LightGBM as a valid,
   unsuccessful fixed experiment.

## Decision

Choose option 3.

The fixed LightGBM candidate is not selected. Logistic Regression remains the
leading model until controlled experiments provide contrary evidence.

## Consequences

- The LightGBM run, metrics, and feature importance remain version controlled.
- The test split remains locked.
- No claim is made that all tree models are inferior.
- Any regularized or native-categorical LightGBM model is a new experiment,
  not a modification of this recorded result.
- Future tree experiments must report pooled and per-cutoff ranking and
  probability metrics.
