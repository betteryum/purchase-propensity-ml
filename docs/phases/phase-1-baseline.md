# Phase 1 — Official BigQuery ML Baseline

**SQL:** `sql/01_official_baseline.sql`  
**Status:** Completed

## Objective

Reproduce Google's BigQuery ML purchase-prediction tutorial before changing the
prediction problem. The baseline establishes a verified reference implementation
for SQL-based model creation, evaluation, and metric interpretation.

## Baseline Prediction Problem

One row represents one completed website session.

The target is:

`label = 1` when the same session contains at least one transaction; otherwise
`label = 0`.

The model therefore performs same-session transaction classification. It does
not yet predict whether a previously observed visitor will purchase in a future
window.

## Model

The official baseline is binary logistic regression.

For feature vector `x`, the model estimates:

`P(y = 1 | x) = 1 / (1 + exp(-(beta_0 + beta'x)))`

The default predicted class is positive when the estimated probability is at
least 0.5. The 0.5 threshold is a model default, not a marketing-business rule.

## Features

| Feature | Source | Level |
|---|---|---|
| Operating system | `device.operatingSystem` | Session |
| Mobile indicator | `device.isMobile` | Session |
| Country | `geoNetwork.country` | Session |
| Pageviews | `totals.pageviews` | Completed-session aggregate |

## Time Periods

| Purpose | Table suffix range |
|---|---|
| Model creation | 2016-08-01 through 2017-06-30 |
| Temporal evaluation | 2017-07-01 through 2017-08-01 |

BigQuery ML also created an internal random evaluation subset from the model-
creation period for training diagnostics and early stopping. That internal
subset is different from the later temporal evaluation period.

## Training Behavior

- Maximum iterations: 20
- Actual iterations: 9
- Early stopping: enabled
- L1 regularization: 0
- L2 regularization: 0
- Training log loss at the final iteration: approximately 0.0439
- Internal evaluation log loss: approximately 0.0454

Training and internal evaluation loss declined together, with no obvious
divergence during optimization.

## Evaluation Results

| Metric | Internal random evaluation | Later temporal evaluation |
|---|---:|---:|
| Precision | 0.3860 | 0.4685 |
| Recall | 0.1803 | 0.1108 |
| Accuracy | 0.9867 | 0.9853 |
| F1 score | 0.2458 | 0.1792 |
| Log loss | 0.0454 | 0.0462 |
| ROC AUC | 0.9788 | 0.9817 |

Exact temporal results:

| Metric | Value |
|---|---:|
| Precision | 0.4685039370 |
| Recall | 0.1108007449 |
| Accuracy | 0.9853431583 |
| F1 score | 0.1792168675 |
| Log loss | 0.0462422110 |
| ROC AUC | 0.9817492507 |

## Interpretation

Ranking performance and log loss remained stable on the later period. At the
default 0.5 threshold, the later period had higher precision but lower recall.
This indicates that threshold-dependent classification behavior changed even
though overall ranking remained strong.

Accuracy is not an appropriate primary metric because transaction sessions are
rare. An all-negative classifier would already achieve very high accuracy.

## Main Limitation

The baseline uses features produced by the same completed session as the label.
Complete pageviews are strongly associated with same-session transactions, but
they are unavailable before the session occurs and may be unavailable until the
session is complete.

The baseline is therefore retained as a technical reference, not as the final
marketing model.

## Decision

Replace the session-level prediction problem with a point-in-time user-level
problem:

> Given behavior available before a weekly cutoff, predict whether an eligible
> visitor will purchase during the following 14 days.

