# Official BigQuery ML Baseline

## Prediction Unit

One row represents one website session.

## Label

`label = 1` when the same session contains at least one transaction;
otherwise, `label = 0`.

## Features

- Operating system
- Mobile-device indicator
- Country
- Session pageviews

## Data Split

- Training period: 2016-08-01 to 2017-06-30
- Temporal test period: 2017-07-01 to 2017-08-01

## Temporal Test Results

| Metric | Value |
|---|---:|
| Precision | 0.4685 |
| Recall | 0.1108 |
| Accuracy | 0.9853 |
| F1 score | 0.1792 |
| Log loss | 0.0462 |
| ROC AUC | 0.9817 |

## Interpretation

The model retained strong ranking performance on the later test period,
with ROC AUC increasing from 0.9788 to 0.9817 and log loss remaining
nearly unchanged. However, at the default 0.5 classification threshold,
recall decreased from 0.1803 to 0.1108. Accuracy is not an appropriate
primary metric because transaction sessions are rare.

This model predicts whether the current session contains a transaction.
It does not yet predict whether a user will purchase in a future window.