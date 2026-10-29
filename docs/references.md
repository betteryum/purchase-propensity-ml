# References and Evidence Ledger

## Source-Backed Facts

### Universal Analytics BigQuery Export Schema

- URL: https://support.google.com/analytics/answer/3437719
- Supports: daily and intraday table naming, nested session schema,
  `fullVisitorId`, `visitId`, `visitStartTime`, `totals`, and `hits`.

### Universal Analytics BigQuery Export Setup

- URL: https://support.google.com/analytics/answer/3416092
- Supports: previous-day daily export timing and current-day export cadence.

### Google BigQuery ML Purchase Tutorial

- URL: https://cloud.google.com/bigquery/docs/create-machine-learning-model
- Supports: official session-level logistic-regression baseline, feature list,
  training period, evaluation period, and BigQuery ML functions.

### Feast Point-in-Time Joins

- URL: https://docs.feast.dev/getting-started/concepts/point-in-time-joins
- Supports: reconstructing features as they existed at an entity timestamp and
  preventing future feature values from entering historical rows.

### scikit-learn TimeSeriesSplit

- URL: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
- Supports: chronological validation and the risk of training on future data
  while evaluating on the past.

## Project Decisions Requiring Empirical Validation

| Decision | Initial value | Validation plan |
|---|---|---|
| Scoring cadence | Weekly | Compare sample redundancy and operational usefulness |
| Observation window | 30 days | Compare 14, 30, and 60 days |
| Availability gap | 1 day | Compare with a data-readiness-gated zero-day design |
| Prediction horizon | 14 days | Compare 7, 14, and 30 days |
| Prior purchasers | Included | Report results with and without prior purchasers |
| Ranking capacity | Not yet fixed | Evaluate Precision@K, Recall@K, and Lift@K |

