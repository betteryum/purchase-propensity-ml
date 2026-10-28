# Data

Raw data is not committed to this repository.

## Source

Google Analytics Sample Ecommerce Dataset in BigQuery:

```text
bigquery-public-data.google_analytics_sample
```

## Access

The dataset is queried directly in BigQuery.

Setup instructions are documented in:

```text
docs/bigquery_setup.md
```

## Data Policy

Do not commit:

- Raw exports
- Large CSV or Parquet files
- Credentials
- Service-account keys
- Personally identifiable information
- Generated model artifacts

## Planned Data Layers

### Raw

Public BigQuery tables accessed without modification.

### Intermediate

SQL outputs used to validate labels, features, and data quality.

### Modeling

Leakage-safe user-cutoff training table created during Phase 2.

## Local Files

Any temporary local exports should remain ignored by Git.

## Reproduction

Phase 2 will document the queries required to recreate the modeling table.
