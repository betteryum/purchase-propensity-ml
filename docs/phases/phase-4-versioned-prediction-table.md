# Phase 4 — Versioned Prediction Output Table

**Issue:** #30
**Protocol:** `phase4-prediction-table-v1`
**Schema:** `prediction-output-v1`
**Destination:** `ml-project-513100.purchase_propensity.predictions_v1`

## Purpose

Issue #30 publishes the accepted Issue #29 batch to a stable BigQuery table.
The table is an operational prediction product, not a model-evaluation table.
It contains no outcomes or future labels.

## Storage contract

The table is:

- explicitly versioned as `predictions_v1`;
- partitioned by `scored_at_utc`;
- configured to require a partition filter;
- clustered by `model_name`, `batch_id`, and `visitor_id`;
- created with an explicit all-required schema;
- appended through an atomic BigQuery load job.

Partitioning supports time-scoped publishing operations and prevents accidental
full-table queries. `cutoff_date` is the first clustering field, followed by
model, batch, and visitor identifiers.

The publishing-time partition is intentional for this portfolio environment.
BigQuery Sandbox enforces a 60-day partition expiration. Partitioning historical
replay data by the 2016 business cutoff would therefore expire the partition
immediately. Production data would normally have recent cutoff dates, but using
`scored_at_utc` keeps the replay contract valid without weakening Sandbox's
retention policy.

## Lineage

Every published row contains:

- model name and artifact SHA-256;
- deterministic batch ID;
- scoring run ID and protocol;
- input and local prediction-output SHA-256;
- output schema version;
- scoring timestamp.

The committed publishing receipt additionally records the BigQuery table,
location, partition and clustering contract, load job, row counts, Git commit,
and MLflow publishing run.

## Retry behavior

Before loading, the publisher queries the destination by publishing-time
partition, business cutoff, and deterministic batch ID.

- Missing batch: append through a deterministic load-job ID.
- Complete matching batch: no-op (`already_present`).
- Partial or conflicting batch: fail without writing.

The same batch therefore cannot be silently duplicated. The load job itself is
atomic, and retrying a previously submitted deterministic job ID retrieves that
job rather than inventing a different batch identity.

## Phase boundary

Issue #30 does not retrain, rescore, inspect outcomes, or access test. It writes
the exact Issue #29 prediction file whose SHA-256 is frozen in the scoring
receipt.

## Authoritative references

- Google Cloud, *Load data from DataFrame*.
- Google Cloud, *Use open source Python libraries with BigQuery*.
- Google Cloud, *Create partitioned tables*.
- Google Cloud, *Create clustered tables*.
- Google Cloud, *Run parameterized queries*.
