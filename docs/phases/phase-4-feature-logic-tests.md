# Phase 4 — Unit Tests for Feature Logic

**Issue:** #31

## Purpose

The production model depends on the meaning of each visitor-cutoff row, not
only on whether preprocessing executes. This issue adds a small Python reference
implementation that acts as an executable specification for the BigQuery SQL.
It is a test oracle, not a second production feature pipeline.

## Covered contracts

- Thirty-day history uses `[cutoff - 31 days, cutoff - 1 day)`.
- Seven-day recency uses `[cutoff - 8 days, cutoff - 1 day)`.
- The excluded day immediately before cutoff preserves the data-latency gap.
- The label uses `[cutoff, cutoff + 14 days)`.
- Future sessions can change the label but cannot change model features.
- Numeric counts, sums, means, maxima, rates, revenue conversion, recency, and
  distinct counts follow the modeling SQL.
- Last-touch categoricals use descending session timestamp and session ID.
- Train, purge, validation, and test cutoff boundaries remain frozen.
- Reference output covers the feature and audit contract.
- Static SQL checks bind the executable reference to the production query.

## Test boundaries

These are unit tests with fewer than ten synthetic sessions per test. They do
not query BigQuery, retrain the model, access test labels, or make a new model
quality claim. Issue #32 separately covers the train-to-score integration path.

## Authoritative basis

- Google Rules of ML recommends testing data ingestion and example-generation
  infrastructure independently from model learning.
- Google Cloud Dataform recommends small deterministic mock datasets, explicit
  types, and missing-value cases for data unit tests.
- pytest fixtures and parametrization provide repeatable test inputs.
- scikit-learn's leakage guidance requires prediction-time features to remain
  independent of future or held-out outcomes.
