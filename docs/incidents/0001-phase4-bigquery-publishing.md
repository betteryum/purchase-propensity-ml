# Incident 0001 — Phase 4 BigQuery Prediction Publication

**Status:** Resolved
**Issue:** #30
**Impact:** No prediction rows were lost or duplicated; the first accepted
publication was delayed while the table contract was corrected.

## Summary

The first publication attempts exposed two environment-contract mismatches.
Both were detected before an Issue #30 receipt was accepted.

## Incident A: schema aliases

The table was created with Standard SQL type aliases (`FLOAT64`, `INT64`, and
`BOOL`). The BigQuery Python API returned their canonical names (`FLOAT`,
`INTEGER`, and `BOOLEAN`). A validator compared the names literally and rejected
an otherwise equivalent schema.

### Resolution and prevention

- Use canonical BigQuery API type names in the Python schema.
- Test the exact canonical schema signature.
- Keep the SQL schema as a human-readable equivalent contract.

## Incident B: historical partition expiration

The initial table was partitioned by the 2016 business cutoff date. BigQuery
Sandbox enforced a 60-day partition expiration. The load job completed with
59,752 output rows, but the historical partition expired immediately, leaving
the table empty.

### Resolution and prevention

- Independently checked table metadata, row count, and load-job statistics.
- Deleted only the verified empty table.
- Partitioned by `scored_at_utc`, the actual publishing timestamp.
- Retained `cutoff_date` as the first clustering field.
- Versioned the deterministic recovery load-job ID.
- Required post-write row, identity, lineage, and MLflow validation before
  generating the publication receipt.

## Operational lesson

A successful cloud job is not sufficient evidence of a successful data
product. Acceptance requires validation of the destination state after the job
completes. Storage lifecycle policies are part of the data contract and must be
tested with realistic historical backfills.
