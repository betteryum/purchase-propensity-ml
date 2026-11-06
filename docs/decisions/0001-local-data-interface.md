# Decision 0001 — Local Phase 3 Data Interface

**Status:** Accepted
**Documentation finalized:** 2026-11-06
**Scope:** Phase 3 — Python Modeling & Controlled Experiments

## Context

`modeling_dataset_v1` contains 2,841,748 visitor-cutoff rows, 37 columns, and
approximately 0.83 GiB in BigQuery. The development machine is an Apple M1 Pro
with 16 GiB of memory and 53 GiB of available disk space.

The project needs reproducible local Python experiments without committing data
files to Git. Test data must remain isolated until model selection is complete.

## Decision

1. BigQuery remains the source of truth.
2. Only contract-approved columns are downloaded.
3. Data is stored as Zstandard-compressed Parquet, partitioned by split and
   cutoff date.
4. Train and validation are allowed during model development.
5. Test requires an explicit `--allow-test` flag and is downloaded only after
   model selection.
6. Purged rows are never downloaded for modeling.
7. Each file is recorded in a JSON manifest with row count, positive count,
   source metadata, query job ID, size, and SHA-256 checksum.

## Rationale

- Parquet preserves typed columnar data and supports compressed, selective
  reads.
- Cutoff-level files bound local memory use and support per-cutoff evaluation.
- An explicit allowlist prevents audit or future columns from entering Python
  by accident.
- Physical test isolation makes the one-time final evaluation policy easier to
  audit.

## Consequences

- Local experiments depend on a versioned snapshot rather than querying a
  mutable cloud table during every run.
- If the BigQuery source changes, the manifest and checksums will reveal that a
  new snapshot was created.
- Observation-window experiments that require features not present in
  `modeling_dataset_v1` must rebuild the BigQuery feature table; they cannot be
  invented in Python after extraction.
