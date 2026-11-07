# Phase 4 Closeout — Production-Style Batch Pipeline

**Status:** Complete  
**Closed:** 2026-11-07  
**Scope:** Issues #27–#35

## Executive Summary

Phase 4 converted the frozen Phase 3 model into a configuration-driven,
testable, observable weekly batch-scoring workflow. The phase did not reopen
model selection, tune against the consumed final test, or make a new model
quality claim.

The implemented path is:

1. load the accepted training configuration and point-in-time feature contract;
2. train the frozen LightGBM specification on the permitted train and validation
   splits;
3. package preprocessing and the estimator as one hash-addressed artifact;
4. validate a label-free scoring batch and produce deterministic ranked scores;
5. publish an idempotent, versioned batch to BigQuery;
6. run feature, integration, CI, monitoring, and clean-environment checks.

## Frozen Modeling Boundary

Phase 4 operationalizes, but does not reselect, the Phase 3 result.

| Item | Frozen value |
|---|---|
| Model | `lgbm_r4_stochastic_regularized` |
| Model family | LightGBM |
| Raw features | 24 |
| Representation | Mixed 7-day and 30-day history |
| Probability representation | Raw, uncalibrated |
| Selection source run | `85a0150d05bf4961a892b1379bdc88b0` |
| Final test state | Consumed once; unavailable for Phase 4 decisions |

No Phase 4 command is authorized to use the locked test split. Operational
runs carry `test_accessed=false` and `evaluation_claim=false`.

## Deliverables and Evidence

| Issue | Deliverable | Evidence | Outcome |
|---:|---|---|---|
| #27 | Configuration-driven training | MLflow `36408006d5684d9c88f0db4fd748dfd6` | 2,421,644 fit rows, 4,038 positives, 24 raw to 186 transformed features |
| #28 | Unified preprocessing-plus-model artifact | MLflow `bfb130e4d930436ebeacd0404874e409` | Reloadable pipeline; prediction parity; SHA-256 `4e82e81d67d856ca8fc14506c7fc8723caa96a4eb39e0ea2ef341b7f8478c704` |
| #29 | Batch-scoring command | MLflow `8a3073a6ece44fd1ae764df3d3980f03` | 59,752 label-free rows ranked; 598 selected at 1% capacity; batch `9eadc9f80c5ab0058fdf4022` |
| #30 | Versioned prediction table | MLflow `016b3241ddff4f36826d3969eefd9517` | BigQuery `predictions_v1`; schema contract; append/idempotency validation |
| #31 | Feature-logic unit tests | Repository test suite | Point-in-time aggregation boundaries, missingness, categoricals, and contract behavior covered without external systems |
| #32 | Train-to-score integration test | Repository test suite | Synthetic train, package, reload, score, rank, and persist path passes |
| #33 | GitHub Actions CI | GitHub Actions | Read-only Python 3.11 quality gate runs Ruff, formatting, and pytest |
| #34 | Data and model monitoring | MLflow `d1d97cbbb7ac445a802bc0c0cdcf08ab` | 50 checks passed; zero warnings/failures; delayed performance explicitly pending labels |
| #35 | Clean-environment reproduction | MLflow `817e77598fff4c629ae7854947fbd005` | Built wheel installed in a fresh virtual environment; 218 repository tests plus one integration test passed |

## Output Contract

The accepted scoring batch contains one row per visitor and cutoff, bounded
probabilities, deterministic within-batch ranks, a Top-1% selection flag,
model and artifact identity, and a deterministic batch identifier. Labels and
data-split fields are forbidden from scoring output.

The BigQuery table is:

- `ml-project-513100.purchase_propensity.predictions_v1`;
- schema version `prediction-output-v1`;
- partitioned by `scored_at_utc` with a required partition filter;
- clustered by `cutoff_date`, `model_name`, `batch_id`, and `visitor_id`;
- validated for idempotent retry behavior.

Partitioning by scoring time, rather than the historical cutoff date, preserves
the demonstration batch in BigQuery Sandbox where old event-time partitions
can expire immediately.

## Quality and Monitoring Boundary

Pre-label monitoring checks input and output integrity, row counts, identifier
uniqueness, missingness and categorical changes, feature drift, probability
distribution drift, selection counts, and artifact/batch lineage. It does not
pretend to measure delayed model performance before labels exist.

Once future labels mature, performance monitoring may evaluate AP, Lift at
operational capacity, weekly downside, log loss, and Brier score under a new,
versioned protocol. Such monitoring must not reuse the consumed final test or
silently trigger model changes.

## Reproducibility Boundary

The clean-environment run built and installed a wheel into a new Python 3.11
virtual environment, installed declared dependencies, executed the shared
quality gate, and exercised the real synthetic train-to-score integration path.
It resolved 108 packages and recorded wheel SHA-256
`5d8f3bbcf1d0a5275ab9d7e32e8b61a25a224a084e3147644235373c2f1e1c93`.

This proves code and dependency reproducibility without claiming reproduction
of private/local runtime artifacts, production data, BigQuery writes, or the
locked final-test estimate.

## Incidents and Engineering Lessons

| Incident | Root cause | Permanent response |
|---|---|---|
| BigQuery publishing mismatch | BigQuery type aliases and Sandbox expiration behavior were not represented in the first local contract | Normalize schema aliases, validate the remote table, partition the demonstration table by scoring time, and document Sandbox limitations |
| Repeated static-quality misses | Formatting and lint checks were applied late and inconsistently | Use one shared `scripts/quality_gate.sh` locally and in read-only GitHub Actions CI |
| Installed-package path failure | Editable installs hid source code that assumed a repository-relative `__file__` path | Centralize project-root resolution and verify a non-editable wheel in a clean environment |

The incidents are retained because the diagnosis and prevention mechanisms are
part of the engineering evidence, not noise to erase from project history.

## Acceptance Summary

Phase 4 is complete because:

- training, packaging, scoring, publishing, monitoring, and validation are
  configuration-driven commands;
- preprocessing and the estimator travel as one verified artifact;
- output identity, schema, ranking, idempotency, and lineage are explicit;
- unit and integration tests run without external data or credentials;
- the same quality gate passes locally and in GitHub Actions;
- monitoring distinguishes immediate integrity from delayed performance;
- a fresh environment installs the built wheel and reproduces the tested
  software path;
- operational work neither accesses the locked test nor claims new model
  performance.

## Residual Limitations

- This is a portfolio-scale batch design, not a continuously scheduled service.
- BigQuery publication was demonstrated on one historical batch in Sandbox.
- Monitoring thresholds are initialized from accepted evidence and require
  recalibration after multiple genuine production batches.
- Delayed performance monitoring remains pending because post-score labels are
  not available in the Phase 4 demonstration.
- Secret management, orchestration, alert routing, access control, and rollback
  automation are documented boundaries rather than deployed cloud services.
- The underlying public dataset is historical and uses legacy Universal
  Analytics semantics.

## Phase 5 Handoff

Phase 5 packages the completed technical work for independent readers. It may
improve presentation, navigation, diagrams, model documentation, reproduction
instructions, interview notes, and release metadata. It must not retrain the
model, alter the accepted estimates, access the locked test, or present Phase 4
operational checks as new predictive-performance evidence.

