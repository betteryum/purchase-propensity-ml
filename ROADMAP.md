# Project Roadmap

## Phase 1 — Problem Definition and Official Baseline

### Goal

Understand the data, reproduce the official baseline, and identify
whether its prediction setup is suitable for the intended business use case.

### Deliverables

- Project charter
- Dataset and schema notes
- Reproduced official BigQuery ML baseline
- Baseline evaluation results
- Prediction-time and leakage audit
- Phase 1 learning summary

### Completion Criteria

- The prediction unit and business use case are documented
- The official baseline runs successfully
- Baseline inputs, labels, and evaluation method are understood
- Potential leakage and prediction-time limitations are documented
- All important claims reference official documentation

---

## Phase 2 — Leakage-Safe Training Dataset

### Goal

Create a user-level training dataset using only information available
before each prediction cutoff.

### Deliverables

- Observation and label window definitions
- Label-building SQL
- Feature-building SQL
- Data quality checks
- Training-table schema and data dictionary

### Completion Criteria

- Features and labels are separated in time
- Dataset construction is reproducible
- Data quality checks pass
- Important dataset decisions are documented

---

## Phase 3 — Python Modeling and Controlled Experiments

### Goal

Build reproducible Python pipelines and compare models through
controlled experiments.

### Deliverables

- Temporal train/validation/test split
- Dummy and logistic-regression baselines
- Tree-based model
- Preprocessing pipeline
- MLflow experiment tracking
- Feature and window ablation experiments

### Completion Criteria

- Models use identical data splits
- Experiments change one main factor at a time
- PR-AUC and Lift@K are reported
- Final test data is evaluated only after model selection

---

## Phase 3A — Robustness and Uncertainty Audit

### Status

Complete.

### Goal

Evaluate whether the already-selected R4 model remains credible across earlier
time periods, random training seeds, repeated-visitor sampling uncertainty, and
predefined user slices.

Phase 3A is a post-selection robustness audit. It does not reopen model
selection, tune model parameters, or access the locked final test.

### Deliverables

- Four-fold purged rolling-origin temporal backtest
- Five-seed R4 stability audit
- Paired visitor-cluster bootstrap with 2,000 resamples
- Predefined validation-slice audit
- MLflow runs and versioned evidence for every audit
- Process validators that do not require favorable performance
- Explicit documentation of unsupported or low-support conclusions

### Main Findings

- R4 exceeded Logistic on AP, Lift@1%, weekly-min Lift, log loss, and Brier in
  all four rolling-origin folds.
- At the individual-week level, R4 Lift@1% was higher in 13 of 16 weeks, equal
  in one week, and lower in two weeks.
- Across five predeclared seeds, pooled AP and Lift@1% were stable, while
  weekly-min Lift showed greater seed sensitivity.
- The paired visitor-cluster bootstrap supported comparatively stable R4
  improvements in Lift@1% and log loss.
- The bootstrap AP interval included zero, so the project does not claim
  definitive statistical superiority for AP.
- R4 outperformed Logistic across all reported metrics in the six predefined
  slices with sufficient positive support.
- Mobile, tablet, and unknown-device slices lacked enough positive support for
  strong conclusions.

### Completion Criteria

- The selected model, feature representation, and seed remain unchanged.
- Every audit uses only its authorized train or validation records.
- Every Phase 3A run records `test_accessed=false`.
- Rolling folds preserve chronological order and purge overlapping label
  windows.
- Seed experiments change only the random seed.
- Bootstrap samples keep repeated cutoff rows from the same visitor together.
- Slice assignments are predefined and retain empty or unsupported slices.
- Acceptance depends on protocol integrity and reproducibility, not on R4
  winning.
- All evidence, limitations, and null or unfavorable findings are retained.
- All four Phase 3A GitHub issues are closed.

---

## Phase 4 — Production-Style Batch Pipeline

**Status:** Complete — closed 2026-11-07
**Closeout:** [Phase 4 closeout](docs/phases/phase-4-closeout.md)

### Goal

Convert the selected workflow into a testable batch scoring pipeline without
reopening model selection or accessing the consumed final test.

### Delivered

- Configuration-driven training on the permitted fit splits
- One hash-verified preprocessing-plus-model artifact
- Deterministic, label-free batch scoring
- Versioned and idempotent BigQuery prediction output
- Feature-logic unit tests and synthetic train-to-score integration tests
- Read-only GitHub Actions continuous integration
- Pre-label data, feature, prediction, and lineage monitoring
- Non-editable wheel reproduction in a clean Python environment
- Incident records for publishing, quality-gate, and path-resolution failures

### Completion Evidence

- All Issues #27–#35 passed independent acceptance audits and were closed.
- The shared Ruff, format, and pytest quality gate passes locally and in CI.
- Operational receipts record artifact, batch, Git, schema, and MLflow lineage.
- Scoring and monitoring evidence contain no labels and do not access test.
- Clean-environment reproduction uses no external services or production data.
- Limitations and deferred production concerns are explicit in the closeout.

---

## Phase 5 — Portfolio Release

**Status:** Complete — version 1.0 portfolio release

### Goal

Package the project so that a recruiter or interviewer can understand
and reproduce it.

### Deliverables

- Final README
- Results and architecture diagrams
- Model card
- Reproduction instructions
- Interview notes
- Resume bullet points
- Version 1.0 release

### Completion Criteria

- Repository can be understood without verbal explanation
- Main workflow is reproducible
- Results and limitations are clearly documented
- The project can be explained confidently in an interview

### Completion Evidence

- Recruiter-facing README, results, architecture, model card, limitations,
  resume bullets, three-minute explanation, and technical question bank are
  committed and linked.
- Phase 5 manifests lock the accepted document bytes and source-evidence hashes.
- Repository hygiene, targeted documentation tests, and the shared quality gate
  pass without reopening the consumed locked test.
- Version 1.0 is tagged from an exact green-CI `main` commit and published as a
  GitHub Release.
