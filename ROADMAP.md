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

## Phase 4 — Production-Style Batch Pipeline

### Goal

Convert the selected workflow into a testable batch scoring pipeline.

### Deliverables

- Configuration-driven training
- Saved preprocessing and model pipeline
- Batch scoring script
- Automated tests
- GitHub Actions workflow
- Monitoring proposal

### Completion Criteria

- Training and scoring run from commands
- Tests pass in CI
- Scoring output has a documented schema
- Failure cases and monitoring requirements are documented

---

## Phase 5 — Portfolio Release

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
