# Phase 4 — Configuration-Driven Training

**Status:** Implementation for Issue #27
**Protocol:** `phase4-training-v1`

## Purpose

Issue #27 converts the selected R4 experiment into a reproducible training
entrypoint. It freezes the selected representation and model parameters in a
version-controlled YAML file rather than scattering them across a notebook or
command history.

The command creates a deployment-style candidate. It does not repeat model
selection and does not create a new evaluation claim.

## Frozen Decision

| Property | Value |
|---|---|
| Model | `lgbm_r4_stochastic_regularized` |
| Phase 3 source run | `85a0150d05bf4961a892b1379bdc88b0` |
| Fit data | train + validation |
| Test access | prohibited |
| Trees | 168 |
| Seed | 42 |
| Rare-category threshold | 500 |
| Excluded feature | `distinct_device_categories_30d` |
| Probability representation | raw |

The Phase 3 evaluation artifact and locked final-test evidence remain
unchanged. Refitting on train + validation is an operational step performed
after model selection. The refitted deployment candidate has no additional
test-performance claim.

## Authoritative Basis

Google's Rules of ML recommends reusing training and prediction code and
testing infrastructure independently from model quality. Google Cloud's MLOps
guidance treats versioned configuration, metadata, reproducible pipelines, and
artifact lineage as separate concerns from exploratory model development.

Relevant documentation:

- https://developers.google.com/machine-learning/guides/rules-of-ml/
- https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
- https://mlflow.org/docs/latest/ml/tracking/
- https://scikit-learn.org/stable/modules/compose.html#pipeline

## Configuration Contract

`configs/phase4_training.yaml` records:

- Phase 3 model and source-run identity;
- approved fit splits;
- exact row and positive counts;
- feature representation;
- all LightGBM parameters;
- MLflow experiment;
- repository-relative outputs;
- explicit `test_accessed: false` and `evaluation_claim: false` flags.

The loader rejects unknown top-level or model keys, absolute paths, locked
splits, changed tree count, changed seed, changed source run, and changed data
totals.

## Two-Stage Runbook

### Stage A — install and validate implementation

Extract the Issue #27 package into the repository, install the package, run the
unit tests, and run validation-only mode. Validation-only mode checks config,
manifest totals, locked-split policy, feature count, and paths without fitting
a model.

Commit the implementation before producing final training evidence.

### Stage B — produce clean-worktree evidence

With a clean worktree, execute the full command. The command loads complete
train and validation snapshots, fits the frozen pipeline, saves the local
joblib output, logs the run to the Phase 4 MLflow experiment, and writes a
training receipt.

After training, the separate validation command cross-checks the receipt,
model checksum, frozen data totals, Git cleanliness, and MLflow tags.

## Expected Fit Contract

| Quantity | Expected |
|---|---:|
| Fit rows | 2,421,644 |
| Fit positives | 4,038 |
| Raw model features | 24 |
| Train-only transformed-feature reference | 182 |
| Refit transformed features | Learned and recorded at runtime |
| Test rows accessed | 0 |

## Important Boundary with Issue #28

Issue #27 produces an internal joblib pipeline so the training run has a
concrete output. Issue #28 will turn that output into the formal serving
artifact with an MLflow model signature, input example, dependency contract,
and load/predict acceptance test.

## Acceptance Criteria

- The YAML configuration is committed and contains no absolute path.
- The loader rejects `test` and `purged` splits.
- The loader rejects parameter drift from the selected R4 specification.
- Validation-only mode confirms 2,421,644 rows and 4,038 positives.
- The final full run starts from a clean Git worktree.
- MLflow records the Git commit, config fingerprint, source run, parameters,
  row counts, feature counts, and `test_accessed=false`.
- The receipt contains a repository-relative model path and SHA-256 hash.
- The receipt records the actual refit vocabulary size; it does not incorrectly
  require the train-only one-hot dimension to remain fixed.
- No validation or test metric is claimed by the deployment refit.
- All existing tests and new Issue #27 tests pass.
