# Phase 4 — Unified Preprocessing and Model Artifact

**Issue:** #28
**Protocol:** `phase4-unified-artifact-v1`
**Status:** Implemented; final evidence is generated only from a clean commit.

## Purpose

Issue #27 produced the frozen R4 deployment candidate. Issue #28 packages that
already-fitted sklearn `Pipeline` into one deployment-facing file. It does not
fit a model, compare candidates, access test, or make a new evaluation claim.

The unified artifact contains:

- the fitted `ColumnTransformer` preprocessing step;
- the fitted LightGBM classifier;
- the ordered 24-feature input contract;
- numeric and categorical feature membership;
- source training run and model SHA-256;
- exact runtime package versions;
- an explicit `test_accessed=false` marker.

## Why one artifact

Saving preprocessing separately from the classifier creates training-serving
skew risk. A caller could use a different imputation rule, category vocabulary,
scaling operation, or column order. The unified artifact exposes one
`predict_proba` interface and always invokes the fitted preprocessing followed
by the fitted classifier.

The package command compares the original Issue #27 pipeline with the
round-tripped artifact on 512 real training rows. The required maximum absolute
prediction difference is exactly zero.

## Trust and compatibility boundary

The format uses joblib because the project serves a native sklearn/LightGBM
pipeline in Python. Joblib is pickle-based and must never load an untrusted
file. The loader therefore requires an expected SHA-256 and checks it before
deserialization.

Joblib also requires compatible package versions. The artifact records Python,
joblib, LightGBM, NumPy, pandas, and scikit-learn versions. The validator rejects
a mismatched runtime. Phase 4's clean-environment reproduction test will later
exercise this contract in a fresh environment.

## Files

| File | Role |
|---|---|
| `configs/phase4_artifact.yaml` | Frozen packaging inputs and outputs |
| `deployment/artifact.py` | Trusted loader and prediction interface |
| `deployment/package_model.py` | Atomic packaging and equivalence check |
| `deployment/validate_artifact.py` | Receipt, hash, runtime, and MLflow checks |
| `tests/test_phase4_artifact.py` | Positive and fail-fast contract tests |
| `reports/phase4/artifact_receipt.json` | Committed packaging evidence |

The generated model file remains ignored by Git:

`artifacts/phase4/purchase_propensity_model_v1.joblib`

## Acceptance criteria

1. The source model hash matches the committed Issue #27 receipt.
2. Packaging starts from a clean Git commit.
3. No fitting method is called.
4. Pipeline steps are exactly `preprocessor` then `classifier`.
5. The artifact embeds the ordered 24-feature contract.
6. The artifact is written atomically.
7. SHA-256 is verified before deserialization.
8. Original and packaged predictions are exactly equal on 512 train rows.
9. Missing columns, an empty frame, a wrong hash, and malformed payloads fail.
10. Runtime versions match the versions embedded in the artifact.
11. MLflow records the packaging run and its provenance.
12. Test remains untouched and no evaluation claim is made.

## Authoritative references

- scikit-learn, *Pipeline* and *Model persistence* documentation.
- MLflow, *Model signatures and input examples* documentation.
- Google Cloud Architecture Center, *MLOps: Continuous delivery and automation
  pipelines in machine learning*.
