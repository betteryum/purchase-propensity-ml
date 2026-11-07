# Phase 4 Train-to-Score Integration Test

**Status:** Implemented

**Issue:** #32

**Scope:** Phase 4 production-style batch pipeline

## Purpose

Unit tests prove that individual feature and scoring functions behave correctly.
This integration test proves that the real Phase 4 boundaries compose into one
working path:

1. validate contract-shaped training rows;
2. fit the real preprocessing pipeline and LightGBM model family;
3. package preprocessing and classifier in one unified artifact;
4. persist, hash, reload, and validate that artifact;
5. validate a label-free scoring batch;
6. generate deterministic probabilities, ranks, and top-1% selection;
7. atomically persist and reload the prediction output.

## Deliberate test boundary

The test uses a small deterministic synthetic dataset and pytest's temporary
directory. It does not access BigQuery, MLflow, the local production snapshot,
or the consumed final-test split. This makes the test suitable for local and CI
execution while still exercising the real in-process component interfaces.

The test is an integration check, not a model-quality experiment. It therefore
makes no AP, Lift, calibration, or business-performance claim.

## Failure classes covered

The test catches interface regressions that isolated unit tests may miss:

- feature order or dtype no longer accepted by preprocessing;
- training output cannot be packaged or deserialized;
- artifact metadata disagrees with the scoring interface;
- scoring accidentally requires labels or split membership;
- row identity is lost or duplicated;
- probabilities are invalid or ranking is nondeterministic;
- prediction output cannot survive a Parquet round trip.

## Acceptance criteria

- the test uses the repository feature contract and production component APIs;
- the dropped zero-variance feature remains excluded;
- only synthetic `train` rows are used;
- the artifact round trip preserves probabilities exactly;
- output row count and visitor-cutoff uniqueness are preserved;
- probabilities are finite and within `[0, 1]`;
- ranks are contiguous and sorted deterministically;
- top-1% selection uses `ceil(N * 0.01)`;
- neither labels nor `data_split` appear in scoring output;
- no BigQuery, MLflow, network, production snapshot, or locked-test access occurs;
- Issue #32 test, related tests, full suite, Ruff, and formatting all pass.

## Authoritative references

- [scikit-learn Pipeline](https://scikit-learn.org/stable/modules/compose.html):
  preprocessing and prediction steps remain bound in one fitted estimator
  interface.
- [pytest temporary directories](https://docs.pytest.org/en/stable/how-to/tmp_path.html):
  test artifacts are isolated by test function.
- [Google Rules of ML, Rule #5](https://developers.google.com/machine-learning/guides/rules-of-ml/#rule_5_test_the_infrastructure_independently_from_the_machine_learning):
  test infrastructure independently from the learning algorithm and verify
  that models can move from training to serving with consistent scores.
