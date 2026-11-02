# Issue #59 runbook — Predefined validation slices

## Important sequence

The runner requires a committed, clean worktree. Install the implementation,
run static/unit checks, commit the protocol implementation, and only then run
the audit. Generated evidence is committed later, after independent review.

Do not run the locked final-test runner or load test data.

## 1. Install the implementation package

From the repository root, extract the supplied ZIP with Python's standard
library. The archive contains repository-relative paths.

```bash
python -m zipfile -t "$ISSUE59_ZIP"
python -m zipfile -e "$ISSUE59_ZIP" .
```

## 2. Run code checks

```bash
python -m pytest -q tests/test_validation_slice_audit.py

python -m ruff format --check \
  src/purchase_propensity/experiments/validation_slices.py \
  src/purchase_propensity/experiments/run_validation_slice_audit.py \
  src/purchase_propensity/experiments/validate_validation_slice_audit.py \
  tests/test_validation_slice_audit.py

python -m ruff check \
  src/purchase_propensity/experiments/validation_slices.py \
  src/purchase_propensity/experiments/run_validation_slice_audit.py \
  src/purchase_propensity/experiments/validate_validation_slice_audit.py \
  tests/test_validation_slice_audit.py

python -m pytest -q
```

## 3. Commit the frozen implementation

Add only the eight Issue #59 protocol files. Confirm that the worktree is clean
after the commit. Do not run the final evidence command from an uncommitted
tree.

## 4. Run the audit

Write the terminal log outside the repository so the clean-worktree guard does
not reject the run:

```bash
python -m purchase_propensity.experiments.run_validation_slice_audit \
  --tracking-uri "sqlite:///$(pwd)/.mlflow/mlflow.db" \
  2>&1 | tee "$HOME/Desktop/issue59-validation-slice-runner.log"
```

Expected terminal ending:

```text
Issue #59 predefined validation-slice audit completed.
No model was fit, tuned, calibrated, or selected.
test_accessed=false
```

## 5. Validate independently

```bash
python -m purchase_propensity.experiments.validate_validation_slice_audit \
  --tracking-uri "sqlite:///$(pwd)/.mlflow/mlflow.db" \
  2>&1 | tee "$HOME/Desktop/issue59-validation-slice-validator.log"
```

The validator must end with `Issue #59 process acceptance passed.` and
`test_accessed=false`.

## 6. Return evidence for interpretation

Return all six generated repository reports plus both Desktop logs. Do not
commit, push or close Issue #59 until the results have been interpreted and the
closeout document has been supplied.

## Failure handling

- Dirty-worktree rejection: do not bypass it; inspect `git status --short` and
  commit only the frozen implementation files.
- Missing source run/artifact: confirm the same `.mlflow/mlflow.db` used for
  Issues #57 and #58.
- Partition failure: return the error and do not edit slice definitions.
- Empty predefined group: retain its zero-count row and `empty_slice` metric
  reasons; this is a valid data-composition outcome.
- Low positive support: this is a valid result, not a runner failure.
- R4 losing a slice: this is a valid performance outcome, not a process failure.
- Undefined metric: retain the null and reason; do not replace it with zero.
