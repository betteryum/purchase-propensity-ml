# Incident 0002 — Repeated Static-Quality Gate Misses

**Status:** Resolved by Issue #33

**Impact:** Acceptance delay only; no model, prediction, or production data was
incorrect.

## Summary

Several Phase 4 changes passed their functional tests but reached final audit
with Ruff violations:

- Issue #29: an undefined type import and mutable class default;
- Issue #30: unsorted publishing-module imports;
- Issue #32: an unsorted integration-test import block.

Every violation was repaired before its issue closed. However, the recurrence
showed that the final independent audit had become the first reliable static
quality gate instead of the last confirmation.

## Root cause

1. Functional pytest commands were executed before a repository-wide lint gate.
2. Targeted Ruff commands did not prove that the complete repository passed.
3. `ruff format` and `ruff check` were treated as interchangeable even though
   formatting does not replace lint and import-order checks.
4. GitHub did not run required checks after a push or pull request.

## Corrective action

Issue #33 introduces one shared, fail-fast command:

```bash
bash scripts/quality_gate.sh
```

It runs, in order:

1. `ruff check --output-format=github .`;
2. `ruff format --check .`;
3. the complete `pytest` suite.

GitHub Actions calls this exact script on pushes to `main`, pull requests aimed
at `main`, and manual dispatches. The CI token has read-only repository content
permission, concurrent superseded runs are cancelled, and no auto-fix occurs in
CI. Developers must repair and review changes locally.

## Prevention and verification

- Local instructions and CI now invoke the same script.
- Lint and format are separate explicit gates.
- The gate covers the whole repository, not only files named in an issue.
- CI must be green for the exact accepted commit.
- Issue #35 will independently reproduce the workflow in a clean environment.

## Repository-wide baseline adoption

The first repository-wide gate exposed accumulated static-quality debt that
targeted issue-level checks had not detected.

Baseline repair evidence:

- 67 tracked Python files were normalized;
- Ruff lint passed across the complete repository;
- Ruff format check passed across 203 Python files;
- 19 focused regression tests passed;
- 202 complete repository tests passed;
- three non-automatic changes were individually reviewed:
  - one nested locked-split condition was combined without changing its logic;
  - two unused unpacked variables were renamed with underscore prefixes;
- no model parameters, metrics, data contracts, artifacts, predictions, or
  locked-test authorization rules were changed.

The large line diff was caused primarily by repository-wide formatting and is
kept in a separate commit from the CI implementation.
