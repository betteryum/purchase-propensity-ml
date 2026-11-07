# Incident 0003 — Installed Package Resolved Repository Assets from `site-packages`

**Status:** Resolved

**Detected by:** Issue #35 clean-environment reproduction

## Summary

The first non-editable clean-environment run successfully cloned the repository,
created an isolated Python 3.11 environment, installed the project, built a
wheel, and passed static checks. Four Phase 3A tests then failed because the
installed modules searched for repository configuration under
`venv/lib/python3.11/configs`.

## Impact

The existing editable developer and CI installations placed package imports
inside the source checkout. As a result, module-level expressions based on
`Path(__file__).resolve().parents[3]` happened to identify the repository root.
After a normal wheel installation, the same expression identified a directory
inside the virtual environment instead.

No production data, final-test data, model result, or published prediction was
affected. The defect concerned application portability and was detected before
Issue #35 evidence was accepted.

## Root cause

Repository assets such as `configs/`, `reports/`, and `data/manifests/` are
application resources outside the Python package. Their location cannot be
derived reliably from an installed module's `__file__` path.

The original CI command used an editable installation:

```text
python -m pip install -e ".[dev,tree-lightgbm]"
```

That installation mode masked the invalid assumption.

## Remediation

- Added one shared project-root resolver.
- Resolve from an explicit `PURCHASE_PROPENSITY_PROJECT_ROOT` override or by
  searching upward from the working directory/source checkout for repository
  markers.
- Migrated source modules away from fixed `parents[3]` inference.
- Changed GitHub Actions to install the project non-editably.
- Added regression tests for nested working paths, explicit overrides, invalid
  overrides, source-wide forbidden patterns, and the CI installation contract.

## Prevention

The shared test suite now fails if a source module reintroduces the fixed
module-location pattern. CI imports the normally installed package, so future
code cannot rely silently on editable-install behavior.

