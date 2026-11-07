# Phase 4 Continuous Integration

**Status:** Implemented

**Issue:** #33

## Purpose

Continuous integration turns local conventions into repository-enforced,
repeatable evidence. Every push and pull request to `main` runs the same quality
gate developers run locally.

## Quality gate

```bash
bash scripts/quality_gate.sh
```

The script fails immediately when any of these checks fails:

1. repository-wide Ruff lint;
2. repository-wide Ruff formatting check;
3. complete pytest suite.

Ruff lint and Ruff format remain separate because they enforce different
contracts. CI never uses `--fix`: automated checks report defects but do not
silently modify reviewed source code.

## Workflow controls

- Python 3.11 matches the supported project runtime.
- Ubuntu 24.04 is pinned explicitly so `ubuntu-latest` migration cannot change
  the accepted CI environment silently.
- Node 24-compatible official action versions avoid deprecated runtime
  compatibility behavior.
- The project is installed from `pyproject.toml` with development and LightGBM
  dependencies.
- pip caching reduces repeated dependency-download time.
- the GitHub token receives read-only repository-content permission;
- superseded runs on the same branch are cancelled;
- a 30-minute timeout prevents stuck jobs from consuming unlimited runner time;
- manual dispatch permits an explicit rerun when diagnosing infrastructure.

## Authoritative references

- [GitHub: Building and testing Python](https://docs.github.com/en/actions/tutorials/build-and-test-code/python)
- [GitHub Actions workflow syntax](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax)
- [Ruff GitHub Actions integration](https://docs.astral.sh/ruff/integrations/)

## Acceptance criteria

- workflow and shared local script are committed;
- workflow triggers on pushes and pull requests to `main`;
- permissions are explicitly read-only;
- CI installs the declared project extras rather than an ad hoc package list;
- local and remote runs execute the same script;
- lint precedes format, and format precedes tests;
- the repository-wide local quality gate passes;
- the exact pushed commit has a successful GitHub Actions run;
- the recurring static-quality incident is documented;
- no production data, BigQuery write, MLflow write, or locked-test access occurs.

