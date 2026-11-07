# Phase 4 Clean-Environment Reproduction

**Status:** Implemented

**Issue:** #35

## Objective

Demonstrate that the committed repository can be cloned at one exact commit,
installed into an isolated Python 3.11 virtual environment, built as a wheel,
and exercised without relying on the developer's Conda packages, local data,
MLflow history, model artifact, BigQuery credentials, or locked test data.

## Reproduction boundary

The reproduction performs the following operations in a temporary directory:

1. fetch and clone the exact clean source commit from `origin`;
2. verify the initial clone is clean and contains no ignored runtime state;
3. create a fresh `venv` with system site packages disabled;
4. install the non-editable project from `.[dev,tree-lightgbm]`;
5. build one project wheel and record its SHA-256;
6. run the complete shared repository quality gate;
7. rerun the synthetic train-package-reload-score integration test explicitly;
8. record the resolved dependency freeze and hash-bound evidence;
9. register the report, metrics, tags, and artifacts in MLflow.

The temporary clone is deleted after evidence is collected.

## What this proves

- source installation does not depend on the existing Conda environment;
- all repository tests pass from the clean installation;
- the production LightGBM family can train on contract-shaped synthetic data;
- preprocessing and classifier persist and reload as one artifact;
- scoring produces deterministic ranked Parquet output;
- the repository can build a wheel;
- ignored local runtime state is not required.

## What this does not claim

- It does not retrain on the production snapshot.
- It does not access BigQuery, Kaggle, or any other data service.
- It does not access or reevaluate the consumed final test.
- It does not make a new model-quality claim.
- The first installation resolves the bounded dependency ranges in
  `pyproject.toml`; the exact resolved versions are recorded afterward in the
  committed freeze evidence. This is repeatable evidence, not a claim of
  bit-for-bit cross-platform builds.


## Portability finding

The first clean run detected that repository assets were resolved relative to
the installed module location. Editable installs had masked this behavior.
Incident 0003 records the failure and remediation. The accepted reproduction
must run only after the shared project-root resolver and non-editable CI
installation pass.

## Evidence

The clean run produces:

- `reports/phase4/clean_environment_report.json`;
- `reports/phase4/clean_environment_receipt.json`;
- `reports/phase4/clean_environment_freeze.txt`;
- `reports/phase4/clean_environment_quality_gate.log`;
- `reports/phase4/clean_environment_integration.log`;
- one MLflow run named `phase4_clean_environment`.

## Authoritative references

- [Python `venv` documentation](https://docs.python.org/3.11/library/venv.html)
- [pip repeatable installs](https://pip.pypa.io/en/stable/topics/repeatable-installs/)
- [Python Packaging tool recommendations](https://packaging.python.org/en/latest/guides/tool-recommendations/)
- [GitHub-hosted runner reference](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)
- [MLflow experiment tracking](https://mlflow.org/docs/latest/ml/tracking/)

## Acceptance criteria

- implementation begins from a clean `main` commit available on `origin`;
- the clone checks out exactly that commit and is initially clean;
- `.mlflow`, `data/interim`, and `artifacts/phase4` are absent from the clone;
- Python 3.11 isolated `venv` is used without system site packages;
- project import resolves from the isolated environment, not the source tree;
- one wheel is built and SHA-256 recorded;
- full Ruff, formatting, and pytest quality gate passes;
- repository test count is no lower than the predeclared minimum;
- synthetic train-to-score integration passes explicitly;
- exact resolved packages are recorded;
- evidence files are hash-bound to the receipt and logged to MLflow;
- no external service, production snapshot, label, or locked test is accessed;
- final evidence commit passes GitHub Actions and the independent audit.

