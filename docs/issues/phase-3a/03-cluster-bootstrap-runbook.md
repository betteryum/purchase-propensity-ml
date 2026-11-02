# Issue #58 runbook — Paired visitor-cluster bootstrap

The experiment has two gates. First install and test the frozen protocol. After
those checks are reviewed, commit the implementation so the final audit starts
from `git.dirty=false`. Do not run the bootstrap from an uncommitted worktree.

## Stage A — install and test

From VS Code Terminal:

```bash
cd /Users/liyouming/Documents/Projects/purchase-propensity-ml
conda activate purchase-propensity

python -m zipfile -e \
  "$HOME/Downloads/issue58-paired-cluster-bootstrap.zip" \
  .
```

Run the Issue #58 tests:

```bash
python -m pytest -q tests/test_paired_cluster_bootstrap.py
```

Run formatting, lint, and the complete project suite:

```bash
python -m ruff format --check \
  src/purchase_propensity/experiments/cluster_bootstrap.py \
  src/purchase_propensity/experiments/run_paired_cluster_bootstrap.py \
  src/purchase_propensity/experiments/validate_paired_cluster_bootstrap.py \
  tests/test_paired_cluster_bootstrap.py

python -m ruff check \
  src/purchase_propensity/experiments/cluster_bootstrap.py \
  src/purchase_propensity/experiments/run_paired_cluster_bootstrap.py \
  src/purchase_propensity/experiments/validate_paired_cluster_bootstrap.py \
  tests/test_paired_cluster_bootstrap.py

python -m pytest -q

/usr/bin/git status --short
```

Return the complete output. Do not commit or execute the bootstrap until the
protocol checks are accepted.

## Stage B — freeze and run

After Stage A acceptance, commit the eight Issue #58 implementation files.
The final run command is:

```bash
python -m purchase_propensity.experiments.run_paired_cluster_bootstrap \
  --tracking-uri "sqlite:///$(pwd)/.mlflow/mlflow.db"
```

The runner performs no fitting. It first reproduces frozen source metrics,
then computes all 2,000 paired visitor-cluster replicates. Do not pipe this
command to a log file inside the repository because the runner requires a clean
worktree at startup.

The independent validator is:

```bash
python -m purchase_propensity.experiments.validate_paired_cluster_bootstrap \
  --tracking-uri "sqlite:///$(pwd)/.mlflow/mlflow.db"
```

The validator downloads the MLflow prediction snapshot, recomputes observed
metrics and all interval summaries, and replays all 2,000 cluster samples from
seed 2026. It does not refit either model.

## Evidence to return

Return:

- complete runner output;
- complete validator output;
- `git status --short` and `git rev-parse HEAD`;
- all five `paired_cluster_bootstrap_*` files under `reports/phase3a/`;
- the review ZIP made from those five files.

Do not evidence-commit, push, or close Issue #58 until the returned distribution
and MLflow validation have been reviewed.
