# Issue #57 runbook — R4 five-seed stability

This runbook separates protocol installation from final evidence generation.
Do not run the model while the newly installed protocol files are uncommitted:
the runner intentionally rejects a dirty worktree.

## Stage A — install and verify the protocol package

From VS Code Terminal:

```bash
cd /Users/liyouming/Documents/Projects/purchase-propensity-ml
conda activate purchase-propensity

git status --short
git rev-parse HEAD
```

The package should be downloaded to `~/Downloads`. If the browser saved it
elsewhere, change only the following variable:

```bash
ISSUE57_ZIP="$HOME/Downloads/issue57-r4-seed-stability.zip"

test -f "$ISSUE57_ZIP"
unzip -t "$ISSUE57_ZIP"
unzip -l "$ISSUE57_ZIP"
```

Before extraction, verify that none of the Issue #57 target files already
exists:

```bash
for path in \
  configs/phase3a_r4_seed_stability.yaml \
  data/manifests/modeling_v1_train_validation_only.json \
  docs/phases/phase-3a-r4-seed-stability.md \
  docs/issues/phase-3a/02-r4-seed-stability-runbook.md \
  src/purchase_propensity/experiments/run_r4_seed_stability.py \
  src/purchase_propensity/experiments/validate_r4_seed_stability.py \
  tests/test_r4_seed_stability.py
do
  if test -e "$path"; then
    echo "STOP: target already exists: $path"
    exit 1
  fi
done

unzip "$ISSUE57_ZIP" -d .
```

Run static checks and tests:

```bash
python -m ruff format --check \
  src/purchase_propensity/experiments/run_r4_seed_stability.py \
  src/purchase_propensity/experiments/validate_r4_seed_stability.py \
  tests/test_r4_seed_stability.py

python -m ruff check \
  src/purchase_propensity/experiments/run_r4_seed_stability.py \
  src/purchase_propensity/experiments/validate_r4_seed_stability.py \
  tests/test_r4_seed_stability.py

python -m pytest -q tests/test_r4_seed_stability.py
python -m pytest -q
git diff --check
git status --short
```

Paste the complete terminal output for review. Do not commit or run the model
yet. Protocol acceptance requires 10 Issue #57 tests, the full suite, clean
format/lint output, and exactly the seven intended new files.

## Stage B — freeze the protocol and generate evidence

After Stage A is reviewed, the protocol files will be committed so the runner
can start from `git.dirty=false`. The evidence command will use:

```bash
python -m purchase_propensity.experiments.run_r4_seed_stability \
  --tracking-uri "sqlite:///$(pwd)/.mlflow/mlflow.db" \
  --n-jobs 8
```

The independent validation command will use:

```bash
python -m purchase_propensity.experiments.validate_r4_seed_stability \
  --tracking-uri "sqlite:///$(pwd)/.mlflow/mlflow.db"
```

Do not execute Stage B before the protocol commit. Do not change the seeds,
model parameters, reproduction tolerance, row counts, or input paths in
response to an error. Return the traceback for diagnosis.

## Evidence to return

After the runner and validator complete, return:

- full runner output;
- full validator output;
- `git status --short` and `git rev-parse HEAD`;
- the seven generated `r4_seed_stability_*` report files;
- the five MLflow run IDs printed in the registry;
- a ZIP review bundle created from those report files.

The result is not accepted merely because performance is favorable. It is
accepted only when all frozen protocol, identity, MLflow, and no-test-access
checks pass.
