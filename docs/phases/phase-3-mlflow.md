# Phase 3 — MLflow experiment tracking

## Objective

Create one durable validation experiment ledger before running feature and
model experiments. The three existing baselines are registered from their
saved artifacts and Issue #20 scorecard without retraining.

The experiment is named:

```text
purchase-propensity-phase3-validation
```

The final locked test evaluation will not be written to this experiment. Issue
#26 will use a separate final-test experiment so validation iteration and the
one-time test result cannot be confused.

## Why Issue #20 changes Issue #21

Every future run must log the same decision metrics:

- Average Precision;
- ROC AUC, log loss, and Brier score;
- expected Precision@K, Recall@K, and Lift@K;
- weekly minimum and maximum Lift@K;
- scoring time.

Average Precision measures the full ranking, while Lift@1% represents the
weekly marketing capacity. Weekly extrema expose temporal instability. A run
cannot be selected from a single favorable metric.

## MLflow object contract

| MLflow object | Project content |
|---|---|
| Experiment | Phase 3 validation comparisons |
| Run | One model or one controlled variant |
| Parameters | Model settings, data contract, target, environment versions |
| Metrics | Shared validation probability and Top-K metrics |
| Tags | Git commit, dirty state, model family, test-access state |
| Artifacts | Model, scorecards, feature contract, environment, evaluation JSON |

The baseline runs use `run_origin=existing-artifact-registration`. This is an
honest distinction: MLflow did not orchestrate their original training. Future
experiments must open the MLflow run before fitting.

## Local architecture

- Backend metadata: `.mlflow/mlflow.db` (SQLite).
- Artifact store: `.mlflow/artifacts/`.
- Both are local generated state and must be ignored by Git.
- A portable registry manifest is written to
  `reports/metrics/mlflow_baseline_registry.json`.

SQLite is sufficient for a single-developer local portfolio workflow. A shared
team deployment would use an MLflow Tracking Server and shared backend/artifact
store instead.

## Idempotency

The registration key contains:

```text
evaluation protocol + model name + semantic scorecard fingerprint
```

The semantic fingerprint includes the data contract, evaluation protocol,
model paths, probability metrics, and ranking results. It excludes volatile
fields such as `created_at_utc` and `scoring_seconds`. Re-running evaluation
with unchanged predictions therefore does not create duplicate baseline runs.
The raw file SHA-256 is also recorded for exact artifact auditing. `--force` is
reserved for an explicitly desired duplicate run.

When a run is deliberately replaced, the earlier matching run is retained for
audit history but tagged `record_status=superseded` and
`selection_eligible=false`. Exactly one run per baseline is tagged
`record_status=current` and may participate in model comparisons.

## Test lock

Registration fails unless:

- `evaluation_split == validation`;
- `test_accessed == false`;
- every model has 205,112 rows and 403 positives;
- the model set is exactly Dummy, Logistic, and default LightGBM.

Every run is tagged `test_accessed=false`.

## Commands

Add local MLflow state to `.gitignore`:

```gitignore
/.mlflow/
/mlruns/
```

Install the project environment:

```bash
python -m pip install -e ".[dev,tree-lightgbm]"
```

Run tests:

```bash
pytest tests/test_mlflow_tracking.py
```

Register the three saved baselines:

```bash
python -m purchase_propensity.tracking.register_baselines
```

Validate the registry:

```bash
python -m purchase_propensity.tracking.validate_registry
```

The final validator requires `git.dirty=false`. During diagnosis only, the
structure of an intentionally dirty development run can be inspected with
`--allow-dirty`; such a run does not satisfy the final acceptance criteria.

Start the UI from the repository root:

```bash
mlflow ui \
  --backend-store-uri "sqlite:///$(pwd)/.mlflow/mlflow.db" \
  --port 5000
```

Open <http://127.0.0.1:5000>.

## Acceptance criteria

- [ ] One validation experiment exists.
- [ ] Exactly one current run exists for each of the three baseline models.
- [ ] Re-running registration does not create duplicates.
- [ ] All runs record the same required metric schema.
- [ ] AP and expected Lift@1% reproduce the Issue #20 scorecard.
- [ ] Weekly minimum and maximum Lift@1% are searchable metrics.
- [ ] Parameters include model hyperparameters and contract version.
- [ ] Tags include commit SHA, dirty state, model family, and test lock.
- [ ] Artifacts include model, scorecards, contract, environment, and evaluation JSON.
- [ ] Existing runs are labeled as retrospective artifact registration.
- [ ] `test_accessed=false` for every run.
- [ ] A test-accessed scorecard is rejected.
- [ ] SQLite and artifact-store files are not committed.
- [ ] Registry manifest contains no absolute local paths.

## Official references

- MLflow Tracking: <https://mlflow.org/docs/latest/ml/tracking/>
- MLflow Tracking Server: <https://mlflow.org/docs/latest/ml/tracking/server/>
- MLflow Python API: <https://mlflow.org/docs/latest/api_reference/python_api/mlflow.html>
- MLflow scikit-learn integration: <https://mlflow.org/docs/latest/ml/traditional-ml/sklearn/>
