# Phase 3 — Issue #23 Observation-window experiments

## 1. Outcome this experiment must produce

This experiment answers one narrow question:

> When predicting whether a visitor will purchase in the next 14 days, should
> the model see the previous 7, 14, or 30 days of behavior?

It does **not** choose the final model and it does not touch the test set. Its
output is a validated representation decision that will feed calibration and
final validation selection.

## 2. Why the current table cannot answer the question fairly

The current model input is asymmetric:

| Current field family | 7-day version | 30-day version |
|---|---:|---:|
| sessions | yes | yes |
| pageviews | yes | yes |
| hits, time on site, bounce, mobile | no | yes |
| prior purchase/revenue | no | yes |
| active days/country breadth | no | yes |
| latest category context | no separate version | one 30-day-derived value |

If we define “7-day only” by retaining only `sessions_7d` and
`pageviews_7d`, a worse result could mean either:

- seven days is too short; or
- the 7-day candidate was deprived of most feature families.

Those explanations are confounded. The experiment therefore rebuilds the
same feature semantics for every window before modeling.

## 3. Experimental unit and time geometry

One modeling row remains one `(visitor_id, cutoff_date)` scoring occasion. The
label remains purchase during the future 14-day label window. The new table is
long-form, so each scoring occasion appears three times:

| visitor | cutoff | observation window | label |
|---|---|---:|---:|
| A | 2017-05-15 | 7 | same label |
| A | 2017-05-15 | 14 | same label |
| A | 2017-05-15 | 30 | same label |

For a window of length `W`:

```text
feature_window_start = feature_window_end_exclusive - W days
include a session when:
session_date >= feature_window_start
AND session_date < feature_window_end_exclusive
```

The end boundary comes from the existing audited table. We do not quietly
remove or change the availability gap. Strict `< end_exclusive` also prevents
cutoff/future behavior from entering a feature.

## 4. Symmetric feature contract

Every window has exactly the same 23 model features.

### Numeric features (17)

- `has_history`;
- sessions, pageviews, hits, time on site;
- average and maximum pageviews;
- bounced sessions and bounce rate;
- mobile sessions and mobile rate;
- prior purchase sessions, transactions, and revenue;
- days since last session;
- active days and distinct countries.

### Categorical features (6)

- latest operating system and device category;
- latest country;
- latest channel grouping, traffic source, and traffic medium.

When no session exists in a window, numeric aggregates receive explicit
zero/no-history values and categorical fields receive `__NO_HISTORY__`.
`has_history` allows the model to distinguish that state from genuine measured
zeros. This is especially important for `time_on_site_seconds` because the
earlier staging process already converted source NULL to zero.

## 5. What is held fixed and what may change

| Item | Rule |
|---|---|
| label | future purchase in 14 days, unchanged |
| scoring population | identical visitor-cutoffs |
| train/validation/test boundaries | unchanged |
| availability gap | unchanged |
| feature semantics | identical across 7/14/30 days |
| learner | LightGBM R4 parameters |
| rare-category threshold | 500 |
| validation metrics | identical Issue #20 metrics |
| selected tree count | may vary by window, selected inside train only |
| test | locked and unavailable to the downloader/loader |

Tree count is allowed to vary because the optimal stopping point can change
when the input representation changes. It is selected using only the temporal
tail inside train, with one purge cutoff, then the selected number is refit on
all train rows. The outer validation set never chooses tree count.

## 6. Why these controls are authoritative

Feast documents point-in-time joins as the mechanism for retrieving feature
values as they existed at each historical event timestamp and avoiding future
feature values. Our strict session boundary implements that same principle.

scikit-learn warns that ordinary cross-validation is inappropriate for
time-ordered data because it can train on the future and evaluate on the past.
Our split and inner early-stopping tail preserve chronology.

LightGBM documents early stopping as validation-based selection of the best
iteration. We apply it only to a training-internal temporal holdout; the outer
validation remains the comparison set.

MLflow's experiment/run model records parameters, metrics, code state, and
artifacts. Every window is a separate run in the same validation experiment,
which makes the comparison reviewable rather than a terminal-only result.

Official sources:

- Feast point-in-time joins:
  <https://docs.feast.dev/getting-started/concepts/point-in-time-joins>
- scikit-learn `TimeSeriesSplit`:
  <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html>
- LightGBM early stopping:
  <https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.early_stopping.html>
- MLflow Tracking:
  <https://mlflow.org/docs/latest/ml/tracking/>

## 7. Expected data sizes

The existing spine has `2,841,748` visitor-cutoffs. Three windows therefore
produce:

```text
2,841,748 × 3 = 8,525,244 long-format rows
```

Per window, the split/positive totals must remain:

| split | rows | positives |
|---|---:|---:|
| train | 2,216,532 | 3,635 |
| validation | 205,112 | 403 |
| test | 259,007 | 551 |
| purged | 161,097 | 349 |

The local Phase 3 snapshot downloads only train and validation. Across three
windows this is `7,264,932` rows and `12,114` repeated window-label rows.

## 8. End-to-end runbook

### Observed BigQuery write constraints and final Sandbox design

The first optional materialization attempt used
`CREATE OR REPLACE TABLE ... AS SELECT`. BigQuery reported the CTAS job as
`DONE`, processed `309,645,343` bytes, and named the correct destination, but
the persisted table contained zero rows and no partitions. Independent
queries confirmed that the source had `2,841,748` rows and the three-window
expansion had the expected `8,525,244` rows.

An explicit `INSERT INTO ... SELECT` retry was then rejected because BigQuery
Sandbox does not allow DML without billing. Moving the same SQL between VS Code
and BigQuery Studio cannot change that backend permission.

The final Issue #23 path is therefore read-only and Sandbox-compatible:

1. Python requests one approved split/cutoff at a time;
2. SQL 10 computes symmetric 7/14/30-day rows directly from the audited spine
   and `sessions_v1`;
3. Python validates schema, keys, windows, nulls, rows, and labels;
4. the result is written to checksummed local Parquet;
5. the committed manifest identifies both source-table versions.

SQL 08 and SQL 09 remain documented as an optional billed-project
materialization path and as an engineering incident record. They are not run
in the Sandbox workflow.

### A. Install the package in VS Code Terminal

```bash
cd /Users/liyouming/Documents/Projects/purchase-propensity-ml
conda activate purchase-propensity
python -m pip install -e ".[dev,tree-lightgbm]"
```

### B. Install the Issue #23 package

Download `issue23_sandbox_readonly_v4.zip`, then run:

```bash
unzip -o ~/Downloads/issue23_sandbox_readonly_v4.zip -d .
python scripts/setup_issue23_gitignore.py
```

### C. Run code-level acceptance tests before cloud work

```bash
pytest \
  tests/test_observation_windows.py \
  tests/test_evaluation.py \
  tests/test_mlflow_tracking.py \
  tests/test_regularized_lightgbm.py

git diff --check
```

### D. Update GitHub Issue #23 automatically

If GitHub CLI is authenticated:

```bash
gh issue edit 23 \
  --repo betteryum/purchase-propensity-ml \
  --body-file docs/issues/issue-23-observation-windows.md
```

### E. Commit the preregistered protocol before seeing results

```bash
git add \
  .gitignore \
  configs/phase3_observation_windows.yaml \
  sql/08_build_observation_window_dataset.sql \
  sql/09_validate_observation_window_dataset.sql \
  sql/10_select_observation_window_input.sql \
  src/purchase_propensity/data/observation_windows.py \
  src/purchase_propensity/data/download_observation_windows.py \
  src/purchase_propensity/experiments/run_observation_windows.py \
  src/purchase_propensity/experiments/validate_observation_windows.py \
  scripts/setup_issue23_gitignore.py \
  tests/test_observation_windows.py \
  docs/issues/issue-23-observation-windows.md \
  docs/phases/phase-3-observation-windows.md

git commit -m "Preregister symmetric observation-window experiments"
git push origin main
```

This commit matters: it proves that the hypotheses, metric hierarchy, and
decision threshold existed before the validation results were observed.

### F. Preflight the BigQuery source schema

Run in BigQuery Studio:

```sql
SELECT
  table_name,
  column_name,
  data_type
FROM
  `ml-project-513100.purchase_propensity.INFORMATION_SCHEMA.COLUMNS`
WHERE
  table_name IN ('sessions_v1', 'modeling_dataset_v1')
ORDER BY
  table_name,
  ordinal_position;
```

Confirm that `sessions_v1` contains the session aggregates and context fields
used by SQL 08, and `modeling_dataset_v1` contains the visitor-cutoff-label
spine and `feature_window_end_exclusive`.

### G. Confirm the Sandbox-compatible query is read-only

Do not run SQL 08 or SQL 09 in Sandbox. Confirm that the actual download query
contains no write statements:

```bash
grep -nE "INSERT|UPDATE|DELETE|MERGE|CREATE OR REPLACE" \
  sql/10_select_observation_window_input.sql
```

Expected: no output.

The downloader accepts only `train` and `validation`; `test` and `purged` are
not command-line choices and are also rejected by the loader.

### H. Smoke-test one cutoff

```bash
python -m purchase_propensity.data.download_observation_windows \
  --split train \
  --cutoff 2016-09-05
```

Expected: one parquet containing three window variants and three identical
label totals for that cutoff.

### I. Download complete train and validation snapshots

The first command uses `--overwrite` only because the smoke cutoff already
exists. It does not overwrite the BigQuery source.

```bash
python -m purchase_propensity.data.download_observation_windows \
  --split train \
  --overwrite

python -m purchase_propensity.data.download_observation_windows \
  --split validation
```

Validate the manifest summary:

```bash
python - <<'PY'
import json
from pathlib import Path

manifest = json.loads(
    Path("data/manifests/observation_windows_v1.json").read_text()
)
for split in ("train", "validation"):
    files = [row for row in manifest["files"] if row["split"] == split]
    print(
        split,
        "files=", len(files),
        "rows=", sum(row["rows"] for row in files),
        "positives=", sum(row["positives"] for row in files),
    )
PY
```

Expected:

```text
train files=34 rows=6649596 positives=10905
validation files=4 rows=615336 positives=1209
```

### J. Commit the immutable snapshot manifest

The parquet files remain ignored. The small manifest is committed because it
records the BigQuery table version, file checksums, rows, positives, job IDs,
and bytes processed used by the experiment.

```bash
git add data/manifests/observation_windows_v1.json
git commit -m "Record observation-window data snapshot"
git push origin main

git status --short
```

The last command must show a clean worktree before modeling.

### K. Run the three validation experiments

```bash
python -m purchase_propensity.experiments.run_observation_windows \
  --window all \
  --verbosity 1
```

Each candidate performs train-internal temporal tree selection, refits on all
train rows, scores validation once, and registers itself in MLflow. Rerunning
the same committed protocol is idempotent; `--force` is only for an explicit
replacement after a documented reason.

### L. Apply strict acceptance and decision checks

```bash
python -m purchase_propensity.experiments.validate_observation_windows
```

Expected first line:

```text
Issue #23 acceptance checks passed
```

Then inspect the 7/14/30-day table, live mixed R4 benchmark, selected symmetric
window, adoption result, and decision-record path.

### M. Inspect MLflow

```bash
mlflow ui \
  --backend-store-uri "sqlite:///$(pwd)/.mlflow/mlflow.db" \
  --host 127.0.0.1 \
  --port 5000
```

Open <http://127.0.0.1:5000> and filter:

```text
tags.issue = "23"
```

## 9. Strict acceptance standard

### Data construction

- [ ] SQL 10 is read-only and contains no DML or table creation.
- [ ] Every downloaded visitor-cutoff has one row for each of 7/14/30 days.
- [ ] All three rows share the same label and split.
- [ ] No session occurs before window start or at/after end-exclusive.
- [ ] 7-day counts never exceed 14-day counts; 14 never exceeds 30.
- [ ] Required modeling values have no NULLs.
- [ ] Split rows and positives match the existing audited spine.
- [ ] Train and validation local files pass SHA-256 verification.
- [ ] Manifest records both `modeling_dataset_v1` and `sessions_v1` versions.

### Modeling protocol

- [ ] Exactly three current Issue #23 MLflow runs exist.
- [ ] Every run uses the exact R4 parameters and min-frequency 500.
- [ ] Each run selects trees only inside train and refits on all train rows.
- [ ] Validation has 205,112 rows and 403 positives for every run.
- [ ] Every run has `git.dirty=false` and `test_accessed=false`.
- [ ] Test and purged are rejected by both downloader and loader.
- [ ] Probability and ranking artifacts, early-stopping evidence, model, and
      feature importance exist for every run.

### Scientific reporting

- [ ] Report AP as primary, not accuracy or ROC AUC alone.
- [ ] Report Precision/Recall/Lift@1% within cutoff.
- [ ] Report four weekly cutoffs and minimum weekly Lift.
- [ ] Report log loss and Brier; do not ignore probability degradation.
- [ ] Report history coverage because shorter windows create more no-history
      rows.
- [ ] Compare against the live R4 run, not a manually copied result only.
- [ ] Apply the preregistered adoption threshold without changing it after
      seeing results.
- [ ] Do not claim causality: this selects a predictive representation.

## 10. How to interpret possible outcomes

- **7 days wins:** recent intent dominates; older activity may add noise.
- **14 days wins:** enough signal accumulates while stale history is limited.
- **30 days wins:** sparse buyers need a longer history to expose intent.
- **mixed R4 remains:** short-term recency plus long-term level is more useful
  than one uniform window.
- **small pooled win but unstable weeks:** do not adopt; the representation is
  not temporally reliable enough.

Whatever wins validation remains provisional. Issue #25 chooses the final
validation candidate and Issue #26 opens the locked test exactly once.
