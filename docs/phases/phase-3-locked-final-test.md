# Phase 3 — One-time locked final test

**Issue:** #26  
**Protocol:** `locked-final-test-v1`  
**Access budget:** one scoring attempt

## 1. What this evaluation means

All model, feature-window, calibration, and hyperparameter choices ended with Issue
#25. Issue #26 estimates how the frozen artifact performs on the later untouched
period. It is confirmation, not another development round.

The result must be reported even if it is disappointing. A weak result can indicate
temporal drift, limited positive support, or validation overfitting; it does not
authorize changing the model and rescoring the same test.

## 2. Why the train-only artifact is used

The exact R4 artifact compared on validation and selected by #25 is evaluated
without refitting. This provides the clearest validation-to-test comparison and
ensures that the tested object is exactly the object selected.

Combining train and validation could be reasonable for a later deployment model,
but it would produce a new artifact that was never directly compared in #25. A
deployment refit must therefore be a separate Phase 4 operation and may not replace
the final test estimate recorded here.

## 3. Frozen contract

```text
Model: lgbm_r4_stochastic_regularized
Trees: 168
Source run: 85a0150d05bf4961a892b1379bdc88b0
Decision run: 6975f1898cd94aeaae9b142b3defc623
Model URI: runs:/85a0150d05bf4961a892b1379bdc88b0/model
Features: mixed 7d + 30d
Probability: raw
Rare-category threshold: 500
Dropped feature: distinct_device_categories_30d
```

Expected test structure:

```text
Rows: 259,007
Positives: 551
Cutoffs: 5
First cutoff: 2017-06-19
Last cutoff: 2017-07-17
```

## 4. Metrics and interpretation

Report AP, ROC AUC, log loss, Brier, Precision/Recall/Lift@K, and per-cutoff
performance. AP must be interpreted with prevalence because random-ranking AP equals
the positive rate. Test-vs-validation comparisons are descriptive, not pass/fail
thresholds.

## 5. Pre-access installation and tests

```bash
cd /Users/liyouming/Documents/Projects/purchase-propensity-ml
conda activate purchase-propensity

gh issue edit 26 \
  --body-file docs/issues/issue-26-locked-final-test.md

pytest \
  tests/test_locked_final_test.py \
  tests/test_final_selection.py \
  tests/test_evaluation.py \
  tests/test_feature_contract.py

git diff --check
```

Commit the protocol **before any test download**:

```bash
git add \
  configs/phase3_final_test.yaml \
  docs/issues/issue-26-locked-final-test.md \
  docs/phases/phase-3-locked-final-test.md \
  src/purchase_propensity/evaluation/run_locked_final_test.py \
  src/purchase_propensity/evaluation/validate_locked_final_test.py \
  tests/test_locked_final_test.py

git commit -m "Add locked final test protocol"
git push origin main
git status --short
```

The status must be empty.

## 6. Authorized test materialization

After the protocol commit, download the complete test split once:

```bash
python -m purchase_propensity.data.download_bigquery \
  --split test \
  --allow-test
```

Do not use `--overwrite`. If the command reports that files already exist, stop and
inspect the existing manifest rather than replacing them.

Check the snapshot:

```bash
python - <<'PY'
import json
from pathlib import Path

manifest = json.loads(Path("data/manifests/modeling_v1.json").read_text())
rows = [item for item in manifest["files"] if item["split"] == "test"]
print("files =", len(rows))
print("rows =", sum(item["rows"] for item in rows))
print("positives =", sum(item["positives"] for item in rows))
print("cutoffs =", [item["cutoff_date"] for item in rows])
PY
```

Expected:

```text
files = 5
rows = 259007
positives = 551
cutoffs = 2017-06-19 ... 2017-07-17
```

If the tracked manifest changed, commit that authorized snapshot record before
scoring so the scoring run starts from a clean worktree:

```bash
git status --short
git add data/manifests/modeling_v1.json
git commit -m "Record authorized final test snapshot"
git push origin main
git status --short
```

If Git reports that the manifest is ignored or unchanged, do not force-add it. The
only requirement before scoring is that `git status --short` is empty.

## 7. One-time scoring command

This command consumes the test:

```bash
export FINAL_TEST_AUTHORIZATION=I_UNDERSTAND_TEST_IS_ONE_TIME

python -m purchase_propensity.evaluation.run_locked_final_test

unset FINAL_TEST_AUTHORIZATION
```

Do not execute it twice. Do not delete the receipt. If it errors, preserve
`reports/final_test/final_test_access_receipt.json` and report the error before any
recovery action.

## 8. Integrity validation

Validation may be rerun because it reads already-produced evidence rather than
rescoring test:

```bash
python -m purchase_propensity.evaluation.validate_locked_final_test
```

Success begins with:

```text
Issue #26 acceptance checks passed
```

## 9. Strict acceptance standard

- [ ] Protocol was committed before test materialization.
- [ ] Scoring started from a clean Git commit.
- [ ] Frozen source and decision runs matched exactly.
- [ ] Artifact SHA-256 was recorded.
- [ ] Receipt says `attempt=1`, `status=completed`.
- [ ] Test rows, positives, dates, and hashes passed.
- [ ] No refit occurred.
- [ ] One and only one current Issue #26 run exists.
- [ ] MLflow tags disclose test use.
- [ ] All required pooled and per-week metrics are finite.
- [ ] Acceptance does not depend on the metrics being favorable.
- [ ] No post-test model, feature, threshold, or calibration change is made.

## 10. Failure policy

If the receipt says `failed`, the test has still been accessed. Do not delete the
receipt or rerun. Record the incident, determine whether predictions were produced,
and create a separately reviewed recovery protocol. This avoids silently converting
one-time evaluation into repeated experimentation.

## 11. Results

Complete after the one-time runner and validator finish. The reported result cannot
be replaced by a tuned rerun.
