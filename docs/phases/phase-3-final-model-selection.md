# Phase 3 — Final validation model selection

**Issue:** #25  
**Protocol:** `final-model-selection-v1`  
**Test policy:** locked

## Purpose

This issue does not train another candidate. It consolidates completed validation
experiments and freezes one deployable model before the test split is opened.

Validation has already been reused across several bounded experiment families.
Therefore #25 must apply a pre-written decision rule and may not introduce another
round of tuning after viewing the scorecard.

## Evidence hierarchy

### Final shortlist

R2 and R4 are the only final-selection-eligible candidates because the regularized
LightGBM study promoted them and later challenger issues did not displace R4.

### Context evidence

The scorecard still includes:

- Logistic as the interpretable benchmark;
- CatBoost C2 as the strongest native-categorical challenger;
- LambdaRank Q0 as the strongest direct-ranking challenger;
- three-seed FT-Transformer summary;
- symmetric 30-day R4;
- prior calibration and representation decisions.

Context rows explain the decision but cannot silently reopen already closed
experiments.

## Decision logic

The business needs a high-quality top-1% list, but the model must remain stable
across weeks and emit usable probabilities. The selection rule is therefore:

1. Lift@1% must be at least 98% of the best shortlisted Lift.
2. Weekly-min Lift must be at least 95% of the best shortlisted weekly minimum.
3. Log loss and Brier must be no worse than Logistic.
4. Maximize AP among models passing those guardrails.
5. For an AP difference <= 0.0001, prefer Lift, weekly-min Lift, then log loss.

This prevents a model with a slightly higher pooled AP but materially weaker weekly
marketing performance from winning automatically.

## Why test remains unavailable

Validation is used to make the model decision. Test is reserved for #26, after the
chosen model name, source run, artifact URI, representation, and evaluation protocol
are committed. Looking at test now would turn it into another validation set.

## Runbook

```bash
cd /Users/liyouming/Documents/Projects/purchase-propensity-ml
conda activate purchase-propensity

python scripts/setup_issue25_gitignore.py

gh issue edit 25 \
  --body-file docs/issues/issue-25-final-model-selection.md

pytest \
  tests/test_final_selection.py \
  tests/test_regularized_lightgbm.py \
  tests/test_evaluation.py \
  tests/test_mlflow_tracking.py

git diff --check
```

Pre-register before generating final evidence:

```bash
git add \
  .gitignore \
  configs/phase3_final_selection.yaml \
  docs/issues/issue-25-final-model-selection.md \
  docs/phases/phase-3-final-model-selection.md \
  scripts/setup_issue25_gitignore.py \
  src/purchase_propensity/experiments/select_final_model.py \
  src/purchase_propensity/experiments/validate_final_selection.py \
  tests/test_final_selection.py

git commit -m "Add final validation model selection"
git push origin main
git status --short
```

The status must be empty. Then run:

```bash
python -m purchase_propensity.experiments.select_final_model
python -m purchase_propensity.experiments.validate_final_selection
```

## Acceptance checklist

- [ ] Tests pass and `git diff --check` is empty.
- [ ] Final evidence was produced from a clean commit.
- [ ] Scorecard uses validation only.
- [ ] All source rows contain current MLflow IDs.
- [ ] Shortlist contains exactly R2 and R4.
- [ ] Context rows are marked non-eligible.
- [ ] Exactly one model passes through the deterministic selection procedure.
- [ ] Manifest freezes source run and model URI.
- [ ] Decision run and selected source have `git.dirty=false`.
- [ ] Every relevant object has `test_accessed=false`.
- [ ] Test is not downloaded, loaded, queried, or scored.

## Results

The final-selection runner and validator completed successfully without accessing
test.

```text
Selected model: lgbm_r4_stochastic_regularized
Source run: 85a0150d05bf4961a892b1379bdc88b0
Decision run: 6975f1898cd94aeaae9b142b3defc623
Model URI: runs:/85a0150d05bf4961a892b1379bdc88b0/model
AP: 0.063404
Lift@1%: 29.998
Weekly-min Lift@1%: 24.724
Log loss: 0.010212
Brier: 0.001895
Test accessed: False
```

The shortlist's best Lift@1% was 29.998, making the 98% guardrail 29.398. R2's
Lift@1% of 29.006 did not pass that guardrail. The best weekly-min Lift was R2's
25.799, making the 95% guardrail 24.509; R4 passed with 24.724. R4 also had the
stronger AP, log loss, and Brier score.

The context models did not reopen their completed decisions. LambdaRank's marginally
higher AP was accompanied by materially weaker top-1% and weekly-min Lift; CatBoost
and the three-seed FT study did not beat R4; the symmetric-window and calibration
experiments retained the mixed-window raw-probability representation.

## Frozen decision

- model: `lgbm_r4_stochastic_regularized`;
- exact source run: `85a0150d05bf4961a892b1379bdc88b0`;
- exact model URI: `runs:/85a0150d05bf4961a892b1379bdc88b0/model`;
- feature representation: mixed 7-day + 30-day;
- probability representation: raw;
- dropped feature: `distinct_device_categories_30d`;
- categorical minimum frequency: 500;
- target: `future_purchase_14d`;
- scoring unit: visitor-cutoff;
- test policy: locked until Issue #26.
