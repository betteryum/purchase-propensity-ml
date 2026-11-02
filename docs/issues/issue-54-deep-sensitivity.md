## Goal

Run a bounded GPU sensitivity study after the first FT-Transformer challenger did
not displace the regularized LightGBM benchmark.

This issue extends, rather than rewrites, Issue #53. Issue #53 remains the first
preregistered FT-Transformer run. Issue #54 asks whether that result is stable
across seeds, whether a smaller regularized FT variant helps, and whether a
ResNet-like tabular neural network changes the model-family conclusion.

## Context

Validation benchmarks fixed before this study:

| Candidate | AP | Lift@1% | Weekly minimum Lift@1% |
|---|---:|---:|---:|
| Logistic Regression | 0.047894 | 25.287 | 23.649 |
| LightGBM R4 | 0.063404 | 29.998 | 24.724 |
| CatBoost C2 | 0.059287 | 27.519 | 22.574 |
| LambdaRank Q0 | 0.063596 | 26.279 | 20.424 |
| FT-Transformer, seed 42 | 0.055083 | 27.023 | 24.724 |

The seed-42 FT result is useful evidence, but one architecture configuration and
one random initialization cannot establish model-family stability.

## Preregistered screening runs

1. Reference FT-Transformer, seed 628. Only the random seed changes.
2. Reference FT-Transformer, seed 2026. Only the random seed changes.
3. Smaller regularized FT-Transformer, seed 42:
   - 2 blocks instead of 3;
   - block width 128 instead of 192;
   - attention dropout 0.25 instead of 0.20;
   - FFN dropout 0.15 instead of 0.10;
   - weight decay 1e-4 instead of 1e-5.
4. RTDL ResNet, seed 42, using the same 18 numeric and 6 categorical fields.
   Categorical fields are one-hot encoded by batch before the official ResNet
   backbone.

All runs use the same dataset version, temporal inner validation, purge rule,
early stopping, validation rows, metrics, and locked-test policy.

## Bounded budget and stopping rule

- Screening adds exactly four runs.
- At most one screening challenger can receive two additional seeds.
- Maximum new runs in Issue #54: six.
- No additional architecture search is permitted inside this issue.
- Test data remains inaccessible until Issue #26.

The reference FT family is summarized over seeds 42, 628, and 2026 using mean
and sample standard deviation for AP, Lift@1%, and weekly-minimum Lift@1%.

## Follow-up gate

A seed-42 screening challenger may receive seeds 628 and 2026 only when it meets
all of the following preregistered thresholds:

- AP is at least 95% of R4 AP;
- Lift@1% is at least the seed-42 FT Lift@1%;
- weekly-minimum Lift@1% is no more than 1.0 below R4;
- test was not accessed;
- Git commit and Kaggle evidence are verifiable.

If multiple challengers pass, only the one with the highest validation AP is
continued.

## Final deep-learning promotion rule

A three-seed deep-learning candidate enters the Issue #25 shortlist only when:

- mean AP is greater than R4 AP;
- at least two of three seeds beat R4 AP;
- mean Lift@1% is not below R4;
- weekly stability has no material regression;
- all three runs have Kaggle evidence, a clean Git commit, and MLflow records;
- test was not accessed.

## Deliverables

- `configs/phase3_deep_sensitivity.yaml`
- `kaggle/deep_sensitivity/deep_sensitivity_gpu.py`
- local Kaggle preparation, evidence registration, and validation commands
- four screening runs in the Phase 3 MLflow experiment
- a generated screening decision record
- a documented decision either to stop or to run one two-seed follow-up

## Acceptance criteria

- [ ] The worktree is clean before packaging Kaggle inputs.
- [ ] The private Kaggle Dataset contains only train and validation data.
- [ ] The Kaggle job uses a GPU and completes all four screening runs.
- [ ] The evidence ZIP passes archive integrity and hash verification.
- [ ] Each candidate has 205,112 validation rows and 403 positives.
- [ ] Each candidate has AP, ROC AUC, log loss, Brier score, Lift@1%, and weekly metrics.
- [ ] Four current Issue #54 runs are visible in MLflow.
- [ ] The validator reports the three-seed reference-FT mean and sample SD.
- [ ] The validator applies the preregistered follow-up gate.
- [ ] `test_accessed=false` for every run.
- [ ] The outcome and interview takeaway are committed before the issue is closed.

