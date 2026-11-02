# Phase 3 — Probability calibration

**Issue:** #24  
**Protocol:** `probability-calibration-v1`  
**Status:** pre-registered; fill the results section only after validation

## 1. What this experiment asks

The current models are primarily ranking models for a weekly top-K marketing list.
The leading R4 validation result has strong discrimination:

- AP: 0.063404;
- Lift@1%: 29.998;
- weekly-min Lift@1%: 24.724.

These numbers say the model moves many purchasers toward the top. They do **not**
say its probability values are numerically trustworthy.

Calibration asks a different question:

> Among rows assigned probability `p`, does the observed purchase frequency tend
> to be close to `p`?

For example, if many users receive `0.05`, a well-calibrated model should see about
5 purchases per 100 comparable scoring occasions. Calibration is useful when the
business later compares expected value with contact cost, chooses a probability
threshold, forecasts campaign volume, or combines model probability with an offer
margin. It does not prove that contacting a user causes a purchase; this remains a
propensity model, not an uplift model.

## 2. Discrimination and calibration are different

| Question | Main measures | Meaning |
| --- | --- | --- |
| Are purchasers ranked above non-purchasers? | AP, ROC AUC, Lift@1% | discrimination/ranking |
| Do predicted probabilities match frequencies? | log loss, Brier, reliability, ECE | calibration/probability quality |

A monotone sigmoid mapping usually preserves ranking, so AP and top-K metrics may
remain almost unchanged while log loss improves. Isotonic is non-decreasing but can
create ties, so top-K metrics can change slightly. That is why this issue evaluates
both probability quality and ranking guardrails.

## 3. Why calibration needs separate data

Fitting a calibrator to predictions for rows already used to fit the classifier is
optimistic: those scores are in-sample and often too confident. Fitting the
calibrator on outer validation would contaminate the same data later used to judge
and select it.

The protocol therefore partitions only the existing training period:

1. earlier train cutoffs: fit a temporary R2/R4 source model;
2. one weekly cutoff: purge gap;
3. final four train cutoffs: fit sigmoid/isotonic calibration;
4. all outer validation cutoffs: evaluate once without fitting;
5. test: never loaded.

Within the earlier fit period, a second nested temporal split selects the temporary
source model's tree count. The four-week calibration tail is outside both this
temporary model's parameter fitting and its early stopping. This extra nesting is
required because reusing the Issue #50 tree count would indirectly reuse labels from
the same late-train weeks now assigned to calibration. After calibration is learned,
the mapping is applied to scores from the corresponding full-train Issue #50 model.
This assumes the score scale is sufficiently transferable from the earlier-time
source model to the full-train model. The report must retain both raw and calibrated
reliability tables so that this assumption is visible rather than hidden.

## 4. Why R2 and R4

- R4 is the validation leader by AP and Lift@1%.
- R2 is a useful stability comparator: its weekly-min Lift was stronger than R4 in
  the regularized LightGBM study.

Calibration is not run on every historical experiment. Only candidates with a
plausible path to the final shortlist are included, limiting repeated validation
reuse.

## 5. Why sigmoid and isotonic

### Sigmoid

Sigmoid calibration learns a two-parameter logistic mapping from the model's raw
margin to observed labels. It is low variance and preserves score order. It is a
strong default when positives are rare.

### Isotonic

Isotonic regression learns a flexible non-decreasing step function. It can correct
non-sigmoid distortions but has higher variance and may create tied scores. The
training tail has far more than scikit-learn's warning threshold of roughly 1,000
calibration samples and must contain at least 100 positives, but positive support is
still small enough that isotonic overfitting remains a real risk.

## 6. Diagnostics

- **Log loss:** primary calibration objective; heavily penalizes confident errors.
- **Brier score:** mean squared error of probability forecasts.
- **Reliability table:** ten equal-frequency bins comparing mean prediction with
  observed purchase rate.
- **ECE:** bin-size-weighted absolute reliability error. It is a diagnostic, not an
  optimization target with a universal interpretation.
- **MCE:** largest bin-level absolute reliability error.
- **Mean predicted probability vs prevalence:** checks overall bias.
- **AP, Lift@1%, weekly-min Lift:** ranking guardrails.

Equal-frequency bins are used because the label is rare and fixed-width probability
bins could be almost empty. Bin-based ECE depends on the binning rule, so the rule is
versioned and both the table and summary are retained.

## 7. Pre-registered adoption rule

Calibration is adopted for a base model only if every condition holds:

1. relative log-loss improvement >= 0.5%;
2. relative ECE improvement >= 5%;
3. Brier increase <= 0.000001;
4. AP drop <= 0.0005;
5. Lift@1% drop <= 0.5;
6. weekly-min Lift drop <= 1.0;
7. clean Git evidence and no test access.

If both methods qualify, select the one with lower validation log loss. If neither
qualifies, retain raw probabilities. “All runs completed” is therefore not evidence
that calibration should be deployed.

## 8. Reproducible commands

Run from the repository root in the `purchase-propensity` conda environment.

```bash
python scripts/setup_issue24_gitignore.py

pytest \
  tests/test_calibration.py \
  tests/test_regularized_lightgbm.py \
  tests/test_evaluation.py \
  tests/test_mlflow_tracking.py

git diff --check
```

Pre-register the implementation before producing final evidence:

```bash
git add \
  .gitignore \
  configs/phase3_calibration.yaml \
  docs/issues/issue-24-calibration.md \
  docs/phases/phase-3-calibration.md \
  scripts/setup_issue24_gitignore.py \
  src/purchase_propensity/experiments/calibration.py \
  src/purchase_propensity/experiments/run_calibration.py \
  src/purchase_propensity/experiments/validate_calibration.py \
  tests/test_calibration.py

git commit -m "Add probability calibration experiment"
git push origin main
git status --short
```

`git status --short` must be empty. Then run:

```bash
python -m purchase_propensity.experiments.run_calibration

python -m purchase_propensity.experiments.validate_calibration
```

The runner is idempotent: an identical current fingerprint is retained unless
`--force` is explicitly passed. Do not use `--force` merely to seek a better result.

Inspect MLflow:

```bash
mlflow ui \
  --backend-store-uri "sqlite:///$(pwd)/.mlflow/mlflow.db" \
  --port 5000
```

Open <http://127.0.0.1:5000> and filter `tags.issue = 24`.

## 9. Strict acceptance checklist

- [ ] Unit/integration tests pass.
- [ ] Git worktree was clean when final runs started.
- [ ] Exactly four current Issue #24 runs exist.
- [ ] Each run links to its current Issue #50 source run.
- [ ] Raw rescoring exactly reproduces source AP, log loss, Brier, Lift@1%, and
      weekly-min Lift.
- [ ] Validation has 205,112 rows and 403 positives for every run.
- [ ] Calibration tail contains at least 100 positives.
- [ ] Reliability CSVs and calibrator artifact exist in MLflow.
- [ ] `git.dirty=false` and `test_accessed=false` for every run.
- [ ] Validator prints `Issue #24 acceptance checks passed`.
- [ ] Decision record applies all adoption gates; no manual metric cherry-picking.

## 10. Results

All four current MLflow runs passed the Issue #24 integrity checks. Every run used
205,112 outer-validation rows with 403 positives, referenced its current Issue #50
source model, had a clean Git state, and kept the test split locked.

| Base | Method | Log loss | Raw log loss | ECE | Raw ECE | Brier | AP | Lift@1% | Weekly-min Lift | Adopted |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| R2 | sigmoid | 0.010364 | 0.010298 | 0.000462 | 0.000162 | 0.001908 | 0.055201 | 29.006 | 25.799 | No |
| R2 | isotonic | 0.010604 | 0.010298 | 0.000494 | 0.000162 | 0.001923 | 0.046792 | 28.647 | 24.650 | No |
| R4 | sigmoid | 0.010262 | 0.010212 | 0.000362 | 0.000124 | 0.001896 | 0.063404 | 29.998 | 24.724 | No |
| R4 | isotonic | 0.010426 | 0.010212 | 0.000521 | 0.000124 | 0.001905 | 0.054220 | 29.868 | 24.724 | No |

### Interpretation

The raw models were already well calibrated on this validation period. R2 and R4
had raw ECE values of 0.000162 and 0.000124 respectively. Every post-hoc mapping
made both log loss and ECE worse:

- R2 sigmoid increased log loss by about 0.64% and ECE by about 185%;
- R4 sigmoid increased log loss by about 0.49% and ECE by about 192%;
- R2 isotonic increased log loss by about 2.97% and reduced AP by about 15.23%;
- R4 isotonic increased log loss by about 2.10% and reduced AP by about 14.48%.

Sigmoid preserved AP and top-1% ranking exactly, which is consistent with a monotone
score transformation, but it did not improve probability quality. Isotonic created
score ties and overfit the limited positive support in the calibration tail, hurting
both probability metrics and ranking discrimination.

### Decision

- retain raw `lgbm_r2_leaf_constrained` probabilities;
- retain raw `lgbm_r4_stochastic_regularized` probabilities;
- do not promote either sigmoid or isotonic calibration;
- carry the uncalibrated R4 representation into final validation selection;
- keep the test split locked.

This is a successful negative experiment: the pre-registered gates prevented a
standard post-processing technique from being adopted merely because it was run.

## References

- scikit-learn, *Probability calibration*:
  <https://scikit-learn.org/stable/modules/calibration.html>
- scikit-learn, `CalibratedClassifierCV`:
  <https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html>
- scikit-learn, `calibration_curve`:
  <https://scikit-learn.org/stable/modules/generated/sklearn.calibration.calibration_curve.html>
- scikit-learn, *Brier score loss*:
  <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html>
- Niculescu-Mizil and Caruana (2005), *Predicting Good Probabilities With
  Supervised Learning*: <https://doi.org/10.1145/1102351.1102430>
