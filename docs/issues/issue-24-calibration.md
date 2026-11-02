# Evaluate probability calibration for shortlisted models

## Goal

Determine whether post-hoc sigmoid or isotonic calibration improves the probability
quality of the shortlisted LightGBM R2 and R4 models without materially damaging
the marketing ranking produced at the top 1%.

## Why now

AP and Lift@1% answer whether likely purchasers are ranked near the top. They do
not establish that a score such as `0.05` means an observed purchase frequency near
5%. The latter matters if a future decision rule compares predicted benefit with
contact cost or campaign capacity.

## Pre-registered protocol

- Base models: `lgbm_r2_leaf_constrained` and
  `lgbm_r4_stochastic_regularized`.
- Methods: sigmoid (Platt-style logistic mapping) and isotonic regression.
- Temporary calibration source model: its tree count is selected by another nested
  temporal split and it is then fit on the earlier part of `train`.
- Purge: one weekly cutoff.
- Calibration set: final four `train` cutoffs.
- Evaluation: unchanged outer `validation` only.
- Test: locked and never loaded.
- Reliability diagnostic: 10 equal-frequency bins.
- Every base-model/method pair is a separate MLflow run linked to its Issue #50
  source run.

The calibrator is not fit on predictions from rows used to fit its temporary base
model, and outer validation is not used to fit either model or calibrator.

## Adoption gates

A calibrated representation is adopted only if it passes every gate:

- relative log-loss improvement at least 0.5%;
- relative ECE improvement at least 5%;
- Brier score increase no more than 0.000001;
- AP drop no more than 0.0005;
- Lift@1% drop no more than 0.5;
- weekly-min Lift@1% drop no more than 1.0;
- clean Git run and `test_accessed=false`.

Passing the experiment acceptance checks is not the same as adopting calibration.
If neither method passes every gate, the raw probability representation remains.

## Acceptance criteria

- [ ] Four current MLflow runs exist: R2/R4 × sigmoid/isotonic.
- [ ] All runs reference the current Issue #50 source-model run.
- [ ] All use 205,112 validation rows and 403 positives.
- [ ] Calibration-tail support is recorded and has at least 100 positives.
- [ ] Raw rescoring metrics reproduce source-model metrics.
- [ ] Log loss, Brier score, ECE/MCE, reliability tables, AP, Lift@1%, and
      weekly-min Lift are recorded.
- [ ] Calibrator artifacts and reliability tables are stored in MLflow.
- [ ] Adoption gates are applied mechanically and written to a decision record.
- [ ] No test data is accessed.
- [ ] Tests and the Issue #24 validator pass.

## References

- scikit-learn, *Probability calibration*:
  <https://scikit-learn.org/stable/modules/calibration.html>
- scikit-learn, `CalibratedClassifierCV`:
  <https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html>
- scikit-learn, `calibration_curve`:
  <https://scikit-learn.org/stable/modules/generated/sklearn.calibration.calibration_curve.html>
- Niculescu-Mizil and Caruana (2005), *Predicting Good Probabilities With
  Supervised Learning*: <https://doi.org/10.1145/1102351.1102430>
