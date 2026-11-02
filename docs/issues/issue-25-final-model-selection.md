# Select final model from the validation scorecard

## Goal

Freeze exactly one model, source MLflow run, model artifact, feature representation,
and probability representation using validation evidence only. Do not load test.

## Final shortlist

- `lgbm_r2_leaf_constrained`
- `lgbm_r4_stochastic_regularized`

Logistic, CatBoost, LambdaRank, FT-Transformer, the symmetric 30-day model, and
calibrated variants remain in the consolidated scorecard as context. Their completed
issue decisions did not promote them to the final shortlist.

## Selection rule

1. Require Lift@1% >= 98% of the best shortlisted Lift@1%.
2. Require weekly-min Lift@1% >= 95% of the best shortlisted weekly minimum.
3. Require log loss and Brier no worse than Logistic.
4. Among models passing all guardrails, maximize validation AP.
5. If AP is within 0.0001, prefer Lift@1%, then weekly-min Lift, then log loss.

## Frozen representation

- mixed 7-day + 30-day features;
- raw probabilities;
- categorical minimum frequency 500;
- drop `distinct_device_categories_30d`;
- target `future_purchase_14d`;
- scoring unit `visitor-cutoff`.

## Acceptance criteria

- [ ] Consolidated validation scorecard is generated from current MLflow runs.
- [ ] All source runs have `git.dirty=false` and `test_accessed=false`.
- [ ] Exactly one final model is selected mechanically.
- [ ] Exact source run ID and `runs:/.../model` URI are frozen.
- [ ] Selected model artifact exists.
- [ ] Exactly one current Issue #25 MLflow decision run exists.
- [ ] Scorecard, manifest, and protocol are logged as artifacts.
- [ ] Test remains locked and is never loaded.
- [ ] Validator prints `Issue #25 acceptance checks passed`.

## References

- scikit-learn, *Common pitfalls and recommended practices*:
  <https://scikit-learn.org/stable/common_pitfalls.html>
- Google ML Crash Course, *Datasets: Dividing the original dataset*:
  <https://developers.google.com/machine-learning/crash-course/overfitting/dividing-datasets>
- MLflow, *Experiment Tracking*:
  <https://mlflow.org/docs/latest/ml/tracking/>
