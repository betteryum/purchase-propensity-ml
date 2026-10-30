# Phase 3 — Experiment roadmap

## Goal

Phase 3 does not search for the most complicated model. It builds a controlled
comparison in which every candidate uses the same point-in-time-correct data,
temporal split, metrics, and locked test policy.

## Current evidence

| Candidate | Validation AP | ROC AUC | Log loss | Decision |
|---|---:|---:|---:|---|
| Dummy prior | 0.001965 | 0.5000 | 0.014238 | No-information floor |
| Logistic Regression | 0.047894 | 0.9409 | 0.010563 | Current benchmark |
| Default LightGBM | 0.034298 | 0.9177 | 0.018794 | Do not promote |

The first LightGBM run is evidence about one default configuration, not a
verdict on boosted trees as a model family.

## Updated sequence

1. Build one tested probability and within-cutoff Top-K evaluator.
2. Register comparable runs in MLflow.
3. Audit unstable categorical levels and zero-variance or suspicious features.
4. Run controlled feature-group and observation-window ablations.
5. Train a regularized LightGBM candidate.
6. Train CatBoost with native categorical handling.
7. Train a cutoff-group ranking candidate for the marketing-list objective.
8. Optionally run one GPU tabular deep-learning challenger.
9. Compare temporal stability, calibration, Top-K value, runtime, and complexity.
10. Select the final model using validation only.
11. Run the locked test set exactly once.

## Fair-comparison contract

The following remain fixed unless the experiment explicitly names one as the
single changed variable:

- `modeling_v1` data contract;
- train and validation cutoff boundaries;
- target `future_purchase_14d`;
- no resampling of validation;
- the same pooled and per-cutoff metrics;
- weekly ranking within each cutoff;
- test data remains unopened.

## Primary decision criteria

1. Average precision and tie-aware expected Lift@1%.
2. Precision@1% and Recall@1% for the marketing capacity trade-off.
3. Stability across the four validation cutoffs.
4. Log loss, Brier score, and calibration if probabilities are used directly.
5. Training/scoring cost, explainability, and operational complexity.

## Model-family rationale

- Logistic Regression is the strong sparse, interpretable benchmark.
- Regularized LightGBM tests nonlinear interactions under explicit controls.
- CatBoost tests native categorical handling without a wide one-hot matrix.
- A ranking objective aligns training more directly with weekly Top-K lists.
- A GPU deep model is a stretch challenger, not a required winner.

## Guardrails

- A model is not promoted because it is fashionable or complex.
- The default LightGBM result must not be hidden or overwritten.
- Hyperparameters are selected on validation; test is not used for iteration.
- Every experiment records its hypothesis, changed variable, and decision.
- Report both pooled and per-cutoff results to expose temporal instability.
