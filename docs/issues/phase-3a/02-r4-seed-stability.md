# Audit fixed R4 random-seed stability

## Purpose

Determine how much the fixed stochastic LightGBM configuration varies across
random seeds. The study measures robustness; it does not choose the best seed.

## Locked scope

- Train: complete approved Phase 3 train split.
- Evaluation: complete approved Phase 3 validation split.
- Model: fixed R4 configuration with 168 trees.
- Seeds, in execution order: `42`, `628`, `2026`, `3407`, `2027`.
- The preprocessing contract, rare-category threshold, feature set and every
  non-seed parameter remain unchanged.
- Test access: forbidden.

Seed 42 is the already-selected artifact. The other four seeds are retrospective
replications. No seed may replace it.

## Required metrics

For every seed report:

- AP, ROC AUC, log loss and Brier score;
- Precision@1%, Recall@1% and Lift@1%;
- weekly minimum and maximum Lift@1%;
- fit time and selected transformed-feature count.

Across seeds report mean, sample standard deviation, coefficient of variation,
minimum, maximum and all individual values. Descriptively report how many seeds
exceed Logistic, but do not use that count as an acceptance gate.

## Deliverables

- Versioned seed-audit YAML.
- Reusable runner and validator.
- Unit tests proving that only `random_state` changes.
- JSON registry and CSV summary.
- Five separate current MLflow runs tagged `experiment_family=r4_seed_stability`,
  seed, `test_accessed=false`, and Git metadata.
- Written interpretation of observed variability.

## Acceptance criteria

- [ ] Exactly the five predeclared seeds are run once each.
- [ ] Config snapshots demonstrate that only seed differs.
- [ ] All runs use identical train/validation manifests and row counts.
- [ ] Seed 42 reproduces the frozen R4 validation metrics within documented numerical tolerance.
- [ ] Every seed result is retained; no best-seed cherry-picking occurs.
- [ ] Summary statistics are calculated from all five seeds.
- [ ] MLflow contains parameters, metrics, Git state and artifacts for all seeds.
- [ ] No test data or final-test evidence is read by the runner.
- [ ] The validator passes whether variability is small or large and whether seeds beat Logistic or not.
- [ ] The final model, test estimate and Phase 3 decision remain unchanged.

## Non-acceptance triggers

- Changing regularization, trees, features or preprocessing between seeds.
- Reporting only the strongest seed.
- Promoting a new seed based on validation results.
- Any test access.
