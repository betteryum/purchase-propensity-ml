# Phase 3A Issue #57 — Frozen R4 five-seed stability audit

## Status and decision boundary

This issue measures how much the already-selected R4 model varies when only
LightGBM's random seed changes. It is a retrospective robustness audit, not a
new model-selection exercise.

Seed 42 remains the selected Phase 3 model. It is deliberately included as the
first of the five predeclared seeds so that the audit both reproduces the
existing result and places that result in a small, fixed distribution of
training outcomes. No seed in this issue can replace seed 42, regardless of
which seed has the highest validation metric.

The locked Issue #26 test result is not read, rescored, sliced, or changed.
Acceptance evaluates protocol compliance and evidence completeness rather than
whether variance is small or R4 beats Logistic.

## Research question

> Does R4's validation result depend materially on the stochastic sampling path
> represented by seed 42?

LightGBM's `subsample=0.8`, `subsample_freq=1`, and
`colsample_bytree=0.8` make row and feature sampling part of training. Its seed
is therefore an experimental factor even when every model hyperparameter and
every input row is fixed. The audit changes that factor five times and retains
all outcomes.

This experiment estimates seed-to-seed training variability under one fixed
dataset, implementation, hardware environment, and preprocessing result. It
does not estimate all sources of uncertainty: data sampling, time drift,
software-version changes, and hardware changes are outside this issue.

## Why the five seeds are fixed in advance

The exact ordered set is:

```text
42, 628, 2026, 3407, 2027
```

Freezing the set before execution prevents favorable seeds from being added,
unfavorable seeds from being removed, or the number of trials from being
changed after metrics are observed. Five runs are enough for a bounded
portfolio audit, but they are not a large-sample estimate of the complete seed
distribution. The report therefore retains raw runs and descriptive summaries
rather than claiming a precise population variance.

## How seed 42 is connected to the selected model

Seed 42 is not merely one arbitrary trial:

- it is the seed of the selected model `lgbm_r4_stochastic_regularized`;
- its selected source run is
  `85a0150d05bf4961a892b1379bdc88b0`;
- it is rerun from the complete train split and scored on the complete
  validation split;
- all nine score metrics must reproduce the source run within absolute
  tolerance `1e-6` or relative tolerance `1e-4`;
- the new seed-42 audit run must have its own MLflow run ID and may not reuse
  the source run as if it were new evidence.

The reproduction comparison is saved separately. A failure is a process or
environment discrepancy that must be diagnosed; it is not permission to
change the tolerance, seed, parameters, or source reference.

## Frozen data and representation

The experiment uses:

- fit split: complete `train` only;
- evaluation split: complete `validation` only;
- dedicated safe manifest:
  `data/manifests/modeling_v1_train_validation_only.json`;
- expected train rows/positives: 2,216,532 / 3,635;
- expected validation rows/positives: 205,112 / 403;
- 24 raw R4 features;
- `distinct_device_categories_30d` excluded, as in the selected R4;
- categorical rare-level threshold 500;
- 182 expected transformed features.

The safe manifest exposes only train and validation records. The runner never
opens the mixed manifest that also describes test. It checks manifest and
feature-contract hashes before loading data.

The preprocessor is fit once on complete train and applied once to validation.
That transformed matrix is shared by all five classifiers. This is valid
because the representation is deterministic and identical across seeds; it
also isolates the classifier seed as the only intended model difference.

## Frozen R4 model

Every run uses 168 trees and the selected R4 parameters, including:

| Parameter | Fixed value |
|---|---:|
| learning rate | 0.05 |
| leaves / maximum depth | 15 / 5 |
| minimum child samples | 500 |
| L1 / L2 regularization | 0.5 / 5.0 |
| row subsample / frequency | 0.8 / 1 |
| column subsample | 0.8 |
| deterministic | true |
| force column-wise | true |

Only `random_state` changes. The runner stores resolved model parameters and a
SHA-256 fingerprint of all non-seed parameters for every run. The validator
requires the five non-seed fingerprints and resolved parameter dictionaries to
be identical.

`deterministic=true` and `force_col_wise=true` reduce accidental rerun
variation on CPU. They do not remove the intentional variation between the
five distinct seeds.

## Metrics and summaries

Each seed reports:

- AP and ROC AUC;
- log loss and Brier score;
- tie-aware expected Precision, Recall, and Lift at 1%;
- minimum and maximum weekly Lift at 1%;
- classifier fit time;
- transformed feature count;
- complete probability and weekly ranking evidence.

For every numeric field the audit reports mean, sample standard deviation
(`ddof=1`), coefficient of variation (`sample SD / abs(mean)`), minimum, and
maximum. CV is descriptive and should be interpreted together with the metric
scale; it can be unstable when a mean is close to zero and it does not express
statistical significance.

The approved Logistic validation result is loaded from the hash-pinned Phase 3
scorecard. The report counts how many R4 seeds are better for each metric, with
the correct direction for losses. These counts are descriptive only: they do
not select a seed and are not an acceptance gate.

## MLflow and idempotency

Each seed has an independent MLflow run in
`purchase-propensity-phase3-validation`. Every run records:

- `phase=phase-3a` and `experiment_family=r4_seed_stability`;
- model name, seed, and whether it is the selected reference seed;
- `test_accessed=false`, `selection_eligible=false`, and
  `may_change_final_selection=false`;
- `record_status=current`;
- `git.commit` and `git.dirty=false`;
- protocol, data-contract, manifest, source-run, and experiment fingerprints;
- resolved parameters, metrics, weekly evidence, protocol files, and a fitted
  pipeline artifact.

A semantic fingerprint includes the protocol, feature contract, safe manifest,
source run, Logistic reference, and seed. A complete current run with the same
fingerprint is reused after interruption. More than one current run for a
fingerprint is rejected.

## Output files

The runner writes the following under `reports/phase3a/`:

- `r4_seed_stability_results.json`: complete machine-readable evidence;
- `r4_seed_stability_scorecard.csv`: one row per seed;
- `r4_seed_stability_summary.csv`: mean, sample SD, CV, min, and max;
- `r4_seed_stability_logistic_comparison.csv`: descriptive counts against
  Logistic;
- `r4_seed_stability_weekly_metrics.csv`: all seed-by-week Top-1% evidence;
- `r4_seed_stability_reference_comparison.json`: new seed 42 versus its source
  run;
- `r4_seed_stability_registry.json`: exact run IDs and fingerprints.

## Execution flow

1. Install the package files and run the targeted and full test suites.
2. Commit the protocol and implementation so the worktree is clean.
3. Run the five-seed audit once. It loads train and validation only, shares the
   train-fitted representation, and creates or reuses one current run per seed.
4. Run the independent validator. It recomputes summaries and comparisons,
   checks the source-run reproduction, inspects every MLflow run and artifact,
   and applies no performance threshold.
5. Create a review bundle and return terminal output plus artifacts for
   interpretation before any evidence commit or issue closure.

The runner requires a clean committed Git worktree. Generated files under
`reports/phase3a/` therefore should not exist before the protocol commit unless
they are already ignored or removed after a failed dry run.

## Process acceptance

Issue #57 passes only if all of the following are true:

- the exact five seeds run in the frozen order, including seed 42 first;
- seed 42 reproduces source run `85a0150d05bf4961a892b1379bdc88b0`
  within the frozen numeric tolerance;
- complete train and complete validation counts match the feature contract;
- the dedicated manifest contains no split other than train and validation;
- preprocessing is fit on train only and produces 182 transformed features;
- all five seeds use identical train/validation row identities;
- only `random_state` differs; all non-seed parameters and 168 trees remain
  fixed;
- all five seed results, summaries, Logistic counts, and weekly rows are
  retained;
- five distinct independent current MLflow runs exist with complete artifacts;
- every final run comes from a committed clean worktree and records
  `test_accessed=false`;
- no `winner` or `best_seed` is emitted;
- the validator passes without imposing a direction or magnitude requirement.

## Valid performance outcomes

All of the following are valid outcomes and do not by themselves fail the
issue:

- seed 42 is best, worst, or in the middle;
- one, some, all, or no R4 seeds beat Logistic on a metric;
- AP or Lift varies substantially across seeds;
- probability losses are more stable than ranking metrics;
- weekly-min Lift is unstable;
- sample SD or CV is larger than expected.

A high-variance result is a substantive robustness finding, not a reason to
discard runs or replace seed 42. Phase 3A cannot alter the final model or the
locked test result.

## Non-acceptance and diagnosis

Stop and diagnose rather than changing the protocol if any of these occurs:

- seed 42 falls outside reproduction tolerance;
- a row count, positive count, feature count, or file hash differs;
- the source run or Logistic scorecard cannot be found in the existing MLflow
  store/project files;
- a resolved non-seed parameter differs between runs;
- more than one current run has the same fingerprint;
- Git is dirty when final evidence is attempted;
- any artifact or tag reports test access.

Do not respond by selecting a new seed, widening tolerance, editing the five
seeds, deleting an unfavorable run, or reading test.

## Issue-close standard

The issue is ready to close only after:

1. implementation tests pass;
2. the protocol/implementation commit is clean and recorded;
3. all five MLflow runs and seven report files exist;
4. the independent validator passes;
5. returned artifacts are reviewed and the observed variability is written
   without selecting a new seed;
6. an evidence/closeout document is committed and pushed;
7. the GitHub issue receives a concise evidence comment with commit, run IDs,
   summaries, limitations, and explicit confirmation that seed 42 and the
   locked test remain unchanged.

## References

- LightGBM parameter reference: seed hierarchy, sampling seeds,
  `deterministic`, and `force_col_wise`:
  <https://lightgbm.readthedocs.io/en/stable/Parameters.html>
- LightGBM `LGBMClassifier` API: `random_state` and estimator parameters:
  <https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html>
- scikit-learn, “Controlling randomness”: integer seeds and reproducible
  estimator fits:
  <https://scikit-learn.org/stable/common_pitfalls.html#controlling-randomness>
- Bouthillier et al. (2021), “Accounting for Variance in Machine Learning
  Benchmarks,” *Proceedings of Machine Learning and Systems* 3: multiple trials
  and reporting variability rather than relying on one outcome:
  <https://proceedings.mlsys.org/paper_files/paper/2021/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html>
- MLflow Tracking documentation: runs, parameters, metrics, tags, and artifacts:
  <https://mlflow.org/docs/latest/ml/tracking/>

## Observed Issue #57 result

The frozen audit completed at protocol commit
`cd8efa90209bbf37fddf33c25bb4f7cf4bf42595`. Five independent current
MLflow runs were created from `git.dirty=false`, the validator passed, and
`test_accessed=false`.

Seed 42 reproduced all nine source-run validation metrics with exactly zero
numeric difference. Across the five seeds, AP was 0.064196 ± 0.001000 sample
SD (CV 1.56%), and Lift@1% was 29.353 ± 0.415 (CV 1.41%). All five seeds
exceeded Logistic on pooled AP, Lift@1%, ROC AUC, and both probability losses.

Worst-week Lift was more seed-sensitive: weekly-min Lift averaged 22.359 with
sample SD 1.594 (CV 7.13%) and ranged from 20.424 to 24.724. Seed 42 was the
only R4 seed whose weekly-min Lift exceeded Logistic's 23.649. Seed 42 ranked
fourth of five on AP but first on pooled Lift and weekly-min Lift.

The evidence supports seed-stable pooled R4 performance but not a seed-stable
worst-week advantage over Logistic. Seed 42 remains the selected artifact; no
seed was promoted and the locked final-test evidence remains unchanged. Full
results and limitations are recorded in
`docs/issues/phase-3a/02-r4-seed-stability-closeout.md`.
