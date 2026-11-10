# Purchase propensity ML — recruiter brief

**Audience:** recruiters and hiring managers evaluating an early-career data
scientist or machine-learning engineer. No prior knowledge of the repository is
required.

## Project summary

I designed and built an end-to-end purchase-propensity project that ranks
eligible website visitors each week by their likelihood of purchasing during
the next 14 days. The work starts with business and prediction-time definitions,
not with a prebuilt modeling table: I audited the official session-level
baseline, reframed the task around weekly visitor cutoffs, built leakage-safe
features, compared model families under one temporal protocol, and packaged the
frozen model into a tested batch workflow.

On the one-time locked test, the highest-ranked 1% contained 161 of 551 future
purchasers. That group purchased at 6.21% versus 0.213% overall, a 29.20×
concentration relative to random targeting within the same weekly cutoffs.

## Why the project matters

A strong algorithm cannot repair the wrong prediction question or a dataset
that includes information unavailable at scoring time. This project therefore
treats problem definition, point-in-time data construction, evaluation
governance, uncertainty, and software delivery as parts of one system.

| Stage | What I delivered |
| --- | --- |
| Phase 1 — Problem definition | Reproduced the official baseline, identified its mismatch with forward-looking marketing, and defined a weekly visitor-cutoff contract |
| Phase 2 — Leakage-safe dataset | Built a 2,841,748-row point-in-time dataset with 7-day and 30-day history, a one-day availability gap, chronological splits, and purge boundaries |
| Phase 3 — Controlled modeling | Compared interpretable, tree-based, ranking, and neural candidates; selected the regularized LightGBM model on validation before test access |
| Phase 3A — Robustness audit | Audited earlier time periods, five training seeds, 2,000 visitor-cluster bootstrap samples, and predefined validation slices without replacing the frozen model |
| Phase 4 — Batch engineering | Added configuration-driven training, one preprocessing-plus-model artifact, deterministic scoring and ranking, versioned BigQuery output, tests, CI, pre-label monitoring, and clean-wheel reproduction |

## Evidence at a glance

- **Rare-event ranking:** final-test average precision was 0.0532, and Lift@1%
  was 29.20.
- **Capacity interpretation:** the top 1% captured 29.22% of all purchasers in
  the locked test.
- **Honest generalization:** validation-to-test average precision declined
  16.09%, and worst-week Lift declined 18.52%; both remain visible in the
  published results.
- **Uncertainty retained:** two of 16 rolling weeks were worse than Logistic,
  and bootstrap intervals for average precision, Brier score, and worst-week
  Lift included zero.
- **Engineering assurance:** the repository uses one local and CI quality gate,
  feature-logic unit tests, a synthetic train-to-score integration test, and a
  non-editable clean-environment wheel check.

## Skills demonstrated

- translating an operational decision into a measurable prediction contract;
- leakage-safe SQL feature engineering and temporal dataset design;
- imbalanced classification, ranking metrics, and capacity analysis;
- controlled experiments and one-time final-test governance;
- uncertainty analysis that preserves null and unfavorable findings;
- reusable Python packaging, artifact lineage, batch scoring, monitoring, and
  continuous integration;
- technical documentation that separates demonstrated evidence from future
  production requirements.

## Scope and responsible interpretation

This is a propensity model, not an uplift or causal model. It does not show
that marketing caused additional purchases or improved campaign ROI. The
repository demonstrates a **production-style batch pipeline**, not real-time
serving or a continuously operated company system. Monitoring currently covers
pre-label data quality, drift, selection, and lineage; live predictive
performance remains unavailable until mature outcomes can be joined.

Several device slices also lack enough positive examples for strong
conclusions. The project reports those gaps rather than presenting pooled
performance as universal.

## Explore the evidence

- Start with the [project README](../../README.md) for the full technical
  overview and reproduction path.
- Review [results and uncertainty](results-and-uncertainty.md) for frozen
  metrics, capacity analysis, Phase 3A robustness, and unfavorable findings.
- See [architecture and evidence flow](architecture.md) for the implemented
  batch system and explicit future-only boundaries.
- Read the [model card](model-card.md) for intended use, data, evaluation,
  monitoring, and risk documentation.
- Read [limitations and ethical considerations](limitations-and-ethics.md) for
  causal, privacy, fairness, data, and operational limits.
