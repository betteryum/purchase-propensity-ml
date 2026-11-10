# Purchase propensity ML — resume bullet bank

Use this document to select two or three evidence-backed bullets for a one-page
resume. The alternatives emphasize different parts of the same completed
portfolio project; they are not separate projects and should not all appear at
once.

## Recommended project heading

**Purchase Propensity ML — End-to-End Machine Learning Portfolio Project**  
Python · SQL · LightGBM · scikit-learn · BigQuery · MLflow · pytest · GitHub
Actions

## Data science version

- Reframed a session-level analytics benchmark into a weekly visitor-cutoff
  propensity problem; built a 2.84M-row, point-in-time dataset with mixed
  7-/30-day histories, a one-day availability gap, chronological splits, and
  purge boundaries.
- Benchmarked logistic regression, LightGBM, CatBoost, learning-to-rank, and
  neural tabular models under one temporal protocol; selected a regularized
  LightGBM on validation that achieved 29.20× Lift@1% and captured 29.22% of
  purchasers on a one-time locked test.
- Audited the frozen model with 4-fold rolling-origin backtests, 5 training
  seeds, 2,000 visitor-cluster bootstraps, and predefined slices; reported
  validation-to-test declines, 2/16 weaker weeks, and unsupported device slices
  rather than suppressing unfavorable evidence.

## Machine-learning engineering version

- Built configuration-driven training and a unified
  preprocessing-plus-LightGBM artifact with Git, MLflow, SHA-256,
  feature-contract, and runtime lineage; verified exact prediction parity after
  serialization and reload.
- Implemented deterministic, label-free batch scoring and Top-1% ranking for
  59,752 visitor-cutoffs; published schema-versioned BigQuery output with batch
  IDs, model and artifact identity, clustering, and verified idempotent retry
  behavior.
- Established a shared local/CI quality gate, feature-logic unit tests,
  synthetic train-to-score integration coverage, 50-check pre-label
  monitoring, and clean Python 3.11 wheel reproduction; kept delayed predictive
  performance explicitly pending until labels mature.

## Compact hybrid version

- Designed a leakage-safe weekly propensity system over 2.84M visitor-cutoff
  rows; selected a regularized LightGBM on validation that captured 161 of 551
  purchasers in the top 1% of a one-time locked test (29.20× Lift@1%).
- Converted the frozen model into a reproducible batch pipeline with a unified
  artifact, deterministic scoring, versioned BigQuery output, tests, GitHub
  Actions CI, pre-label monitoring, and clean-wheel reproduction; preserved
  lineage through Git, MLflow, hashes, and receipts.

## Recommended selection

- For a **data scientist or product data scientist** application, use the first
  two data-science bullets and add the robustness bullet when experimentation,
  validation, or statistical rigor is central to the job description.
- For an **ML engineer or applied ML engineer** application, use the first two
  engineering bullets and add the assurance bullet when testing, packaging, or
  monitoring is central.
- For a general new-grad application with limited space, use the two compact
  hybrid bullets. Do not combine every alternative into one project entry.
- Adapt keywords to a specific job description only when they remain accurate;
  do not add tools, deployment claims, or business outcomes that the repository
  does not demonstrate.

## Evidence and wording guardrails

| Evidence-backed wording | What it means | Do not rewrite it as |
| --- | --- | --- |
| 29.20× Lift@1% on a one-time locked test | The top 1% had 29.20 times the within-cutoff purchase concentration of random selection | Increased purchases or conversion by 29.20× |
| Captured 29.22% of purchasers in the top 1% | The ranked group contained 161 of 551 test positives | Achieved 29.22% accuracy |
| Production-style batch pipeline | Configuration, artifact, scoring, publication, testing, CI, monitoring, and reproduction were demonstrated | Fully production deployed |
| Versioned BigQuery output | A 59,752-row demonstration write and idempotent retry were verified | Operated a continuously scheduled cloud service |
| Pre-label monitoring | Data, drift, selection, and lineage checks run before outcomes mature | Monitored live AP, Lift, ROI, or campaign performance |
| Propensity model | Estimates who is more likely to purchase | Proved uplift, causality, or incremental campaign ROI |
| Robustness audit | Mixed evidence was recorded without reopening model selection | Proved universal stability across time and subgroups |

## Verification trail

- [Recruiter-facing project summary](recruiter-summary.md)
- [Results and uncertainty](results-and-uncertainty.md)
- [Architecture and evidence flow](architecture.md)
- [Model card](model-card.md)
- [Limitations and ethical considerations](limitations-and-ethics.md)

## Writing standard used

The bullets follow official career-service guidance to lead with action verbs,
describe accomplishments rather than duties, quantify relevant scale, tailor
language to the role, and keep every claim truthful and verifiable:

- [MIT resume checklist](https://capd.mit.edu/resources/resume-checklist/)
- [MIT: writing about your skills](https://capd.mit.edu/resources/resumes-writing-about-your-skills/)
- [Harvard: create a strong resume](https://careerservices.fas.harvard.edu/resources/create-a-strong-resume/)
- [Stanford CAR method](https://careered.stanford.edu/sites/g/files/sbiybj22801/files/media/file/car-method-for-developing-resume-content.docx-1.pdf)
- [UW–Madison recruiting expectations](https://careers.wisc.edu/recruiting-activity-expectations/)
