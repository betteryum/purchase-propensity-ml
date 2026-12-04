# Technical Interview Question Bank

This question bank prepares concise, evidence-backed answers about the frozen
purchase-propensity project. It extends the
[three-minute explanation](three-minute-interview-explanation.md) without
changing the model, reopening the consumed test, or adding performance claims.

Use the answers as reasoning outlines rather than scripts. Start with the direct
answer, add one or two pieces of evidence, state the relevant limitation, and
then let the interviewer choose where to go deeper.

## Problem framing and leakage control

### 1. Why did you not keep the official session-level BigQuery ML target?

The official tutorial predicts whether a completed session contains a
transaction. That is useful as a baseline, but it can observe the same session
in which the purchase occurs and therefore does not match a forward-looking
marketing decision. I reframed the problem as ranking an eligible visitor at a
weekly cutoff for purchase during the next 14 days. The result is a propensity
model, not an uplift or causal model.

### 2. What exactly is one modeling row?

One row is one anonymous browser-level `fullVisitorId` at one weekly cutoff.
Features summarize behavior before the cutoff, while the label records whether
that browser ID purchases in `[cutoff, cutoff + 14 days)`. The identifier is not
a verified person or household, so cross-device journeys remain incomplete.

### 3. How did you prevent feature leakage?

I reconstructed every feature point in time from sessions strictly before the
cutoff. The final representation combines 7-day and 30-day history and excludes
the calendar day immediately before scoring as an availability gap. Labels are
kept outside the observation windows, and automated tests cover cutoff
boundaries, aggregation, missing values, and feature contracts.

### 4. Why were purge gaps necessary?

The label lasts 14 days, so adjacent chronological splits could otherwise share
outcome periods even if their feature timestamps differ. Purge gaps remove rows
whose label windows would cross a split boundary. That preserves the temporal
meaning of train, validation, and locked-test evaluation.

## Modeling and evaluation

### 5. Why was average precision the primary model-selection metric?

The positive rate is about 0.17% in the full modeling table, so accuracy and ROC
AUC can look strong while saying little about rare positive retrieval. Average
precision directly summarizes precision-recall ranking across thresholds. I
used validation AP for selection and within-cutoff Lift@1% as the operational
capacity metric.

### 6. Why compute Lift@1% within each weekly cutoff?

Marketing capacity applies every week, not once over a pooled table. Ranking
within each cutoff prevents a high-scoring week from consuming another week's
capacity and makes the top 1% rule operationally reproducible. The deterministic
ranking contract also defines tie handling and output lineage.

### 7. Why did the regularized LightGBM win?

I compared dummy, logistic-regression, and tree-based candidates under the same
chronological data contract. The selected R4 LightGBM improved validation AP by
32.38% and Lift@1% by 18.63% relative to logistic regression. It was frozen on
validation with seed 42 and 168 trees before the locked test was opened.

### 8. Why were the raw probabilities retained instead of calibrated values?

The operational decision is ranking at limited capacity, and the calibration
candidate did not provide enough validation evidence to justify replacing the
already selected model. Raw scores therefore remain ranking scores, not
guaranteed individual purchase probabilities. A deployment requiring calibrated
risk would need a new prospective calibration and monitoring protocol.

### 9. How should 29.20× Lift@1% be interpreted?

At the predeclared top-1% capacity, the locked test selected 2,592
visitor-cutoff rows and captured 161 of 551 purchasers. Selected precision was
6.21%, compared with a 0.213% overall purchase rate, producing 29.20× lift
within the same cutoffs. It does not mean 29.20 times more purchases, 29.22%
accuracy, uplift, campaign ROI, or causal impact.

### 10. What did the locked test show that validation did not?

Ranking concentration remained strong, but several metrics weakened. Average
precision fell 16.09%, log loss and Brier score worsened, and weekly-min Lift@1%
fell 18.52%, while ROC AUC increased slightly. I retained those declines because
the purpose of a locked temporal test is to reveal generalization differences,
not confirm a preferred story.

## Robustness and uncertainty

### 11. What was the purpose of Phase 3A if the final model was already frozen?

Phase 3A audited credibility without reopening selection. It used four earlier
rolling-origin folds, five training seeds, 2,000 paired visitor-cluster
bootstrap resamples, and predefined validation slices. Acceptance depended on
protocol integrity and reproducibility rather than the model winning every
comparison.

### 12. Why bootstrap visitors instead of individual rows?

The same browser ID can appear at multiple weekly cutoffs, so row-level
resampling would treat correlated observations as independent. Resampling
visitor clusters preserves each visitor's repeated rows and enables paired
model comparisons on the same sampled visitors.

### 13. Which robustness findings were unfavorable or inconclusive?

R4 had lower weekly Lift than logistic regression in two of 16 rolling weeks,
and only frozen seed 42 beat logistic regression on weekly-min Lift. Bootstrap
intervals for AP, Brier score, and weekly-min Lift differences included zero.
Mobile had only 13 positives, tablet had none, and one predefined slice was
empty, so those subgroup conclusions are unsupported.

### 14. Did you perform a fairness audit?

No demographic fairness claim is supported because the public data contain no
protected-class attributes and browser IDs are incomplete proxies for people.
The project reports device and behavioral support limitations, but those are not
a substitute for demographic fairness evaluation. A real campaign would need
approved attributes, governance, and a prespecified fairness protocol.

## Engineering and operationalization

### 15. What makes the pipeline production-style?

The repository demonstrates configuration-driven training, a unified
preprocessing-plus-LightGBM artifact, deterministic label-free batch scoring,
versioned output, idempotent BigQuery publication, pre-label monitoring,
feature-logic tests, a synthetic train-to-score integration test, read-only CI,
and clean wheel reproduction. These are production-style controls, not evidence
of a continuously operated company production system.

### 16. How do you know the packaged artifact behaves like the fitted pipeline?

Packaging keeps preprocessing and the classifier together, records hashes and
lineage, reloads the artifact, and verifies prediction parity. Scoring validates
the input contract before prediction and writes model, artifact, batch, cutoff,
and scoring identifiers with each versioned output.

### 17. What can monitoring detect before labels arrive?

The 50-check monitoring demonstration covers schema, missingness, feature drift,
score and selection behavior, counts, and lineage. It cannot calculate live AP,
Lift, log loss, Brier score, incrementality, or ROI before outcomes mature.
Those remain delayed performance checks with explicit `pending_labels` status.

### 18. What would be required before using this for a real campaign?

A real deployment would need consent and suppression rules, identity and data
retention decisions, frequency caps, approved cost and value definitions,
scheduled orchestration, service ownership, alert thresholds, mature-label
joins, retraining and rollback policies, and prospective monitoring. A
randomized control group would be required to estimate incremental campaign
impact rather than propensity alone.

## Answering method

For each question:

1. Give the direct answer in one sentence.
2. Add the strongest relevant number or design choice.
3. State the boundary that prevents overclaiming.
4. Stop and invite the interviewer to choose the next layer of detail.

Do not memorize every sentence. Practice explaining the same reasoning with
different wording while keeping the evidence and limitations unchanged.

## Evidence trail

- [Results and uncertainty](results-and-uncertainty.md)
- [Architecture and evidence flow](architecture.md)
- [Model card](model-card.md)
- [Limitations and ethical considerations](limitations-and-ethics.md)
- [Phase 3A closeout](../phases/phase-3a-closeout.md)
- [Phase 4 closeout](../phases/phase-4-closeout.md)
- [Phase 5 evidence map](../phases/phase-5-evidence-map.md)
