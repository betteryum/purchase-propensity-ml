# Results and uncertainty

**Status:** Frozen Phase 3 and Phase 3A evidence for portfolio presentation

**Model:** `lgbm_r4_stochastic_regularized`

**Claim boundary:** This document presents committed offline evidence. It does
not report live campaign performance, causal impact, or a new evaluation.

## Result in one sentence

On the one-time locked final test, selecting the highest-ranked 1% within each
weekly cutoff captured 161 of 551 purchasers (29.22% recall) at 6.21% precision,
or 29.20 times the purchase concentration of random targeting.

The overall test purchase rate was 0.213%. The result measures concentration of
future purchasers, not purchases caused by marketing.

## Evaluation contract

| Item | Contract |
|---|---|
| Prediction unit | One eligible visitor at one weekly cutoff |
| Observation | Mixed 7-day and 30-day history |
| Availability gap | The calendar day before cutoff is excluded |
| Label | Purchase in `[cutoff, cutoff + 14 days)` |
| Cadence | Weekly |
| Selection metric | Validation average precision (AP) |
| Operational metric | Within-cutoff Lift@1% |
| Model selection | Validation only |
| Final confirmation | One-time locked test; now consumed |

Average precision is appropriate for the rare positive class because it
summarizes the precision-recall tradeoff. Lift@1% answers the capacity question:
how concentrated are purchasers among the top 1% selected within each week?

## Validation model selection

All candidate comparisons in this section use the same validation period. Only
the frozen winner entered the final test.

| Validation model | AP | Lift@1% | Decision |
|---|---:|---:|---|
| Dummy prior | 0.001965 | 1.000 | Ranking baseline |
| Logistic | 0.047894 | 25.287 | Strong interpretable benchmark |
| Default LightGBM | 0.034298 | 24.544 | Did not beat Logistic |
| Frozen R4 LightGBM | **0.063404** | **29.998** | Selected before test access |

![Two-panel validation comparison showing AP and Lift at one percent for Dummy, Logistic, Default LightGBM, and frozen R4](../assets/results/validation-model-comparison.svg)

The chart's complete data are in the table above. R4 improved over Logistic by
32.38% on AP and 18.63% on Lift@1%. This is validation evidence, not a claim that
R4 would beat every alternative on the locked test. Rejected candidates were
not scored on that test.

## Locked final-test confirmation

The final test was evaluated once using the frozen artifact. It contained
259,007 visitor-cutoff rows, 551 purchases, and five weekly cutoffs.

| Metric | Validation | Locked test | Test change |
|---|---:|---:|---:|
| AP ↑ | 0.063404 | 0.053201 | −16.09% |
| ROC AUC ↑ | 0.946933 | 0.950665 | +0.39% |
| Log loss ↓ | 0.010212 | 0.010915 | +6.88% (worse) |
| Brier score ↓ | 0.001895 | 0.002063 | +8.85% (worse) |
| Lift@1% ↑ | 29.998 | 29.198 | −2.67% |
| Weekly-min Lift@1% ↑ | 24.724 | 20.146 | −18.52% |

The test retained strong ranking concentration, but it did not reproduce every
validation number. AP, probability-loss metrics, and worst-week Lift weakened.
This generalization gap is part of the result, not an exception to hide.

At the primary 1% capacity, the model selected 2,592 visitors and captured 161
purchasers. Capacity changes the precision-recall tradeoff:

| Weekly capacity | Selected | Purchasers captured | Precision | Recall | Lift |
|---:|---:|---:|---:|---:|---:|
| 0.1% | 262 | 33 | 12.60% | 5.99% | 59.20 |
| 0.5% | 1,297 | 108 | 8.33% | 19.60% | 39.14 |
| 1.0% | 2,592 | 161 | 6.21% | 29.22% | 29.20 |
| 2.0% | 5,183 | 240 | 4.63% | 43.56% | 21.77 |
| 5.0% | 12,953 | 355 | 2.74% | 64.43% | 12.88 |

The 1% operating point was declared before test access. The other capacities
show sensitivity, not a post-test threshold selection. A real campaign capacity
would also require contact cost, budget, customer value, channel constraints,
and experimental evidence of incremental impact.

## Robustness and uncertainty

Phase 3A audited the frozen model without reopening selection. Every Phase 3A
run recorded `test_accessed=false`.

### Temporal backtest

Four purged rolling-origin folds used earlier train-period data. R4 exceeded
Logistic on pooled AP, Lift@1%, weekly-min Lift, log loss, and Brier score in all
four folds. The mean R4-minus-Logistic differences were:

| Metric | Mean fold difference | Range across folds | Favorable direction |
|---|---:|---:|---|
| AP | +0.015706 | +0.008968 to +0.019485 | Positive |
| Lift@1% | +3.848 | +1.168 to +6.417 | Positive |
| Weekly-min Lift@1% | +4.993 | +2.982 to +8.848 | Positive |
| Log loss | −0.000324 | −0.000393 to −0.000230 | Negative |
| Brier score | −0.00002282 | −0.00002972 to −0.00001702 | Negative |

![Bar chart of R4 minus Logistic weekly Lift at one percent across 16 rolling-origin weeks](../assets/results/rolling-weekly-lift-delta.svg)

The weekly chart prevents the four positive fold averages from hiding local
downside: 13 weeks higher, 1 equal, and 2 lower for R4. The folds share
expanding history and are not independent future samples, so they do not
guarantee future-week performance.

### Random-seed stability

Five declared seeds changed only LightGBM's `random_state`.

| Metric | Five-seed mean | Coefficient of variation |
|---|---:|---:|
| AP | 0.064196 | 1.56% |
| Lift@1% | 29.353 | 1.41% |
| Weekly-min Lift@1% | 22.359 | 7.13% |

All five seeds exceeded Logistic on pooled AP and Lift@1%. Only seed 42 exceeded
Logistic on weekly-min Lift@1%. Pooled performance was comparatively stable,
while worst-week performance was more seed-sensitive. No new seed replaced the
frozen seed 42.

### Paired visitor-cluster bootstrap

The validation set contains repeated visitor-cutoff rows, so the audit resampled
86,535 visitors rather than treating 205,112 rows as independent. It used 2,000
paired replicates, bootstrap seed 2026, and 95% percentile intervals.

| R4 minus Logistic | Observed | 95% interval | Favorable replicates | Reading |
|---|---:|---:|---:|---|
| AP | +0.015510 | [−0.000801, +0.037400] | 97.00% | Includes zero |
| Lift@1% | +4.710 | [+0.958, +8.577] | 99.20% | Excludes zero |
| Log loss | −0.000350 | [−0.000515, −0.000189] | 100.00% | Excludes zero |
| Brier score | −0.0000179 | [−0.0000381, +0.0000009] | 96.85% | Includes zero |
| Weekly-min Lift@1% | +1.075 | [−3.702, +9.429] | 76.45% | Includes zero; exploratory |

For log loss and Brier score, negative differences favor R4.

![Five small-multiple interval plots for the paired visitor bootstrap](../assets/results/bootstrap-uncertainty.svg)

The evidence is strongest for Lift@1% and log loss. The AP point estimate and
most replicates favor R4, but its interval includes zero; this project therefore
does not claim definitive AP superiority. Brier and weekly-min Lift also retain
material uncertainty.

### Predefined validation slices

The minimum support for a strong slice statement was 30 positive examples.
Six slices met that rule:

| Slice | Rows | Positives | R4 AP | Logistic AP | R4 Lift | Logistic Lift |
|---|---:|---:|---:|---:|---:|---:|
| No prior purchase | 201,025 | 286 | 0.036400 | 0.033201 | 26.202 | 22.359 |
| Prior purchase | 4,087 | 117 | 0.133045 | 0.096226 | 10.822 | 6.660 |
| Desktop | 136,183 | 390 | 0.065158 | 0.048583 | 23.553 | 19.713 |
| Exactly 1 session | 176,089 | 194 | 0.021117 | 0.016209 | 25.227 | 21.108 |
| 2–3 sessions | 24,801 | 138 | 0.066540 | 0.038857 | 14.386 | 12.228 |
| 4+ sessions | 4,222 | 71 | 0.166532 | 0.147472 | 16.185 | 12.138 |

These are descriptive comparisons, not separate significance tests. Three
predeclared device slices do not support a winner:

| Slice | Rows | Positives | Limitation |
|---|---:|---:|---|
| Mobile | 60,996 | 13 | Insufficient support; AP and Lift give different directions |
| Tablet | 7,933 | 0 | Ranking and recall metrics are undefined |
| Unknown/other | 0 | 0 | Empty slice retained explicitly |

The supported slices do not show that the pooled result comes from only one
predeclared group. They do not establish performance for unsupported devices.

## What the evidence supports

| Claim | Status | Reason |
|---|---|---|
| R4 was the approved validation winner | Supported | Pre-test selection ledger and validation scorecards |
| The locked test retained useful ranking concentration | Supported | AP 0.053201 and Lift@1% 29.198 |
| The R4 advantage was present across four earlier folds | Supported with scope | All fold aggregates favored R4; weeks were mixed |
| Pooled R4 results were stable across five seeds | Supported with scope | Low pooled CV; worst-week Lift was less stable |
| R4 is definitively better on every metric | Not supported | Several bootstrap intervals include zero |
| Results generalize to all device categories | Not supported | Mobile, tablet, and unknown/other lack support |
| The model improves campaign ROI | Not evaluated | No randomized treatment or cost/revenue data |
| These are live post-deployment metrics | Not evaluated | No mature production labels are available |

## Reuse contract for later Phase 5 documents

Architecture, model-card, README, interview, and resume materials must source
numbers from [`results_manifest.json`](../../reports/phase5/results_manifest.json).
They may shorten the presentation, but they must preserve these facts:

- the model is propensity, not uplift;
- selection occurred on validation before one-time test access;
- final-test AP, Lift@1%, and weekly-min Lift were lower than validation;
- AP, Brier, and weekly-min bootstrap intervals included zero;
- temporal and seed audits had downside as well as favorable pooled results;
- unsupported device slices remain visible;
- offline evidence is not a production deployment or campaign-impact claim.

The manifest records full-precision values, source paths, and source SHA-256
hashes. Tables in this document use presentation rounding only.

## Evidence and reporting references

- [Phase 5 evidence map](../phases/phase-5-evidence-map.md)
- [Phase 3 closeout](../phases/phase-3-closeout.md)
- [Phase 3A closeout](../phases/phase-3a-closeout.md)
- [scikit-learn precision-recall documentation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html)
- [Model Cards for Model Reporting](https://research.google/pubs/model-cards-for-model-reporting/)
- [Google developer documentation style guide](https://developers.google.com/style/highlights)
- [W3C guidance for complex images](https://www.w3.org/WAI/tutorials/images/complex/)
- [IBM Carbon chart anatomy](https://www.carbondesignsystem.com/building-blocks/data-visualization/chart-anatomy/)

The writing uses descriptive sentence-case headings, split-specific metric
labels, and explicit claim boundaries. Figures include SVG titles and long
descriptions, direct value labels, text equivalents, and non-color status cues.
