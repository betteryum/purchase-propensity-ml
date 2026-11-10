# Purchase propensity ML — interview explanation

Use this answer for prompts such as “Tell me about a machine-learning project
you built” or “Walk me through the purchase-propensity project.” The time labels
are practice guides, not words to read aloud.

## Three-minute version

### 0:00–0:30 — Decision and prediction contract

One project I’m proud of is an end-to-end purchase-propensity system for
capacity-limited marketing. The decision was: each week, which eligible website
visitors should receive one of a limited number of outreach slots? I defined the
model to rank one visitor at one weekly cutoff by the probability of purchasing
in the next 14 days. It is a propensity model, so it predicts who is likely to
purchase; it does not estimate whether marketing causes the purchase.

### 0:30–1:05 — Data design

The hardest part was defining the problem without leakage. The public baseline
was session-level and descriptive, which did not match a forward-looking weekly
decision. I reframed it around visitor-cutoff observations and built a
2.84-million-row point-in-time dataset with mixed 7-day and 30-day behavioral
history. Features excluded the day immediately before each cutoff, and I used
chronological train, validation, purge, and test periods so future outcomes
could not leak backward.

### 1:05–1:45 — Model selection and frozen result

I compared logistic regression, LightGBM, CatBoost, a learning-to-rank model,
and neural tabular models under the same temporal protocol. Average precision
was the primary selection metric because purchases were rare, while
within-week Lift at the top 1% represented the marketing capacity decision. I
selected a regularized LightGBM on validation before opening the one-time locked
test. On that test, the top 1% captured 161 of 551 future purchasers. Their
purchase rate was 6.21%, compared with 0.213% overall, which is 29.20 times the
within-cutoff concentration of random selection.

### 1:45–2:15 — Robustness and uncertainty

I did not stop at the headline metric. I audited the frozen choice with
rolling-origin backtests, five training seeds, 2,000 visitor-cluster bootstrap
samples, and predefined validation slices. The evidence was mixed: two of 16
rolling weeks were worse than logistic regression, several bootstrap intervals
included zero, and some device slices had too few positives for strong
conclusions. Validation-to-test average precision also declined by 16.09%.
Those findings stayed in the final documentation rather than being hidden.

### 2:15–2:50 — Engineering delivery

I then converted the frozen model into a production-style batch pipeline. It
uses configuration-driven training, one artifact containing preprocessing and
the classifier, deterministic batch ranking, versioned BigQuery output, and
lineage through Git commits, MLflow runs, hashes, batch IDs, and receipts. I
added feature-logic unit tests, a synthetic train-to-score integration test, a
shared local and GitHub Actions quality gate, pre-label monitoring, and clean
Python-wheel reproduction.

### 2:50–3:00 — Accurate conclusion and handoff

The project demonstrates how I connect business framing, leakage-safe data,
statistical evaluation, uncertainty, and software delivery. I describe it as a
tested production-style pipeline, not a live company production system, and I
would be happy to go deeper on either the modeling decisions or the engineering
controls.

## 60-second version

I built an end-to-end purchase-propensity project for a capacity-limited weekly
marketing decision: rank eligible visitors by whether they will purchase in the
next 14 days. I replaced a session-level descriptive baseline with a
2.84-million-row, point-in-time visitor-cutoff dataset using mixed 7-day and
30-day history, an availability gap, chronological splits, and purge periods.

I compared several interpretable, tree-based, ranking, and neural models under
one temporal protocol and froze a regularized LightGBM using validation only.
On the one-time locked test, its top 1% captured 161 of 551 purchasers, or
29.20-times Lift relative to random selection within each week. I also retained
the weaker evidence: test average precision declined from validation, two of 16
rolling weeks underperformed logistic regression, and some slices lacked
support.

Finally, I packaged the model and preprocessing together and built
deterministic batch scoring, versioned BigQuery output, tests, CI, pre-label
monitoring, and clean-environment reproduction. It is a propensity model and a
production-style portfolio pipeline, not an uplift model or a continuously
operated production service.

## Role-specific emphasis

| Interview target | Spend more time on | Shorten |
| --- | --- | --- |
| Data scientist | prediction contract, temporal validation, AP versus Lift@1%, robustness, and uncertainty | package installation details |
| Product data scientist | capacity decision, top-1% interpretation, measurement boundary, and why propensity is not uplift | model-family list |
| ML engineer | unified artifact, deterministic ranking, lineage, tests, CI, monitoring, and clean-wheel reproduction | individual validation metrics |

Do not change the facts when tailoring. Change which evidence receives more
time and connect the final handoff sentence to the role’s priorities.

## Follow-up handoff lines

Choose one rather than listing every option:

- “I can go deeper on how I prevented temporal leakage and consumed the locked
  test only once.”
- “I can explain why average precision selected the model while Lift@1% mapped
  to the operational capacity decision.”
- “I can walk through how the unified artifact and lineage fields keep training
  and batch scoring consistent.”
- “I can discuss the unfavorable robustness findings and what additional
  production data would be needed.”

Detailed answers belong in the technical interview question bank prepared in
Issue #45.

## Claim boundaries to preserve while speaking

- Say **29.20-times Lift@1%**, not “29.20-times more purchases.”
- Say the top 1% **captured 161 of 551 purchasers**, not “achieved 29.22%
  accuracy.”
- Say **propensity**, not uplift, treatment effect, or causal targeting.
- Say **production-style batch pipeline**, not fully production deployed.
- Say monitoring currently covers pre-label quality, drift, selection, and
  lineage; post-label AP, Lift, log loss, Brier, campaign incrementality, and
  ROI remain unavailable.
- Do not imply that the locked test was rerun or used to change the model.

## Practice checklist

- Practice from the six-part structure, not by memorizing every sentence.
- Target a calm pace of roughly 130–150 spoken words per minute.
- Record at least three attempts and check duration, filler words, and whether
  the main decision is clear within the first 30 seconds.
- Keep the headline result to one capacity interpretation before discussing
  limitations.
- Replace one emphasis sentence for the job description, while preserving all
  numbers and boundaries.
- Stop after the handoff instead of answering unasked technical questions.

## Evidence trail

- [Recruiter-facing project summary](recruiter-summary.md)
- [Resume bullet bank](resume-bullets.md)
- [Results and uncertainty](results-and-uncertainty.md)
- [Architecture and evidence flow](architecture.md)
- [Model card](model-card.md)
- [Limitations and ethical considerations](limitations-and-ethics.md)

## Interview guidance used

- [MIT interview primer](https://capd.mit.edu/resources/interview-primer/)
- [Harvard interviewing guidance](https://careerservices.fas.harvard.edu/resources/interviewing/)
- [MIT STAR interview guidance](https://capd.mit.edu/resources/the-star-method-for-behavioral-interviews/)
- [MIT: showing data-science skills in a job search](https://capd.mit.edu/blog/2021/06/17/7-skills-you-need-to-succeed-in-data-science-and-how-to-show-them-off-in-a-job-search/)
- [UW–Madison recruiting expectations](https://careers.wisc.edu/recruiting-activity-expectations/)
