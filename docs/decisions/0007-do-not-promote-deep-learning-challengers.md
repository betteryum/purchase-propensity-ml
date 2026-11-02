# ADR 0007: Do Not Promote the Tested Deep-Learning Challengers

- **Status:** Accepted
- **Phase:** Phase 3
- **Issue:** #54
- **Decision date:** 2026-11-02

## Context

The first FT-Transformer challenger in Issue #53 achieved validation AP
0.055083 and Lift@1% 27.023. It beat the Logistic Regression benchmark but did
not displace regularized LightGBM R4, which achieved AP 0.063404 and Lift@1%
29.998. Because Issue #53 used one architecture configuration and one random
seed, it was insufficient for a stable model-family conclusion.

Issue #54 preregistered a bounded sensitivity study. It added two seeds for the
unchanged FT configuration, one smaller regularized FT screening run, and one
RTDL ResNet screening run. At most one screening challenger could receive two
additional seeds, and only after passing an explicit AP, Lift@1%, and weekly
stability gate.

## Evidence

The reference FT results across seeds 42, 628, and 2026 were:

| Seed | AP | Lift@1% | Weekly minimum Lift@1% |
|---:|---:|---:|---:|
| 42 | 0.055083 | 27.023 | 24.724 |
| 628 | 0.056706 | 29.006 | 24.724 |
| 2026 | 0.057290 | 27.519 | 21.499 |

Their aggregate results were AP 0.056360 ± 0.001143, Lift@1% 27.849 ± 1.032,
and weekly-minimum Lift@1% 23.649 ± 1.862, where variation is the sample
standard deviation across three seeds. Zero of three seeds exceeded R4 AP.

The smaller regularized FT achieved AP 0.051231, Lift@1% 27.271, and
weekly-minimum Lift@1% 23.649. The ResNet achieved AP 0.030165, Lift@1% 23.304,
and weekly-minimum Lift@1% 19.349. Neither passed the preregistered follow-up
gate.

All evidence bundles passed local integrity and metric recomputation checks.
Runs were registered in MLflow with clean Git provenance, and test data was not
accessed.

## Decision

Do not promote the reference FT-Transformer, smaller regularized FT, or RTDL
ResNet to the final-model shortlist. Do not run the conditional two-seed
follow-up because no screening challenger passed its gate.

Retain LightGBM R4 as the leading business-oriented candidate pending the
remaining observation-window and calibration experiments. Retain the ranking
candidate as separate evidence: it has competitive pooled AP but weaker
Lift@1% and weekly stability, so it does not replace R4 at this stage.

Proceed to Issue #23. Keep the test split locked until Issue #26.

## Consequences

- The GPU experiment budget stops after four new Issue #54 runs rather than the
  maximum six.
- The project records a successful negative experiment instead of selecting the
  best random seed post hoc.
- Final model selection will compare validation evidence across model families,
  business metrics, stability, calibration, and engineering cost.
- The conclusion is specific to the current dataset, features, temporal
  protocol, and bounded compute budget; it is not a universal rejection of deep
  learning for tabular data.
