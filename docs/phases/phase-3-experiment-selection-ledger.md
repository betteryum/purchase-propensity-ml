# Phase 3 Experiment-Selection Ledger

## Purpose

This ledger records the sequence of Phase 3 and Phase 3A experiments, the
hypothesis behind each experiment, the primary factor that changed, the observed
result, and the resulting decision.

Its purpose is to distinguish controlled model development from trying
unbounded alternatives until one produces a favorable validation score.

## Governance Boundary

Phase 3 used the fixed temporal validation period for model development and
selection. This was an iterative development process, not a claim that every
model-family experiment was preregistered at the beginning of the project.

The following controls preserve the credibility of the final estimate:

1. All candidate models used the same temporal data contract.
2. Test remained inaccessible during model development.
3. Each controlled issue documented its candidate set and acceptance rules
   before execution.
4. Final shortlist guardrails were frozen before test access.
5. Exactly one selected model entered the locked test.
6. The test result was retained regardless of performance.
7. Phase 3A did not reopen model selection.
8. Unfavorable, null, unstable, and unsupported results were retained.

## Phase 3 Model-Development Ledger

| Order | Issue or study | Hypothesis | Primary factor changed | Main result | Decision | Test accessed |
|---:|---|---|---|---|---|---|
| 1 | #17 Dummy prior | A no-information model is required to define the random-ranking baseline. | Replaced learned ranking with a constant training-prevalence probability. | Validation AP was 0.001965, ROC AUC was 0.500, and Lift@1% was 1.000. | Retain as the minimum baseline. | No |
| 2 | #18 Logistic Regression | Historical activity and context should provide useful linear ranking signal. | Added the fixed preprocessing pipeline and regularized Logistic Regression. | Validation AP was 0.047894 and Lift@1% was 25.287. | Retain as the primary interpretable benchmark. | No |
| 3 | #19 Default LightGBM | A nonlinear tree model may improve on the linear benchmark without extensive tuning. | Replaced Logistic with a default 100-tree LightGBM while preserving the input contract. | Validation AP was 0.034298 and Lift@1% was 24.544, both below Logistic. | Do not promote the default tree model. | No |
| 4 | #22 Feature-quality audit | Zero-variance, measurement-quality, rare-category, and feature-group problems may affect model reliability. | Audited feature quality and changed one feature group or preprocessing rule at a time using Logistic. | `distinct_device_categories_30d` was constant; rare grouping was approximately neutral; recency, purchase history, geography, and engagement contained useful signal; removing acquisition slightly increased Logistic AP. | Remove the zero-variance feature, retain rare grouping, and use ablations as explanatory evidence rather than selecting a new final model. | No |
| 5 | #50 Regularized LightGBM | The default LightGBM result may reflect overfitting rather than an unsuitable model family. | Compared six bounded LightGBM variants covering early stopping, leaf constraints, L1/L2 regularization, stochastic regularization, and class weighting. | R4 achieved AP 0.063404, Lift@1% 29.998, weekly-min Lift 24.724, and log loss 0.010212. Weighted sensitivity degraded probability quality. | Shortlist R2 and R4; promote R4 as the leading candidate. | No |
| 6 | #51 CatBoost | Native categorical handling may outperform one-hot encoded LightGBM. | Replaced LightGBM preprocessing with native CatBoost categorical treatment across three bounded variants. | Best CatBoost C2 achieved AP 0.059287 and Lift@1% 27.519, below R4. | Do not promote CatBoost. | No |
| 7 | #52 Learning-to-rank | Optimizing ranking within cutoff groups may better match the Top-K marketing objective. | Replaced binary probability loss with cutoff-group ranking objectives. | LambdaRank achieved AP 0.063596 but Lift@1% 26.279 and weekly-min Lift 20.424, both materially below R4. RankXENDCG failed to learn a useful ranking. | Do not promote a ranking candidate. | No |
| 8 | #53 FT-Transformer | A modern tabular neural network may capture interactions missed by boosted trees. | Replaced boosted trees with one preregistered FT-Transformer GPU challenger. | Seed 42 achieved AP 0.055083 and Lift@1% 27.023, below R4. | Complete the preregistered run but do not promote it. | No |
| 9 | #54 Bounded deep-learning sensitivity | One FT seed is insufficient to reject the model family; architecture size or initialization may explain the result. | Added two FT seeds, one smaller regularized FT variant, and one ResNet screening run under a fixed run budget. | Reference FT three-seed mean AP was 0.056360 and mean Lift@1% was 27.849. Small FT and ResNet screening did not improve on R4. No FT seed exceeded R4 AP. | Stop the bounded GPU study and retain R4. | No |
| 10 | #23 Observation-window study | A symmetric observation window may be more stable or more predictive than mixed 7-day and 30-day features. | Rebuilt symmetric 7-day, 14-day, and 30-day feature representations while keeping the label and model family fixed. | The 30-day model achieved AP 0.062940 and Lift@1% 30.494. Mixed R4 retained slightly higher AP and stronger weekly-min Lift. Shorter windows had incomplete history coverage and weaker performance. | Retain the mixed 7-day and 30-day representation. | No |
| 11 | #24 Probability calibration | Sigmoid or isotonic calibration may improve probability quality without materially harming ranking. | Applied two calibration methods to shortlisted R2 and R4 predictions using authorized calibration cutoffs. | R4 sigmoid log loss was 0.010262 versus raw 0.010212. Isotonic also worsened probability quality and reduced AP. | Retain raw R4 probabilities. | No |
| 12 | #25 Final validation selection | A mechanical guardrail rule can select one final model without subjective test-driven choice. | Restricted final eligibility to previously shortlisted R2 and R4 and applied frozen AP, Lift, weekly stability, log-loss, and Brier rules. | R2 failed the minimum Lift guardrail. R4 passed every guardrail with AP 0.063404 and Lift@1% 29.998. | Freeze R4 seed 42, 168 trees, mixed windows, and raw probabilities. | No |
| 13 | #26 Locked final test | The exact frozen R4 artifact should be evaluated once on a later untouched temporal period. | Changed only the evaluation split; no fit, refit, calibration, threshold selection, or feature change was allowed. | Final-test AP was 0.053201, Lift@1% was 29.198, and weekly-min Lift was 20.146. AP declined 16.09% from validation while Lift@1% declined 2.67%. | Accept the result, mark test consumed, and prohibit post-test tuning. | Yes — once |

## Phase 3A Post-Selection Audit Ledger

Phase 3A evaluated the credibility of the frozen model. None of these studies
was eligible to replace R4, change seed 42, or modify the locked test estimate.

| Order | Issue or study | Hypothesis | Primary factor changed | Main result | Decision | Test accessed |
|---:|---|---|---|---|---|---|
| 14 | #56 Purged rolling-origin backtest | R4's advantage may be unique to the final validation period. | Moved training and evaluation through four earlier temporal origins while keeping models fixed and purging label overlap. | R4 exceeded Logistic on AP, Lift@1%, weekly-min Lift, log loss, and Brier in all four folds. R4 Lift was higher in 13 of 16 individual weeks. | Temporal evidence supports the existing selection; do not change the model. | No |
| 15 | #57 Five-seed stability | R4's result may depend on one favorable stochastic training seed. | Changed only `random_state` across five predeclared seeds. | AP CV was 1.56% and Lift@1% CV was 1.41%. Weekly-min Lift CV was 7.13%, showing greater downside sensitivity. | Treat pooled performance as seed-stable, retain seed 42, and monitor weekly downside. | No |
| 16 | #58 Paired visitor-cluster bootstrap | Row-level metrics may understate uncertainty because visitors repeat across cutoffs. | Resampled complete visitor clusters 2,000 times using identical samples for R4 and Logistic. | Lift@1% and log-loss intervals favored R4. AP and Brier mostly favored R4, but their intervals included zero. Weekly-min Lift remained uncertain. | Strengthen the Lift and log-loss evidence without claiming definitive AP or worst-week superiority. | No |
| 17 | #59 Predefined validation slices | Pooled performance may conceal that R4 works only for a narrow visitor group. | Evaluated frozen predictions across purchase-history, device, and activity slices. | R4 exceeded Logistic across all reported metrics in six supported slices. Mobile had only 13 positives; tablet had zero positives; unknown/other was empty. | Retain the pooled decision, disclose low-support slices, and require support-aware monitoring. | No |

## Decision Trace

The model-development path can be summarized as follows:

| Stage | Decision |
|---|---|
| Establish baselines | Dummy defined random performance; Logistic became the interpretable benchmark |
| Test a default nonlinear model | Default LightGBM failed to beat Logistic |
| Investigate why | Feature audit and bounded regularization showed that controlled LightGBM could outperform the default |
| Challenge the leading model | CatBoost, learning-to-rank, FT-Transformer, ResNet, alternate windows, and calibration did not satisfy promotion criteria |
| Select one model | Frozen validation guardrails selected R4 |
| Confirm once | The exact R4 artifact was evaluated once on the locked temporal test |
| Audit robustness | Rolling time, seed, cluster bootstrap, and slice studies strengthened and qualified the evidence without changing the winner |

## What Was Not Done

The project deliberately did not:

- continue adding model families after the bounded challenger set;
- select the best-performing random seed;
- tune parameters against the final test;
- score all rejected candidates on the final test;
- remove unfavorable weeks, empty slices, or null results;
- adopt calibration merely because calibrated models appeared more sophisticated;
- claim causal marketing impact from a propensity model;
- claim that validation exploration was fully preregistered from the beginning.

## Interpretation for Interviews

The correct project narrative is not that R4 won every metric in every
experiment.

The defensible narrative is:

1. Logistic established a strong and interpretable benchmark.
2. A default nonlinear model was not automatically better.
3. A bounded regularization study produced a credible LightGBM candidate.
4. Multiple model families challenged that candidate under the same temporal
   validation contract.
5. A frozen guardrail rule selected R4 before test access.
6. One later temporal test provided the final estimate.
7. Post-selection audits quantified where the evidence was strong and where it
   remained uncertain.
8. The remaining uncertainty directly informs Phase 4 monitoring.

## Related Documents

- [Phase 3 closeout](phase-3-closeout.md)
- [Phase 3A closeout](phase-3a-closeout.md)
- [Final-model selection](phase-3-final-model-selection.md)
- [Locked final test](phase-3-locked-final-test.md)
- [Regularized LightGBM](phase-3-regularized-lightgbm.md)
- [Deep-learning sensitivity](phase-3-deep-sensitivity.md)
