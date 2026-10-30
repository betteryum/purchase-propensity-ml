from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass


DEFAULT_REPOSITORY = "betteryum/purchase-propensity-ml"
DEFAULT_MILESTONE = "Phase 3 — Python Modeling & Controlled Experiments"


@dataclass(frozen=True)
class IssueSpec:
    title: str
    body: str


def run_gh(*arguments: str) -> str:
    completed = subprocess.run(
        ["gh", *arguments],
        check=True,
        text=True,
        capture_output=True,
    )
    return completed.stdout


def task_body(
    goal: str,
    why: str,
    deliverables: list[str],
    acceptance: list[str],
    dependencies: str,
) -> str:
    deliverable_text = "\n".join(f"- `{item}`" for item in deliverables)
    acceptance_text = "\n".join(f"- [ ] {item}" for item in acceptance)
    return f"""## Goal

{goal}

## Why

{why}

## Fixed experiment contract

- Point-in-time-correct `modeling_v1` dataset.
- Existing temporal train/validation/test boundaries.
- Test remains locked until Issue #26.
- Report pooled and per-cutoff results.
- Compare candidates with the shared probability and within-cutoff Top-K evaluator.

## Dependencies

{dependencies}

## Deliverables

{deliverable_text}

## Acceptance criteria

{acceptance_text}
"""


UPDATED_ISSUES = {
    20: IssueSpec(
        "Build unified probability and within-cutoff Top-K evaluation",
        task_body(
            "Replace model-specific evaluation code with one tested module and "
            "implement Precision@K, Recall@K, and Lift@K for weekly marketing lists.",
            "The outcome is rare and the operational action is a capacity-limited "
            "weekly list. Accuracy at 0.5 cannot answer that business question.",
            [
                "src/purchase_propensity/evaluation/classification.py",
                "src/purchase_propensity/evaluation/ranking.py",
                "src/purchase_propensity/evaluation/evaluate_saved_models.py",
                "tests/test_evaluation.py",
                "docs/phases/phase-3-evaluation-metrics.md",
            ],
            [
                "Dummy, Logistic, and LightGBM are scored on identical validation rows without refitting.",
                "AP, ROC AUC, log loss, Brier score, and per-cutoff metrics are generated.",
                "Top 0.1%, 0.5%, 1%, 5%, and 10% are ranked independently within each cutoff.",
                "Deterministic and tie-aware expected Top-K metrics are both reported.",
                "An all-tied Dummy model has expected Lift@K equal to 1.",
                "JSON plus summary and weekly CSV scorecards are written.",
                "All tests pass and test data is never loaded.",
            ],
            "Saved validation artifacts from Issues #17–#19.",
        ),
    ),
    21: IssueSpec(
        "Configure MLflow experiment tracking and run registry",
        task_body(
            "Log every controlled experiment with parameters, data-contract version, "
            "metrics, artifacts, commit SHA, and test-access flag.",
            "A result is useful in an industrial project only when it can be traced "
            "back to the exact data, code, model configuration, and decision.",
            [
                "src/purchase_propensity/tracking/mlflow_utils.py",
                "docs/phases/phase-3-mlflow.md",
                "mlruns/ (local and gitignored)",
            ],
            [
                "Local MLflow tracking starts with one documented command.",
                "Existing baselines are registered without retraining when possible.",
                "Each run records pooled and weekly Top-K metrics.",
                "Model, scorecard, feature contract, and diagnostics are logged as artifacts.",
                "The test_accessed tag is false for every Phase 3 selection run.",
            ],
            "Issue #20.",
        ),
    ),
    22: IssueSpec(
        "Run feature-quality and feature-group ablations",
        task_body(
            "Measure which behavioral, recency, prior-purchase, device, geography, and "
            "traffic groups add stable validation value.",
            "Coefficient and importance rankings exposed rare categorical levels, a "
            "zero-variance device-diversity field, and a dominant time-on-site field. "
            "These require controlled tests rather than interpretation by magnitude alone.",
            [
                "configs/feature_groups.yaml",
                "reports/metrics/feature_ablation_scorecard.csv",
                "docs/experiments/feature-group-ablation.md",
            ],
            [
                "Zero-variance features are profiled and excluded by contract.",
                "Rare category support and positive counts are audited.",
                "Time-on-site is tested with and without the feature.",
                "Each ablation changes one named feature group and keeps the protocol fixed.",
                "Pooled and per-cutoff AP and Lift@1% are reported.",
            ],
            "Issues #20 and #21.",
        ),
    ),
    23: IssueSpec(
        "Run observation-window experiments",
        task_body(
            "Compare approved historical windows while keeping the target horizon and "
            "temporal validation protocol fixed.",
            "Recency can matter strongly for purchase propensity, but a window should be "
            "selected from controlled evidence rather than intuition.",
            [
                "reports/metrics/window_ablation_scorecard.csv",
                "docs/experiments/observation-window-ablation.md",
            ],
            [
                "Candidate windows and hypotheses are declared before scoring.",
                "Only observation-window features change.",
                "AP, Lift@1%, Recall@1%, runtime, and weekly stability are compared.",
                "The selected window is documented with limitations.",
            ],
            "Issues #20–#22 and any required versioned SQL snapshots.",
        ),
    ),
    24: IssueSpec(
        "Evaluate probability calibration for shortlisted models",
        task_body(
            "Measure calibration and determine whether post-hoc calibration is useful "
            "for the shortlisted classification models.",
            "Ranking quality and probability accuracy are different. Calibration is "
            "valuable only if the score will be interpreted as purchase probability or "
            "used in expected-value calculations.",
            [
                "reports/metrics/calibration_scorecard.csv",
                "reports/figures/calibration_curves.png",
                "docs/experiments/probability-calibration.md",
            ],
            [
                "Reliability curves, Brier score, and log loss are reported.",
                "Calibration is fitted without using test data.",
                "Ranking metrics before and after calibration are checked.",
                "A decision to calibrate or not calibrate is documented.",
            ],
            "Completed candidate-model and validation experiments.",
        ),
    ),
    25: IssueSpec(
        "Select final model from the validation scorecard",
        task_body(
            "Choose the production candidate using the predeclared validation scorecard "
            "and document the trade-offs.",
            "The project must show disciplined model selection, not retrospective metric "
            "shopping or a preference for the most complicated model.",
            [
                "docs/decisions/final-model-selection.md",
                "reports/metrics/final_validation_scorecard.csv",
            ],
            [
                "All finalists use the same data and evaluation protocol.",
                "AP and expected Lift@1% are primary; weekly stability is explicit.",
                "Calibration, runtime, explainability, and complexity are considered.",
                "The winning model and rejected alternatives are justified.",
                "Test remains unopened.",
            ],
            "Issues #20–#24 plus all candidate-model issues.",
        ),
    ),
    26: IssueSpec(
        "Run one-time locked final test evaluation",
        task_body(
            "Evaluate the frozen final pipeline once on the untouched temporal test set.",
            "Repeated test access converts the test set into another validation set and "
            "invalidates the generalization claim.",
            [
                "reports/metrics/final_test_scorecard.json",
                "reports/metrics/final_test_weekly_topk.csv",
                "docs/phases/phase-3-closeout.md",
            ],
            [
                "The selected pipeline and decision document are committed first.",
                "The test snapshot checksum is recorded.",
                "No fitting or threshold tuning occurs on test.",
                "Pooled and per-cutoff probability and Top-K metrics are reported.",
                "The difference between validation and test is interpreted.",
                "Phase 3 is closed after results and limitations are documented.",
            ],
            "Issue #25 is complete and the model is frozen.",
        ),
    ),
}


NEW_ISSUES = [
    IssueSpec(
        "Train regularized LightGBM candidate",
        task_body(
            "Test whether an explicitly regularized and early-stopped LightGBM improves "
            "on the rejected default configuration.",
            "The default run underperformed Logistic Regression; that rejects one setup, "
            "not the boosted-tree family.",
            [
                "src/purchase_propensity/models/train_lightgbm_regularized.py",
                "configs/models/lightgbm_regularized.yaml",
                "docs/experiments/lightgbm-regularized.md",
            ],
            [
                "A small predeclared search space controls leaves, depth, learning rate, sampling, and regularization.",
                "Early stopping uses validation and test remains locked.",
                "AP, expected Lift@1%, weekly stability, calibration, and runtime are recorded.",
                "The default LightGBM result remains visible as a baseline.",
            ],
            "Issues #20 and #21.",
        ),
    ),
    IssueSpec(
        "Train CatBoost native-categorical candidate",
        task_body(
            "Train a CatBoost classifier using native categorical features and compare it "
            "with the sparse Logistic and one-hot LightGBM baselines.",
            "The data contains categorical fields with rare levels. Native ordered target "
            "statistics provide a materially different, leakage-controlled representation.",
            [
                "src/purchase_propensity/models/train_catboost.py",
                "configs/models/catboost.yaml",
                "docs/experiments/catboost-native-categorical.md",
            ],
            [
                "Categorical handling is fit on train only.",
                "Class weights are not introduced without a separate controlled experiment.",
                "Early stopping and deterministic seeds are configured.",
                "AP, expected Lift@1%, weekly stability, calibration, and runtime are recorded.",
            ],
            "Issues #20 and #21; categorical audits from Issue #22.",
        ),
    ),
    IssueSpec(
        "Train cutoff-group ranking candidate",
        task_body(
            "Train a learning-to-rank candidate with each cutoff date as a ranking group.",
            "The product action is to choose the top users each week, so a ranking loss may "
            "align more directly with the operational objective than binary log loss.",
            [
                "src/purchase_propensity/models/train_ranker.py",
                "configs/models/ranker.yaml",
                "docs/experiments/cutoff-group-ranking.md",
            ],
            [
                "Ranking groups are cutoff dates and never cross temporal boundaries.",
                "The candidate is evaluated with the same Precision/Recall/Lift@K protocol.",
                "Probability calibration is not claimed for raw ranking scores.",
                "Weekly stability and runtime are compared with classifiers.",
            ],
            "Issues #20 and #21.",
        ),
    ),
    IssueSpec(
        "Train GPU tabular deep-learning challenger (stretch)",
        task_body(
            "Run one bounded GPU tabular deep-learning experiment after strong classical "
            "baselines are established.",
            "This tests whether additional representation capacity adds measurable value; "
            "it is not required to win and should not displace better simpler models.",
            [
                "src/purchase_propensity/models/train_tabular_deep.py",
                "configs/models/tabular_deep.yaml",
                "docs/experiments/gpu-tabular-challenger.md",
            ],
            [
                "Architecture and compute budget are declared before training.",
                "Seeds, environment, hardware, and runtime are recorded.",
                "The same validation and Top-K scorecard is used.",
                "Complexity is justified only if improvement is stable and material.",
            ],
            "Issues #20 and #21; strong Logistic, LightGBM, and CatBoost comparisons.",
        ),
    ),
]


MILESTONE_DESCRIPTION = """Build a reproducible Python modeling system and run controlled experiments under one temporal, leakage-safe protocol.

Definition of Done:
- Dummy and Logistic baselines are reproducible.
- Default LightGBM result is retained as a rejected baseline.
- Shared AP, ROC AUC, log loss, Brier, Precision@K, Recall@K, and Lift@K evaluation is tested.
- Metrics are reported pooled and by cutoff; ranking occurs within cutoff.
- Experiments are tracked with data version, parameters, artifacts, and commit SHA.
- Feature quality, feature groups, and observation windows are audited through controlled ablations.
- Regularized LightGBM and CatBoost candidates run; a cutoff-group ranker is evaluated.
- GPU tabular deep learning is an optional stretch challenger.
- Final selection uses validation only and documents quality, stability, calibration, runtime, and complexity.
- The locked test set is evaluated exactly once after the model is frozen.
"""


def update_milestone(repository: str, milestone_title: str) -> None:
    owner, name = repository.split("/", maxsplit=1)
    milestones = json.loads(
        run_gh(
            "api",
            f"repos/{owner}/{name}/milestones?state=open&per_page=100",
        )
    )
    milestone = next(
        (item for item in milestones if item["title"] == milestone_title), None
    )
    if milestone is None:
        raise RuntimeError(f"Open milestone not found: {milestone_title}")
    run_gh(
        "api",
        "--method",
        "PATCH",
        f"repos/{owner}/{name}/milestones/{milestone['number']}",
        "-f",
        f"description={MILESTONE_DESCRIPTION}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Update Phase 3 milestone and issues to the current experiment plan."
    )
    parser.add_argument("--repo", default=DEFAULT_REPOSITORY)
    parser.add_argument("--milestone", default=DEFAULT_MILESTONE)
    args = parser.parse_args()

    run_gh("auth", "status")
    for number, issue in UPDATED_ISSUES.items():
        print(f"Updating issue #{number}: {issue.title}")
        run_gh(
            "issue",
            "edit",
            str(number),
            "--repo",
            args.repo,
            "--title",
            issue.title,
            "--body",
            issue.body,
            "--milestone",
            args.milestone,
        )

    existing = json.loads(
        run_gh(
            "issue",
            "list",
            "--repo",
            args.repo,
            "--state",
            "all",
            "--limit",
            "200",
            "--json",
            "title,number,state",
        )
    )
    by_title = {item["title"]: item for item in existing}
    for issue in NEW_ISSUES:
        if issue.title in by_title:
            print(
                f"Updating existing issue #{by_title[issue.title]['number']}: "
                f"{issue.title}"
            )
            run_gh(
                "issue",
                "edit",
                str(by_title[issue.title]["number"]),
                "--repo",
                args.repo,
                "--body",
                issue.body,
                "--milestone",
                args.milestone,
            )
            continue
        print(f"Creating issue: {issue.title}")
        run_gh(
            "issue",
            "create",
            "--repo",
            args.repo,
            "--title",
            issue.title,
            "--body",
            issue.body,
            "--milestone",
            args.milestone,
        )

    print(f"Updating milestone description: {args.milestone}")
    update_milestone(args.repo, args.milestone)
    print("Phase 3 GitHub plan is up to date.")


if __name__ == "__main__":
    main()
