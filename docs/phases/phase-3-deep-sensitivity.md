# Phase 3: Bounded Deep-Learning Sensitivity Study

## 1. Why this study exists

Issue #53 established one reproducible FT-Transformer result, not a universal
claim about deep learning. Its validation AP was 0.055083, below LightGBM R4's
0.063404. A single seed can be affected by weight initialization, minibatch
ordering, and the early-stopping path. The next question is therefore stability,
not unrestricted tuning.

This study separates three hypotheses:

1. **Randomness:** does the unchanged FT configuration give materially different
   results under seeds 628 and 2026?
2. **Capacity and regularization:** is the reference FT too large for 3,635
   training positives, so that a smaller and more strongly regularized variant
   generalizes better?
3. **Architecture family:** if an RTDL ResNet also trails boosted trees, is the
   limitation broader than self-attention?

The experiment budget is fixed before viewing results: four screening runs and,
conditionally, two follow-up seeds for at most one challenger.

## 2. How prior results shaped the design

The strongest models so far tell a coherent story:

- Logistic Regression is a strong linear benchmark (AP 0.047894).
- Default LightGBM underperformed it, but constrained and regularized LightGBM
  improved to AP 0.063404. This shows that model capacity control matters.
- CatBoost improved on Logistic but did not displace R4.
- LambdaRank produced competitive pooled AP but weaker Lift@1% and weekly
  stability; optimizing a ranking loss does not automatically optimize the
  marketing operating point.
- The seed-42 FT model improved on Logistic but remained below R4.

The regularized FT variant therefore changes one interpretable concept: capacity
and regularization. It is not an arbitrary hyperparameter grid. The ResNet is a
family-level check using another strong baseline from the same RTDL research
line. It receives the same raw feature contract and temporal protocol.

## 3. What remains fixed

- Modeling table and contract version
- 18 numeric and 6 categorical predictors
- Training and validation date boundaries
- Inner temporal early-stopping cutoffs and one-cutoff purge
- Primary selection metric: validation average precision
- Business metrics: Precision@1%, Recall@1%, Lift@1%, weekly minimum Lift@1%
- No class weighting
- No test data
- Same local metric implementation after evidence download

For the reference FT seed experiment, everything except the random seed must be
byte-for-byte identical in the YAML configuration.

## 4. Why these metrics are all required

Average precision evaluates ranking across the full precision-recall curve and
is appropriate for the roughly 0.2% positive rate. Lift@1% answers the operating
question: how much richer in future buyers is the top one percent than an
unranked list? Weekly-minimum Lift checks whether the pooled score hides a bad
week. Log loss and Brier score remain probability-quality diagnostics, but they
do not replace ranking metrics.

The issue does not choose a winner from AP alone. A model that marginally raises
pooled AP while degrading top-one-percent or weekly performance is not promoted.

## 5. Remote execution and evidence boundary

Local code prepares a private Kaggle Dataset containing train and validation
only, hashes those files, pins the RTDL wheel, and writes the source Git commit.
The Kaggle script verifies the hashes before training. It writes one folder per
candidate containing predictions, metrics, training history, and model state,
plus shared manifests. The downloaded ZIP is then reverified locally, metrics
are recomputed with the repository's canonical evaluator, and only verified runs
are registered in MLflow.

Raw train and validation parquet files are not returned in the evidence ZIP and
are not committed to Git. Test is absent from the upload and remains locked.

## 6. Decision interpretation

Possible outcomes are deliberately limited:

- **Reference FT is unstable:** large seed variation means the single Issue #53
  number was not a reliable point estimate. Report the distribution and do not
  select by the best seed.
- **Reference FT is stable but below R4:** the conclusion becomes stronger: this
  FT configuration does not displace the regularized boosted-tree benchmark.
- **Smaller FT passes the screening gate:** run exactly two additional seeds and
  apply the three-seed promotion rule.
- **ResNet passes the screening gate:** do the same for ResNet, suggesting the
  issue may be FT-specific rather than neural-network-wide.
- **Neither challenger passes:** stop GPU experimentation and proceed to the
  observation-window study. This is a successful negative experiment.

## 7. Interview explanation

> The first FT-Transformer run was reproducible but represented only one seed. I
> preregistered a maximum six-run sensitivity study instead of tuning until a
> neural model won. Two runs measured reference-FT seed variance. One smaller,
> more regularized FT tested an over-capacity hypothesis motivated by the rare
> positive class and the success of regularized LightGBM. One RTDL ResNet tested
> whether the result was Transformer-specific. Every run used the same temporal
> validation and business metrics, was executed on Kaggle GPU, verified locally,
> and logged in MLflow. Promotion required a three-seed mean improvement and
> business-metric stability, while the test set remained locked.

This answer demonstrates controlled experimentation, not model collecting.

## 8. Reproducible screening runbook

The local repository is `/Users/liyouming/Documents/Projects/purchase-propensity-ml`.
Generated Kaggle upload and download directories are ignored by Git.

### 8.1 Install the Issue #54 source files

```bash
cd /Users/liyouming/Documents/Projects/purchase-propensity-ml
conda activate purchase-propensity
unzip -o ~/Downloads/issue54_deep_sensitivity_files.zip -d .
python scripts/setup_issue54_gitignore.py
```

Run local source checks before creating any remote job:

```bash
python -m py_compile \
  kaggle/deep_sensitivity/deep_sensitivity_gpu.py \
  src/purchase_propensity/gpu/prepare_kaggle_sensitivity.py \
  src/purchase_propensity/gpu/register_deep_sensitivity.py \
  src/purchase_propensity/gpu/validate_deep_sensitivity.py

pytest \
  tests/test_deep_sensitivity.py \
  tests/test_gpu_remote_contract.py \
  tests/test_evaluation.py \
  tests/test_mlflow_tracking.py

git diff --check
```

### 8.2 Commit the preregistration before execution

```bash
git add \
  .gitignore \
  configs/phase3_deep_sensitivity.yaml \
  docs/issues/issue-54-deep-sensitivity.md \
  docs/phases/phase-3-deep-sensitivity.md \
  kaggle/deep_sensitivity/deep_sensitivity_gpu.py \
  scripts/setup_issue54_gitignore.py \
  src/purchase_propensity/gpu/prepare_kaggle_sensitivity.py \
  src/purchase_propensity/gpu/register_deep_sensitivity.py \
  src/purchase_propensity/gpu/validate_deep_sensitivity.py \
  tests/test_deep_sensitivity.py

git commit -m "Preregister bounded deep learning sensitivity study"
git push origin main
git status --short
```

The final command must print nothing. A clean commit ensures that the Kaggle
manifest points to code already preserved on GitHub.

### 8.3 Create the GitHub issue

```bash
gh issue create \
  --repo betteryum/purchase-propensity-ml \
  --title "Run bounded GPU deep-learning sensitivity study" \
  --body-file docs/issues/issue-54-deep-sensitivity.md \
  --milestone "Phase 3 — Python Modeling & Controlled Experiments"
```

Record the printed issue URL. The expected issue number is 54; if GitHub assigns
another number, use the actual URL and do not rename historical issues.

### 8.4 Prepare a private Kaggle Dataset version and Kernel

```bash
python -m purchase_propensity.gpu.prepare_kaggle_sensitivity \
  --kaggle-username angelinli

kaggle datasets version \
  -p kaggle_upload/datasets/phase3-ft-transformer-v1 \
  -m "Issue 54 bounded deep learning screening inputs"

kaggle kernels push \
  -p kaggle_upload/kernels/phase3-deep-sensitivity-v1

kaggle kernels status \
  angelinli/purchase-propensity-deep-sensitivity-gpu
```

Remote locations:

- Dataset: <https://www.kaggle.com/datasets/angelinli/purchase-propensity-ft-transformer-v1>
- Kernel: <https://www.kaggle.com/code/angelinli/purchase-propensity-deep-sensitivity-gpu>

The Dataset remains private. The Kernel is a GPU script with internet disabled.
If Kaggle shows an accelerator prompt, select one GPU accelerator and rerun this
same committed version; do not edit the experiment in the Kaggle browser.

The preparation command embeds the committed experiment configuration in the
generated Kernel and records its canonical SHA-256 in `input_manifest.json`.
The human-readable YAML is also uploaded, but the Kernel does not depend on
Kaggle preserving that file. At runtime it refuses to proceed unless the
embedded configuration hash matches the input manifest. This prevents a missing
auxiliary YAML file from breaking the run without weakening provenance checks.

### 8.5 Download evidence manually

When the Kernel status is `complete`, open its Output tab and manually download
`issue54_screening_evidence.zip`. Then run:

```bash
mkdir -p kaggle_download/issue54
cp ~/Downloads/issue54_screening_evidence.zip \
  kaggle_download/issue54/issue54_screening_evidence_manual.zip

ls -lh kaggle_download/issue54/issue54_screening_evidence_manual.zip
file kaggle_download/issue54/issue54_screening_evidence_manual.zip
unzip -t kaggle_download/issue54/issue54_screening_evidence_manual.zip
```

Do not continue unless `unzip -t` ends with `No errors detected`.

### 8.6 Verify locally and register in MLflow

```bash
git status --short

python -m purchase_propensity.gpu.register_deep_sensitivity \
  --evidence \
  kaggle_download/issue54/issue54_screening_evidence_manual.zip

python -m purchase_propensity.gpu.validate_deep_sensitivity
```

`git status --short` must be empty because registration requires local HEAD to
match the Git commit embedded in Kaggle evidence. The registration step verifies
hashes and recomputes metrics locally before creating MLflow runs.

To inspect the runs:

```bash
mlflow ui \
  --backend-store-uri "sqlite:///$(pwd)/.mlflow/mlflow.db" \
  --host 127.0.0.1 \
  --port 5000
```

Open <http://127.0.0.1:5000> in the same computer's browser.

### 8.7 Stop or create the conditional follow-up

Copy the complete output of `validate_deep_sensitivity` for review. If it prints
`Follow-up required: False`, document the negative result and close Issue #54.
If it prints `True`, do not improvise two more runs: generate a second committed
config containing only the selected candidate with seeds 628 and 2026, execute
that version on Kaggle, and then apply the final three-seed promotion rule.

The conditional package is intentionally created only after the screening gate
chooses a candidate. Prebuilding both branches would allow an accidental
post-result choice and weaken the audit trail.

## 9. Screening results

The four preregistered screening runs completed on Kaggle GPU, passed local
evidence verification, and were registered in MLflow. Test data was not
accessed.

| Candidate | Seed | Epochs | AP | ROC AUC | Log loss | Brier | Lift@1% | Weekly minimum Lift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FT reference | 42 | 3 | 0.055083 | 0.947051 | 0.010349 | 0.001903 | 27.023 | 24.724 |
| FT reference | 628 | 6 | 0.056706 | 0.947467 | 0.010293 | 0.001902 | 29.006 | 24.724 |
| FT reference | 2026 | 3 | 0.057290 | 0.945682 | 0.010670 | 0.001907 | 27.519 | 21.499 |
| FT small regularized | 42 | 3 | 0.051231 | 0.941020 | 0.011108 | 0.001913 | 27.271 | 23.649 |
| ResNet reference | 42 | 3 | 0.030165 | 0.934486 | 0.016243 | 0.002773 | 23.304 | 19.349 |

The reference FT three-seed summary was:

- AP: 0.056360 mean, 0.001143 sample SD;
- Lift@1%: 27.849 mean, 1.032 sample SD;
- weekly-minimum Lift@1%: 23.649 mean, 1.862 sample SD;
- seeds beating LightGBM R4 AP: 0 of 3.

LightGBM R4 remained the benchmark at AP 0.063404, Lift@1% 29.998, and
weekly-minimum Lift@1% 24.724. Mean reference-FT AP was 0.007044 lower than R4,
an 11.1% relative deficit. Mean FT Lift@1% was 2.149 lower, a 7.2% relative
deficit.

## 10. Gate decision

Neither seed-42 challenger passed the preregistered follow-up gate:

- The smaller regularized FT did not reach the minimum AP of 0.060234. Its AP
  also decreased by 0.003852 relative to the reference FT seed-42 run. Its
  weekly-minimum Lift was 23.649, just below the gate of 23.724.
- The ResNet was materially weaker on AP, Lift@1%, probability diagnostics, and
  weekly stability.

The unchanged FT configuration was reasonably stable in AP across seeds, but
all three seeds remained below R4. Seed 628 approached R4's Lift@1%, while seed
2026 exposed weaker weekly performance. The selection rule uses the three-seed
distribution rather than choosing the best seed after seeing results.

Therefore:

```text
Deep-learning sensitivity study completed:
no GPU challenger displaced regularized LightGBM.
```

No conditional follow-up runs are permitted or required. Issue #54 closes as a
successful bounded negative experiment. Phase 3 proceeds to Issue #23 without
opening the locked test split.

## 11. Scope of the conclusion

The supported conclusion is narrow:

> Under the fixed modeling table, 18 numeric and 6 categorical fields, temporal
> validation protocol, and bounded training budget, neither the tested
> FT-Transformer configurations nor the RTDL ResNet displaced regularized
> LightGBM R4.

The study does not establish that deep learning can never work for purchase
propensity or tabular data. Plausible contributors include only 3,635 positive
training rows, a compact set of engineered aggregate features, and signal forms
that align well with boosted-tree splits. These are interpretations, not causal
findings from this experiment.

## 12. Final interview takeaway

> I treated the first FT-Transformer result as one noisy estimate rather than a
> verdict on deep learning. I preregistered a maximum six-run sensitivity study,
> checked two additional seeds, tested a smaller regularized FT based on an
> over-capacity hypothesis, and added an RTDL ResNet as a family-level control.
> The reference FT was stable in AP but all three seeds remained below the
> regularized LightGBM benchmark. The smaller FT and ResNet failed a
> preregistered follow-up gate, so I stopped after four new runs instead of
> tuning until validation improved. Every run used the same time protocol and
> business metrics, was executed on Kaggle GPU, verified locally, and recorded
> in MLflow; the test set remained locked.

