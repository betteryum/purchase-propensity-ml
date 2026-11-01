# Phase 3 — FT-Transformer GPU challenger (Issue #53)

## 1. Outcome and scope

Issue #53 adds one **stretch challenger**, not a replacement for the current
tree-model shortlist. It asks whether an FT-Transformer can beat the current
validation leader under the same leakage-safe split and the same business
metrics.

The run is split across two environments:

| Environment | Responsibility |
| --- | --- |
| Local repository | Freeze the contract, package only train/validation, hash inputs, download and verify evidence, recompute canonical metrics, register MLflow |
| Kaggle private Dataset | Store the exact versioned train/validation inputs, pinned wheel, config, and Git commit |
| Kaggle private Kernel | Run GPU training, temporal epoch selection, full-train refit, validation scoring, and evidence export |
| Local MLflow | Store the verified run, parameters, metrics, code/data identity, Kaggle URLs, and remote artifacts |

The locked test split is not uploaded, read, or scored.

## 2. Why Kaggle is acceptable

Kaggle is appropriate because its notebook/kernel environment supports GPU
accelerators and versioned runs, while the official CLI supports creating
private datasets, pushing kernels, checking status, and downloading outputs.
The CLI's dataset create command is private by default. The remote platform is
used only for compute; local verification remains the source of truth.

Authoritative references:

- Kaggle Notebooks: <https://www.kaggle.com/docs/notebooks>
- Kaggle Datasets: <https://www.kaggle.com/docs/datasets>
- Kaggle CLI authentication: <https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/auth.md>
- Kaggle dataset commands: <https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md>
- Kaggle kernel commands and accelerators: <https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md>
- FT-Transformer paper (NeurIPS 2021): <https://papers.neurips.cc/paper_files/paper/2021/hash/9d86d83f925f2149e9edb0ac3b49229c-Abstract.html>
- Authors' implementation: <https://github.com/yandex-research/rtdl-revisiting-models>

The paper itself concludes that deep tabular models and gradient-boosted trees
do not have a universally superior winner. Therefore this is a controlled
challenger, not an assumption that GPU/deep learning must win.

## 3. Experiment design

### Input representation

- 18 numeric features: train-only median imputation, mean centering, and
  standardization.
- 6 categorical features: train-only vocabularies with index `0` reserved for
  missing or unseen values.
- `distinct_device_categories_30d` is excluded because the feature-quality
  audit proved that it is constant.
- No synthetic oversampling and no class weight are used in the first run.

### Temporal selection protocol

The outer validation set remains untouched during training. Epoch count is
selected only inside the training period:

1. last four training cutoffs: inner early-stopping window;
2. preceding one cutoff: purge gap;
3. all earlier training cutoffs: inner fit window;
4. select epochs by inner Average Precision;
5. reinitialize the model and refit on the complete training split for exactly
   the selected number of epochs;
6. score the outer validation split once without refitting.

This prevents the outer validation set from becoming an early-stopping set.

### Fixed architecture and optimization

The exact values live in `configs/phase3_ft_transformer.yaml`:

- official `rtdl_revisiting_models.FTTransformer==0.0.2`;
- three transformer blocks, embedding width 192, eight attention heads;
- AdamW, learning rate `1e-4`, weight decay `1e-5`;
- maximum 20 selection epochs, patience 3;
- batch size 4096, mixed precision, seed 42.

This is one prespecified challenger, not an unbounded hyperparameter search.

## 4. Evidence chain

The Kaggle run writes `/kaggle/working/issue53_evidence.zip`, containing:

- `run_manifest.json`: Git commit, GPU, Python/PyTorch/CUDA/package versions,
  execution platform, test-access flag, and artifact hashes;
- `input_manifest.json`: source table, feature lists, split counts, and input
  SHA-256 hashes;
- `phase3_ft_transformer.yaml`: frozen experiment configuration;
- `training_history.csv`: selection and full-refit epoch history;
- `preprocessor.json`: learned train-only numeric statistics and category maps;
- `model_state.pt`: fitted PyTorch state;
- `validation_predictions.parquet`: visitor, cutoff, target, and score;
- `metrics.json`: remote diagnostics;
- `remote_refs.json`: Kaggle dataset/kernel references and URLs.

Raw `train.parquet` and `validation.parquet` are deliberately excluded from the
evidence zip. On import, local code verifies hashes and invariants, recomputes
all canonical metrics from the validation predictions, and only then writes the
run into the existing MLflow experiment.

## 5. Paths

### Local source paths (committed)

```text
configs/phase3_ft_transformer.yaml
kaggle/ft_transformer/ft_transformer_gpu.py
src/purchase_propensity/gpu/prepare_kaggle.py
src/purchase_propensity/gpu/register_kaggle_run.py
src/purchase_propensity/gpu/validate_gpu_run.py
tests/test_gpu_remote_contract.py
docs/phases/phase-3-ft-transformer-gpu.md
```

### Local generated paths (ignored, never committed)

```text
kaggle_upload/datasets/phase3-ft-transformer-v1/
kaggle_upload/kernels/phase3-ft-transformer-v1/
kaggle_download/issue53/
reports/metrics/ft_transformer_registry.json
```

### Kaggle paths

```text
/kaggle/input/<dataset-slug>/train.parquet
/kaggle/input/<dataset-slug>/validation.parquet
/kaggle/input/<dataset-slug>/input_manifest.json
/kaggle/input/<dataset-slug>/phase3_ft_transformer.yaml
/kaggle/input/<dataset-slug>/wheels/rtdl_revisiting_models-0.0.2-*.whl
/kaggle/working/issue53_evidence/
/kaggle/working/issue53_evidence.zip
```

Generated web links follow these forms:

```text
https://www.kaggle.com/datasets/<username>/purchase-propensity-ft-transformer-v1
https://www.kaggle.com/code/<username>/purchase-propensity-ft-transformer-gpu
```

## 6. One-time local setup

From the repository root:

```bash
conda activate purchase-propensity
pip install -e ".[dev,tree-lightgbm,tree-catboost,kaggle-remote]"
kaggle auth login
```

OAuth is preferred; do not commit access tokens or `kaggle.json`.

Add generated paths to `.gitignore` once:

```bash
python scripts/setup_issue53_gitignore.py
```

The helper idempotently adds:

```gitignore
# Kaggle remote-compute staging and downloaded evidence
kaggle_upload/
kaggle_download/
reports/metrics/ft_transformer_registry.json
```

Then run the local checks and commit the Issue #53 source **before packaging
data**, because the evidence must point to a clean, immutable commit:

```bash
pytest tests/test_gpu_remote_contract.py
python -m compileall -q src kaggle
git diff --check
git add \
  .gitignore \
  pyproject.toml \
  configs/phase3_ft_transformer.yaml \
  kaggle/ft_transformer/ft_transformer_gpu.py \
  src/purchase_propensity/gpu \
  tests/test_gpu_remote_contract.py \
  scripts/setup_issue53_gitignore.py \
  docs/phases/phase-3-ft-transformer-gpu.md
git commit -m "Add auditable Kaggle FT-Transformer challenger"
git push origin main
git status --short
```

`git status --short` must return no output.

## 7. Prepare and upload the private dataset

Set your actual Kaggle username, not your display name:

```bash
export KAGGLE_USER="YOUR_KAGGLE_USERNAME"
```

Prepare the exact upload folders:

```bash
python -m purchase_propensity.gpu.prepare_kaggle \
  --kaggle-username "$KAGGLE_USER"
```

Expected local outputs:

```text
kaggle_upload/datasets/phase3-ft-transformer-v1/
kaggle_upload/kernels/phase3-ft-transformer-v1/
```

For the first upload:

```bash
kaggle datasets create \
  -p kaggle_upload/datasets/phase3-ft-transformer-v1 \
  -t
```

The dataset is private because `--public` is not supplied. Verify it:

```bash
kaggle datasets status \
  "$KAGGLE_USER/purchase-propensity-ft-transformer-v1"
```

If the dataset already exists and the committed inputs/config changed, create
a new version instead of deleting history:

```bash
kaggle datasets version \
  -p kaggle_upload/datasets/phase3-ft-transformer-v1 \
  -m "Issue 53 input from committed protocol" \
  -t
```

## 8. Push and run the GPU Kernel

Use Kaggle's T4 accelerator first. The current CLI documents
`NvidiaTeslaT4` as the default GPU accelerator identifier.

```bash
kaggle kernels push \
  -p kaggle_upload/kernels/phase3-ft-transformer-v1 \
  --accelerator NvidiaTeslaT4 \
  --timeout 21600
```

The push creates a versioned private kernel and starts the run. Check status:

```bash
kaggle kernels status \
  "$KAGGLE_USER/purchase-propensity-ft-transformer-gpu"
```

Do not change the model interactively in the Kaggle UI. Any protocol change
must first be committed locally, followed by a new private dataset/kernel
version so the evidence retains its code and data identity.

## 9. Download, verify, and register in MLflow

After Kaggle reports `complete`:

```bash
mkdir -p kaggle_download/issue53
kaggle kernels output \
  "$KAGGLE_USER/purchase-propensity-ft-transformer-gpu" \
  -p kaggle_download/issue53 \
  -o

find kaggle_download/issue53 -maxdepth 2 -type f | sort
```

The output must include:

```text
kaggle_download/issue53/issue53_evidence.zip
```

Register only after returning to a clean copy of the same commit:

```bash
git status --short
python -m purchase_propensity.gpu.register_kaggle_run \
  --evidence kaggle_download/issue53/issue53_evidence.zip
python -m purchase_propensity.gpu.validate_gpu_run
```

The importer rejects the run if the Git commit differs, the test split appears,
the GPU was not used, an artifact hash differs, row/positive counts differ, a
visitor-cutoff is duplicated, or the probabilities are invalid.

The MLflow run records:

- Issue, model family, clean Git commit, execution platform, and test policy;
- Kaggle dataset and kernel URLs;
- GPU, Python, PyTorch, CUDA, RTDL version, and selected epoch count;
- canonical pooled and weekly validation metrics;
- the complete verified evidence directory as MLflow artifacts.

## 10. Acceptance criteria

Issue #53 passes only when all are true:

- local unit tests and compile checks pass;
- Kaggle dataset and kernel are private and versioned;
- inputs contain exactly complete train and validation splits;
- input manifest records 2,216,532 train rows / 3,635 positives and 205,112
  validation rows / 403 positives;
- locked test is absent and `test_accessed=false` locally, remotely, and in
  MLflow;
- training ran on a recorded Kaggle GPU;
- epoch selection uses only inner training cutoffs with a purge cutoff;
- final refit uses complete train and scores validation once;
- evidence hashes pass and local code recomputes the canonical metrics;
- exactly one current Issue #53 MLflow run exists with all required artifacts;
- `python -m purchase_propensity.gpu.validate_gpu_run` prints
  `Issue #53 acceptance checks passed`;
- the result is compared with LightGBM R4 on AP, Lift@1%, and weekly minimum
  Lift@1%, without opening test.

Passing the engineering checks does not mean the deep model wins. If it does
not beat the shortlist, record it as a valid rejected challenger.

## 11. Conditional closeout

Do not close Issue #53 before the validator passes. After it passes, add a
GitHub comment containing:

```text
Issue #53 acceptance checks passed.

- Kaggle dataset: <dataset URL>
- Kaggle kernel: <kernel URL>
- MLflow run ID: <run ID>
- Validation AP: <value>
- Validation Lift@1%: <value>
- Weekly minimum Lift@1%: <value>
- Test accessed: false
- Decision: shortlisted / rejected as challenger

Takeaway: <one paragraph comparing it with LightGBM R4 and R2 stability>.
```

Then close Issue #53. Model promotion is still deferred to Issue #25; test
evaluation remains deferred to Issue #26.
