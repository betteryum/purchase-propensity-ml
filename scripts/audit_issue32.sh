#!/usr/bin/env bash
set -u
set -o pipefail

FAILED_CHECKS=0

section() {
  printf '\n%s\n%s\n%s\n' \
    '============================================================' "$1" \
    '============================================================'
}

check() {
  local description="$1"
  shift
  section "CHECK: ${description}"
  if "$@"; then
    echo "RESULT: PASS — ${description}"
  else
    echo "RESULT: FAIL — ${description}"
    FAILED_CHECKS=$((FAILED_CHECKS + 1))
  fi
}

repository_root="$(git rev-parse --show-toplevel)"
cd "$repository_root"

section 'ISSUE #32 FINAL INDEPENDENT AUDIT'
echo "Repository: $repository_root"
echo "Branch: $(git branch --show-current)"
echo "HEAD: $(git rev-parse HEAD)"
echo "Python: $(python --version 2>&1)"
echo "Environment: ${CONDA_DEFAULT_ENV:-<unset>}"

check 'Issue #31 is closed' bash -c \
  'test "$(gh issue view 31 --json state --jq .state)" = "CLOSED"'
check 'Issue #32 remains open during audit' bash -c \
  'test "$(gh issue view 32 --json state --jq .state)" = "OPEN"'
check 'Correct Conda environment' bash -c \
  'test "${CONDA_DEFAULT_ENV:-}" = "purchase-propensity"'
check 'Current branch is main' bash -c \
  'test "$(git branch --show-current)" = "main"'
check 'Working tree is clean' bash -c \
  'test -z "$(git status --short)"'
check 'No whitespace errors' git diff --check

check 'Issue #32 files are tracked' git ls-files --error-unmatch \
  docs/phases/phase-4-train-to-score-integration.md \
  scripts/audit_issue32.sh \
  tests/test_phase4_train_to_score_integration.py

check 'Issue #32 Ruff checks' ruff check \
  tests/test_phase4_train_to_score_integration.py
check 'Issue #32 formatting' ruff format --check \
  tests/test_phase4_train_to_score_integration.py
check 'Train-to-score integration test' pytest -q \
  tests/test_phase4_train_to_score_integration.py
check 'Related Phase 4 component tests' pytest -q \
  tests/test_phase4_training.py \
  tests/test_phase4_artifact.py \
  tests/test_phase4_scoring.py \
  tests/test_feature_logic.py
check 'Complete repository test suite' pytest -q

check 'Integration test remains isolated from external systems' python - <<'PY'
from pathlib import Path

path = Path("tests/test_phase4_train_to_score_integration.py")
text = path.read_text(encoding="utf-8")

for forbidden in (
    "google.cloud",
    "bigquery",
    "mlflow",
    "load_local_split",
    "modeling_dataset_v1",
    "FINAL_TEST_AUTHORIZATION",
):
    assert forbidden not in text, forbidden

assert "tmp_path" in text
assert '"data_split": ["train"] * rows' in text
assert '"test_accessed": False' in text
assert "load_unified_artifact" in text
assert "validate_scoring_input" in text
assert "build_ranked_predictions" in text
assert "atomic_parquet_write" in text

print("Integration isolation: PASS")
print("Synthetic train rows only: true")
print("External services used: none")
print("Production snapshot used: false")
print("Locked test accessed: false")
PY

section 'REMOTE AND GITHUB STATE'
git fetch origin main
local_head="$(git rev-parse HEAD)"
remote_head="$(git rev-parse origin/main)"
echo "Local HEAD:  $local_head"
echo "Origin/main: $remote_head"
echo 'Ahead/behind:'
git rev-list --left-right --count origin/main...HEAD
check 'Local main is synchronized with origin/main' bash -c \
  'test "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)"'

echo
echo 'Issue #32 state before closure:'
gh issue view 32 \
  --json number,title,state,milestone \
  --jq '{number,title,state,milestone:.milestone.title}'

echo
echo 'Final git status:'
git status --short

section 'FINAL AUDIT SUMMARY'
if [[ "$FAILED_CHECKS" -eq 0 ]]; then
  echo 'ISSUE_32_AUDIT=PASS'
  echo 'FAILED_CHECKS=0'
  echo 'Do not close Issue #32 yet; paste this complete output for review.'
  exit 0
fi

echo 'ISSUE_32_AUDIT=FAIL'
echo "FAILED_CHECKS=$FAILED_CHECKS"
echo 'Do not close Issue #32.'
exit 1
