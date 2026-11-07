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

section 'ISSUE #35 FINAL INDEPENDENT AUDIT'
echo "Repository: $repository_root"
echo "Branch: $(git branch --show-current)"
echo "HEAD: $(git rev-parse HEAD)"
echo "Python: $(python --version 2>&1)"
echo "Environment: ${CONDA_DEFAULT_ENV:-<unset>}"

check 'Issue #34 is closed' bash -c \
  'test "$(gh issue view 34 --json state --jq .state)" = "CLOSED"'
check 'Issue #35 remains open during audit' bash -c \
  'test "$(gh issue view 35 --json state --jq .state)" = "OPEN"'
check 'Correct Conda environment' bash -c \
  'test "${CONDA_DEFAULT_ENV:-}" = "purchase-propensity"'
check 'Current branch is main' bash -c \
  'test "$(git branch --show-current)" = "main"'
check 'Working tree is clean' bash -c \
  'test -z "$(git status --short)"'
check 'No whitespace errors' git diff --check

check 'Issue #35 files and evidence are tracked' git ls-files --error-unmatch \
  configs/phase4_reproduction.yaml \
  docs/phases/phase-4-clean-environment-reproduction.md \
  reports/phase4/clean_environment_report.json \
  reports/phase4/clean_environment_receipt.json \
  reports/phase4/clean_environment_freeze.txt \
  reports/phase4/clean_environment_quality_gate.log \
  reports/phase4/clean_environment_integration.log \
  scripts/audit_issue35.sh \
  src/purchase_propensity/reproducibility/__init__.py \
  src/purchase_propensity/reproducibility/clean_environment.py \
  src/purchase_propensity/reproducibility/validate_clean_environment.py \
  tests/test_phase4_clean_environment.py

check 'Shared repository quality gate' bash scripts/quality_gate.sh
check 'Clean-environment evidence and MLflow validation' python -m \
  purchase_propensity.reproducibility.validate_clean_environment

check 'Reproduction contains no external-data claim' python - <<'PY'
import json
from pathlib import Path

report = json.loads(
    Path("reports/phase4/clean_environment_report.json").read_text(
        encoding="utf-8"
    )
)
assert report["status"] == "pass"
assert report["checks"]["external_services_used"] is False
assert report["checks"]["production_snapshot_used"] is False
assert report["checks"]["locked_test_accessed"] is False
assert report["labels_included"] is False
assert report["test_accessed"] is False
assert report["evaluation_claim"] is False
print("Clean-environment isolation: PASS")
print("External services used: false")
print("Production snapshot used: false")
print("Locked test accessed: false")
PY

section 'REMOTE AND GITHUB STATE'
git fetch origin main
echo "Local HEAD:  $(git rev-parse HEAD)"
echo "Origin/main: $(git rev-parse origin/main)"
echo 'Ahead/behind:'
git rev-list --left-right --count origin/main...HEAD
check 'Local main is synchronized with origin/main' bash -c \
  'test "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)"'

check 'Latest CI run succeeded for the audited commit' python - <<'PY'
import json
import subprocess

head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
raw = subprocess.check_output(
    [
        "gh", "run", "list",
        "--workflow", "ci.yml",
        "--branch", "main",
        "--limit", "1",
        "--json", "databaseId,status,conclusion,headSha,url",
    ],
    text=True,
)
run = json.loads(raw)[0]
assert run["headSha"] == head, (run["headSha"], head)
assert run["status"] == "completed", run
assert run["conclusion"] == "success", run
print("CI run:", run["databaseId"])
print("CI URL:", run["url"])
print("CI conclusion: success")
PY

echo
echo 'Issue #35 state before closure:'
gh issue view 35 \
  --json number,title,state,milestone \
  --jq '{number,title,state,milestone:.milestone.title}'

echo
echo 'Final git status:'
git status --short

section 'FINAL AUDIT SUMMARY'
if [[ "$FAILED_CHECKS" -eq 0 ]]; then
  echo 'ISSUE_35_AUDIT=PASS'
  echo 'FAILED_CHECKS=0'
  echo 'Do not close Issue #35 yet; paste this complete output for review.'
  exit 0
fi

echo 'ISSUE_35_AUDIT=FAIL'
echo "FAILED_CHECKS=$FAILED_CHECKS"
echo 'Do not close Issue #35.'
exit 1

