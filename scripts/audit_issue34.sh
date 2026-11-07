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

section 'ISSUE #34 FINAL INDEPENDENT AUDIT'
echo "Repository: $repository_root"
echo "Branch: $(git branch --show-current)"
echo "HEAD: $(git rev-parse HEAD)"
echo "Python: $(python --version 2>&1)"
echo "Environment: ${CONDA_DEFAULT_ENV:-<unset>}"

check 'Issue #33 is closed' bash -c \
  'test "$(gh issue view 33 --json state --jq .state)" = "CLOSED"'
check 'Issue #34 remains open during audit' bash -c \
  'test "$(gh issue view 34 --json state --jq .state)" = "OPEN"'
check 'Correct Conda environment' bash -c \
  'test "${CONDA_DEFAULT_ENV:-}" = "purchase-propensity"'
check 'Current branch is main' bash -c \
  'test "$(git branch --show-current)" = "main"'
check 'Working tree is clean' bash -c \
  'test -z "$(git status --short)"'
check 'No whitespace errors' git diff --check

check 'Issue #34 files and evidence are tracked' git ls-files --error-unmatch \
  configs/phase4_monitoring.yaml \
  docs/phases/phase-4-monitoring.md \
  reports/phase4/monitoring_reference.json \
  reports/phase4/monitoring_report.json \
  reports/phase4/monitoring_receipt.json \
  scripts/audit_issue34.sh \
  src/purchase_propensity/monitoring/__init__.py \
  src/purchase_propensity/monitoring/checks.py \
  src/purchase_propensity/monitoring/run_monitoring.py \
  src/purchase_propensity/monitoring/validate_monitoring.py \
  tests/test_phase4_monitoring.py

check 'Shared repository quality gate' bash scripts/quality_gate.sh
check 'Monitoring evidence and MLflow validation' python -m \
  purchase_propensity.monitoring.validate_monitoring

check 'Monitoring report contains no labels or test access' python - <<'PY'
import json
from pathlib import Path

report = json.loads(
    Path("reports/phase4/monitoring_report.json").read_text(encoding="utf-8")
)
assert report["status"] == "pass"
assert report["check_counts"]["warning"] == 0
assert report["check_counts"]["fail"] == 0
assert report["delayed_performance"] == {
    "evaluation_performed": False,
    "status": "pending_labels",
}
assert report["labels_included"] is False
assert report["test_accessed"] is False
assert report["evaluation_claim"] is False
print("Monitoring policy: PASS")
print("Warnings: 0")
print("Failures: 0")
print("Delayed labels: pending")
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
echo 'Issue #34 state before closure:'
gh issue view 34 \
  --json number,title,state,milestone \
  --jq '{number,title,state,milestone:.milestone.title}'

echo
echo 'Final git status:'
git status --short

section 'FINAL AUDIT SUMMARY'
if [[ "$FAILED_CHECKS" -eq 0 ]]; then
  echo 'ISSUE_34_AUDIT=PASS'
  echo 'FAILED_CHECKS=0'
  echo 'Do not close Issue #34 yet; paste this complete output for review.'
  exit 0
fi

echo 'ISSUE_34_AUDIT=FAIL'
echo "FAILED_CHECKS=$FAILED_CHECKS"
echo 'Do not close Issue #34.'
exit 1
