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

section 'ISSUE #33 FINAL INDEPENDENT AUDIT'
echo "Repository: $repository_root"
echo "Branch: $(git branch --show-current)"
echo "HEAD: $(git rev-parse HEAD)"
echo "Python: $(python --version 2>&1)"
echo "Environment: ${CONDA_DEFAULT_ENV:-<unset>}"

check 'Issue #32 is closed' bash -c \
  'test "$(gh issue view 32 --json state --jq .state)" = "CLOSED"'
check 'Issue #33 remains open during audit' bash -c \
  'test "$(gh issue view 33 --json state --jq .state)" = "OPEN"'
check 'Correct Conda environment' bash -c \
  'test "${CONDA_DEFAULT_ENV:-}" = "purchase-propensity"'
check 'Current branch is main' bash -c \
  'test "$(git branch --show-current)" = "main"'
check 'Working tree is clean' bash -c \
  'test -z "$(git status --short)"'
check 'No whitespace errors' git diff --check

check 'Issue #33 files are tracked' git ls-files --error-unmatch \
  .github/workflows/ci.yml \
  docs/incidents/0002-repeated-static-quality-gate-misses.md \
  docs/phases/phase-4-continuous-integration.md \
  scripts/audit_issue33.sh \
  scripts/quality_gate.sh \
  tests/test_ci_contract.py

check 'CI contract tests' pytest -q tests/test_ci_contract.py
check 'Shared repository quality gate' bash scripts/quality_gate.sh

check 'Workflow uses no external data or write-capable token' python - <<'PY'
from pathlib import Path

text = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
assert "contents: read" in text
assert "contents: write" not in text
assert "pull_request_target" not in text
assert "secrets." not in text
assert "bigquery" not in text.lower()
assert "mlflow" not in text.lower()
assert "FINAL_TEST_AUTHORIZATION" not in text
assert "bash scripts/quality_gate.sh" in text
print("Workflow safety contract: PASS")
print("Write-capable token: false")
print("External credentials: none")
print("Locked test authorization: absent")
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

check 'Latest CI run succeeded for the audited commit' python - <<'PY'
import json
import subprocess

head = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], text=True
).strip()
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
runs = json.loads(raw)
assert runs, "No CI run found for main."
run = runs[0]
assert run["headSha"] == head, (run["headSha"], head)
assert run["status"] == "completed", run
assert run["conclusion"] == "success", run
print("CI run:", run["databaseId"])
print("CI URL:", run["url"])
print("CI conclusion: success")
PY

echo
echo 'Issue #33 state before closure:'
gh issue view 33 \
  --json number,title,state,milestone \
  --jq '{number,title,state,milestone:.milestone.title}'

echo
echo 'Final git status:'
git status --short

section 'FINAL AUDIT SUMMARY'
if [[ "$FAILED_CHECKS" -eq 0 ]]; then
  echo 'ISSUE_33_AUDIT=PASS'
  echo 'FAILED_CHECKS=0'
  echo 'Do not close Issue #33 yet; paste this complete output for review.'
  exit 0
fi

echo 'ISSUE_33_AUDIT=FAIL'
echo "FAILED_CHECKS=$FAILED_CHECKS"
echo 'Do not close Issue #33.'
exit 1
