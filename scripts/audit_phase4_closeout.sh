#!/usr/bin/env bash
set -u

repository_root="$(git rev-parse --show-toplevel)"
cd "$repository_root"

failures=0

section() {
  printf '\n============================================================\n%s\n============================================================\n' "$1"
}

check() {
  local label="$1"
  shift
  section "CHECK: $label"
  if "$@"; then
    echo "RESULT: PASS — $label"
  else
    echo "RESULT: FAIL — $label"
    failures=$((failures + 1))
  fi
}

check_environment() { [[ "${CONDA_DEFAULT_ENV:-}" == "purchase-propensity" ]]; }
check_branch() { [[ "$(git branch --show-current)" == "main" ]]; }
check_clean() { [[ -z "$(git status --short)" ]]; }
check_whitespace() { git diff --check HEAD; }
check_issue35_closed() { [[ "$(gh issue view 35 --json state --jq .state)" == "CLOSED" ]]; }
check_no_open_phase4_issues() {
  [[ "$(gh issue list --state open --milestone 'Phase 4 — Production-Style Batch Pipeline' --json number --jq 'length')" == "0" ]]
}
check_files() {
  git ls-files --error-unmatch \
    docs/phases/phase-4-closeout.md \
    scripts/apply_phase4_closeout_docs.py \
    scripts/audit_phase4_closeout.sh \
    tests/test_phase4_closeout_docs.py >/dev/null
}
check_quality() { bash scripts/quality_gate.sh; }
check_docs() { python -m pytest -q tests/test_phase4_closeout_docs.py; }
check_sync() {
  git fetch origin main
  [[ "$(git rev-parse HEAD)" == "$(git rev-parse origin/main)" ]]
}
check_ci() {
  local head run_json
  head="$(git rev-parse HEAD)"
  run_json="$(gh run list --workflow CI --branch main --commit "$head" --limit 1 --json databaseId,headSha,status,conclusion,url)"
  RUN_JSON="$run_json" HEAD_SHA="$head" python - <<'PY'
import json
import os

runs = json.loads(os.environ["RUN_JSON"])
assert len(runs) == 1, runs
run = runs[0]
assert run["headSha"] == os.environ["HEAD_SHA"], run
assert run["status"] == "completed", run
assert run["conclusion"] == "success", run
print(f"CI run: {run['databaseId']}")
print(f"CI URL: {run['url']}")
PY
}

section "PHASE 4 CLOSEOUT FINAL INDEPENDENT AUDIT"
echo "Repository: $repository_root"
echo "Branch: $(git branch --show-current)"
echo "HEAD: $(git rev-parse HEAD)"
echo "Python: $(python --version 2>&1)"
echo "Environment: ${CONDA_DEFAULT_ENV:-<unset>}"

check "Issue #35 is closed" check_issue35_closed
check "No Phase 4 issues remain open" check_no_open_phase4_issues
check "Correct Conda environment" check_environment
check "Current branch is main" check_branch
check "Working tree is clean" check_clean
check "No whitespace errors" check_whitespace
check "Phase 4 closeout files are tracked" check_files
check "Shared repository quality gate" check_quality
check "Phase 4 closeout documentation contract" check_docs
check "Local main is synchronized with origin/main" check_sync
check "Latest CI run succeeded for the audited commit" check_ci

section "FINAL AUDIT SUMMARY"
if [[ "$failures" -eq 0 ]]; then
  echo "PHASE_4_CLOSEOUT_AUDIT=PASS"
else
  echo "PHASE_4_CLOSEOUT_AUDIT=FAIL"
fi
echo "FAILED_CHECKS=$failures"
echo "Do not close the Phase 4 milestone until this output is reviewed."
exit "$failures"

