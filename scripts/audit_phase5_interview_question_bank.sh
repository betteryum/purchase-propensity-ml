#!/usr/bin/env bash

set -u
set -o pipefail

BASE_COMMIT="a647088bf18f1f90ec30de54bcaabdf5ee6b118c"
REPOSITORY="betteryum/purchase-propensity-ml"
FAILED_CHECKS=0

pass() {
  printf 'PASS: %s\n' "$1"
}

fail() {
  printf 'FAIL: %s\n' "$1"
  FAILED_CHECKS=$((FAILED_CHECKS + 1))
}

expected_files=(
  "docs/portfolio/technical-interview-question-bank.md"
  "references/references.md"
  "reports/phase5/interview_question_bank_manifest.json"
  "scripts/audit_phase5_interview_question_bank.sh"
  "scripts/build_phase5_interview_question_bank.py"
  "tests/test_phase5_interview_question_bank.py"
)

echo "=== Environment and repository state ==="
if [[ "${CONDA_DEFAULT_ENV:-}" == "purchase-propensity" ]]; then
  pass "conda environment is purchase-propensity"
else
  fail "conda environment is purchase-propensity"
fi

if [[ "$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')" == "3.11" ]]; then
  pass "Python major/minor version is 3.11"
else
  fail "Python major/minor version is 3.11"
fi

if [[ "$(git branch --show-current)" == "main" ]]; then
  pass "branch is main"
else
  fail "branch is main"
fi

HEAD_SHA="$(git rev-parse HEAD)"
printf 'HEAD=%s\n' "$HEAD_SHA"

if [[ -z "$(git status --porcelain)" ]]; then
  pass "worktree is clean"
else
  fail "worktree is clean"
fi

REMOTE_SHA="$(git ls-remote origin refs/heads/main | awk '{print $1}')"
if [[ -n "$REMOTE_SHA" && "$HEAD_SHA" == "$REMOTE_SHA" ]]; then
  pass "HEAD equals live origin/main"
else
  fail "HEAD equals live origin/main"
fi

echo
echo "=== Issue dependency and CI state ==="
issue45_state="$(gh issue view 45 --repo "$REPOSITORY" --json state --jq '.state' 2>/dev/null || true)"
if [[ "$issue45_state" == "OPEN" ]]; then
  pass "Issue #45 remains open during acceptance"
else
  fail "Issue #45 remains open during acceptance"
fi

dependency_failures=()
for issue in 36 37 38 39 40 41 42 43 44; do
  state="$(gh issue view "$issue" --repo "$REPOSITORY" --json state --jq '.state' 2>/dev/null || true)"
  if [[ "$state" != "CLOSED" ]]; then
    dependency_failures+=("#$issue=$state")
  fi
done
if [[ "${#dependency_failures[@]}" -eq 0 ]]; then
  pass "evidence dependencies Issues #36-#44 remain closed"
else
  fail "evidence dependencies Issues #36-#44 remain closed"
  printf '%s\n' "${dependency_failures[@]}"
fi

ci_record="$(
  gh run list \
    --repo "$REPOSITORY" \
    --commit "$HEAD_SHA" \
    --workflow CI \
    --limit 20 \
    --json databaseId,headSha,status,conclusion \
    --jq "[.[] | select(.headSha == \"$HEAD_SHA\" and .status == \"completed\" and .conclusion == \"success\")][0] // empty" \
    2>/dev/null || true
)"
if [[ -n "$ci_record" ]]; then
  ci_run_id="$(printf '%s' "$ci_record" | python -c 'import json,sys; print(json.load(sys.stdin)["databaseId"])')"
  pass "exact HEAD has a successful completed CI run ($ci_run_id)"
else
  fail "exact HEAD has a successful completed CI run"
fi

echo
echo "=== Required tracked files and issue scope ==="
for path in "${expected_files[@]}"; do
  if git ls-files --error-unmatch "$path" >/dev/null 2>&1; then
    pass "$path is tracked"
  else
    fail "$path is tracked"
  fi
done

changed_files="$(git diff --name-only "$BASE_COMMIT"..HEAD | sort)"
unexpected_files="$(
  comm -23 \
    <(printf '%s\n' "$changed_files" | sed '/^$/d' | sort) \
    <(printf '%s\n' "${expected_files[@]}" | sort)
)"
if [[ -z "$unexpected_files" ]]; then
  pass "changes since the Issue #44 closeout stay inside Issue #45 scope"
else
  fail "changes since the Issue #44 closeout stay inside Issue #45 scope"
  printf '%s\n' "$unexpected_files"
fi

locked_change="$(
  git diff --name-only "$BASE_COMMIT"..HEAD \
    | rg -i '(configs/phase3_final_test|reports/final_test|run_locked_final_test|validate_locked_final_test|test_locked_final_test)' \
    || true
)"
if [[ -z "$locked_change" ]]; then
  pass "locked-test configuration, code, tests, and evidence are unchanged"
else
  fail "locked-test configuration, code, tests, and evidence are unchanged"
  printf '%s\n' "$locked_change"
fi

echo
echo "=== Deterministic evidence and content safeguards ==="
manifest_check="$(python scripts/build_phase5_interview_question_bank.py --check 2>&1)"
printf '%s\n' "$manifest_check"
if [[ "$manifest_check" == *"PHASE5_INTERVIEW_QUESTION_BANK_MANIFEST=PASS"* ]]; then
  pass "question-bank bytes, evidence hashes, and manifest are deterministic"
else
  fail "question-bank bytes, evidence hashes, and manifest are deterministic"
fi

content_result="$(python - <<'PY'
import json
import re
from pathlib import Path

document = Path("docs/portfolio/technical-interview-question-bank.md").read_text()
normalized_document = " ".join(document.split())
manifest = json.loads(
    Path("reports/phase5/interview_question_bank_manifest.json").read_text()
)
headings = re.findall(r"^### (\d+)\. ", document, flags=re.MULTILINE)
required = (
    "propensity model, not an uplift or causal model",
    "captured 161 of 551 purchasers",
    "does not mean 29.20 times more purchases",
    "No demographic fairness claim is supported",
    "not evidence of a continuously operated company production system",
    "cannot calculate live AP, Lift, log loss, Brier score, incrementality, or ROI",
)
placeholder = "[" + "TO" + "DO]"
clean_references = placeholder not in Path("references/references.md").read_text()
boundaries = manifest.get("boundaries", {})
boundary_pass = all(value is False for value in boundaries.values())
result = (
    headings == [str(value) for value in range(1, 19)]
    and all(phrase in normalized_document for phrase in required)
    and clean_references
    and boundary_pass
)
print("RESULT=PASS" if result else "RESULT=FAIL")
PY
)"
if [[ "$content_result" == "RESULT=PASS" ]]; then
  pass "question coverage, claim boundaries, and reference cleanup pass"
else
  fail "question coverage, claim boundaries, and reference cleanup pass"
  printf '%s\n' "$content_result"
fi

echo
echo "=== Targeted and repository tests ==="
if python -m pytest -q tests/test_phase5_interview_question_bank.py; then
  pass "Issue #45 targeted tests pass"
else
  fail "Issue #45 targeted tests pass"
fi

if bash scripts/quality_gate.sh; then
  pass "shared repository quality gate passes"
else
  fail "shared repository quality gate passes"
fi

if git diff --check "$BASE_COMMIT"..HEAD; then
  pass "committed Issue #45 diff has no whitespace errors"
else
  fail "committed Issue #45 diff has no whitespace errors"
fi

echo
echo "=== Final result ==="
printf 'FAILED_CHECKS=%s\n' "$FAILED_CHECKS"
if [[ "$FAILED_CHECKS" -eq 0 ]]; then
  echo "PHASE5_ISSUE45_AUDIT=PASS"
  exit 0
fi

echo "PHASE5_ISSUE45_AUDIT=FAIL"
exit 1
