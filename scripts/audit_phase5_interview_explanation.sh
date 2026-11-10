#!/usr/bin/env bash

set -u
set -o pipefail

BASE_COMMIT="8d576e4b5da5da1ad33871f9fb80594586dc2ebf"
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
  "docs/portfolio/three-minute-interview-explanation.md"
  "reports/phase5/interview_explanation_manifest.json"
  "scripts/audit_phase5_interview_explanation.sh"
  "scripts/build_phase5_interview_explanation.py"
  "tests/test_phase5_interview_explanation.py"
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
issue44_state="$(gh issue view 44 --repo "$REPOSITORY" --json state --jq '.state' 2>/dev/null || true)"
if [[ "$issue44_state" == "OPEN" ]]; then
  pass "Issue #44 remains open"
else
  fail "Issue #44 remains open"
fi

dependency_failures=()
for issue in 36 37 38 39 40 41 42 43; do
  state="$(gh issue view "$issue" --repo "$REPOSITORY" --json state --jq '.state' 2>/dev/null || true)"
  if [[ "$state" != "CLOSED" ]]; then
    dependency_failures+=("#$issue=$state")
  fi
done
if [[ "${#dependency_failures[@]}" -eq 0 ]]; then
  pass "evidence dependencies Issues #36-#43 remain closed"
else
  fail "evidence dependencies Issues #36-#43 remain closed"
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
echo "=== Required tracked files ==="
for path in "${expected_files[@]}"; do
  if git ls-files --error-unmatch "$path" >/dev/null 2>&1; then
    pass "$path is tracked"
  else
    fail "$path is tracked"
  fi
done

echo
echo "=== Issue scope and locked-test boundary ==="
changed_files="$(git diff --name-only "$BASE_COMMIT"..HEAD | sort)"
unexpected_files="$(
  comm -23 \
    <(printf '%s\n' "$changed_files" | sed '/^$/d' | sort) \
    <(printf '%s\n' "${expected_files[@]}" | sort)
)"
if [[ -z "$unexpected_files" ]]; then
  pass "changes since the Issue #43 closeout stay inside Issue #44 scope"
else
  fail "changes since the Issue #43 closeout stay inside Issue #44 scope"
  printf '%s\n' "$unexpected_files"
fi

locked_change="$(
  git diff --name-only "$BASE_COMMIT"..HEAD \
    | rg -i '(configs/phase3_final_test|reports/final_test|run_locked_final_test|validate_locked_final_test|test_locked_final_test)' \
    || true
)"
if [[ -z "$locked_change" ]]; then
  pass "locked-test configuration, implementation, tests, and evidence are unchanged"
else
  fail "locked-test configuration, implementation, tests, and evidence are unchanged"
  printf '%s\n' "$locked_change"
fi

boundary_result="$(python - <<'PY'
import json
from pathlib import Path

manifest = json.loads(
    Path("reports/phase5/interview_explanation_manifest.json").read_text()
)
expected = {
    "test_accessed": False,
    "evaluation_claim_added": False,
    "model_changed": False,
    "features_changed": False,
    "threshold_selected": False,
    "external_system_write": False,
    "production_deployment_claimed": False,
}
print("RESULT=PASS" if manifest.get("boundaries") == expected else "RESULT=FAIL")
PY
)"
if [[ "$boundary_result" == "RESULT=PASS" ]]; then
  pass "manifest records documentation-only and consumed-test boundaries"
else
  fail "manifest records documentation-only and consumed-test boundaries"
fi

echo
echo "=== Evidence hashes and deterministic interview manifest ==="
manifest_check="$(python scripts/build_phase5_interview_explanation.py --check 2>&1)"
printf '%s\n' "$manifest_check"
if [[ "$manifest_check" == *"PHASE5_INTERVIEW_EXPLANATION_MANIFEST=PASS"* ]]; then
  pass "interview bytes, source hashes, and committed manifest are deterministic"
else
  fail "interview bytes, source hashes, and committed manifest are deterministic"
fi

echo
echo "=== Interview-document safeguards ==="
documentation_result="$(python - <<'PY'
import re
from pathlib import Path

paths = (
    "docs/portfolio/three-minute-interview-explanation.md",
    "reports/phase5/interview_explanation_manifest.json",
    "scripts/audit_phase5_interview_explanation.sh",
    "scripts/build_phase5_interview_explanation.py",
    "tests/test_phase5_interview_explanation.py",
)
personal_prefix = "/" + "Users/"
personal_name = "liyou" + "ming"
stale_words = ("TO" + "DO", "Dra" + "ft", "Provi" + "sional")
personal = []
stale = []
for path in paths:
    text = Path(path).read_text(encoding="utf-8")
    if personal_prefix in text or personal_name in text.lower():
        personal.append(path)
    if any(re.search(rf"\b{word}\b", text) for word in stale_words):
        stale.append(path)
print("personal=" + " | ".join(personal))
print("stale=" + " | ".join(stale))
print("RESULT=PASS" if not personal and not stale else "RESULT=FAIL")
PY
)"
if [[ "$documentation_result" == *"RESULT=PASS"* ]]; then
  pass "Issue #44 files contain no personal path or stale placeholder language"
else
  fail "Issue #44 files contain no personal path or stale placeholder language"
  printf '%s\n' "$documentation_result"
fi

boundary_visibility="$(python - <<'PY'
from pathlib import Path

document = " ".join(
    Path("docs/portfolio/three-minute-interview-explanation.md")
    .read_text(encoding="utf-8")
    .split()
).lower()
required = (
    "it is a propensity model",
    "does not estimate whether marketing causes the purchase",
    "top 1% captured 161 of 551 future purchasers",
    "two of 16 rolling weeks were worse than logistic regression",
    "several bootstrap intervals included zero",
    "validation-to-test average precision also declined by 16.09%",
    "production-style batch pipeline",
    "not a live company production system",
    "post-label ap, lift, log loss, brier, campaign incrementality, and roi remain unavailable",
)
missing = [phrase for phrase in required if phrase not in document]
if missing:
    print("missing=" + " | ".join(missing))
    print("RESULT=FAIL")
else:
    print("RESULT=PASS")
PY
)"
if [[ "$boundary_visibility" == *"RESULT=PASS"* ]]; then
  pass "spoken result, uncertainty, causal, production, and monitoring boundaries remain visible"
else
  fail "spoken result, uncertainty, causal, production, and monitoring boundaries remain visible"
  printf '%s\n' "$boundary_visibility"
fi

echo
echo "=== Targeted tests ==="
if python -m pytest -q tests/test_phase5_interview_explanation.py; then
  pass "Issue #44 targeted tests pass"
else
  fail "Issue #44 targeted tests pass"
fi

echo
echo "=== Repository quality gate ==="
if bash scripts/quality_gate.sh; then
  pass "shared repository quality gate passes"
else
  fail "shared repository quality gate passes"
fi

if git diff --check "$BASE_COMMIT"..HEAD; then
  pass "committed Issue #44 diff has no whitespace errors"
else
  fail "committed Issue #44 diff has no whitespace errors"
fi

echo
echo "=== Final result ==="
printf 'FAILED_CHECKS=%s\n' "$FAILED_CHECKS"
if [[ "$FAILED_CHECKS" -eq 0 ]]; then
  echo "PHASE5_ISSUE44_AUDIT=PASS"
  exit 0
fi

echo "PHASE5_ISSUE44_AUDIT=FAIL"
exit 1
