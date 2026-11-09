#!/usr/bin/env bash
set -u
set -o pipefail

BASE_COMMIT="b9170ff29456f315cab925f54b83e01afab6fad7"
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
  "docs/portfolio/model-card.md"
  "reports/phase5/model_card_manifest.json"
  "scripts/audit_phase5_model_card.sh"
  "scripts/build_phase5_model_card.py"
  "tests/test_phase5_model_card.py"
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
echo "=== Issue and CI state ==="
issue39_state="$(gh issue view 39 --repo "$REPOSITORY" --json state --jq '.state' 2>/dev/null || true)"
if [[ "$issue39_state" == "OPEN" ]]; then
  pass "Issue #39 remains open"
else
  fail "Issue #39 remains open"
fi

issue40_state="$(gh issue view 40 --repo "$REPOSITORY" --json state --jq '.state' 2>/dev/null || true)"
if [[ "$issue40_state" == "CLOSED" ]]; then
  pass "dependency Issue #40 remains closed"
else
  fail "dependency Issue #40 remains closed"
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
  pass "changes since the Issue #40 closeout stay inside Issue #39 scope"
else
  fail "changes since the Issue #40 closeout stay inside Issue #39 scope"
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

manifest = json.loads(Path("reports/phase5/model_card_manifest.json").read_text())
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
echo "=== Evidence hashes and deterministic manifest ==="
manifest_check="$(python scripts/build_phase5_model_card.py --check 2>&1)"
printf '%s\n' "$manifest_check"
if [[ "$manifest_check" == *"PHASE5_MODEL_CARD_MANIFEST=PASS"* ]]; then
  pass "source hashes and committed manifest are deterministic"
else
  fail "source hashes and committed manifest are deterministic"
fi

echo
echo "=== Documentation safeguards ==="
personal_path_result="$(python - <<'PY'
from pathlib import Path

paths = (
    "docs/portfolio/model-card.md",
    "reports/phase5/model_card_manifest.json",
    "scripts/audit_phase5_model_card.sh",
    "scripts/build_phase5_model_card.py",
    "tests/test_phase5_model_card.py",
)
personal_prefix = "/" + "Users/"
personal_name = "liyou" + "ming"
matches = []
for path in paths:
    text = Path(path).read_text(encoding="utf-8")
    if personal_prefix in text or personal_name in text.lower():
        matches.append(path)
print("matches=" + " | ".join(matches))
print("RESULT=PASS" if not matches else "RESULT=FAIL")
PY
)"
if [[ "$personal_path_result" == *"RESULT=PASS"* ]]; then
  pass "Issue #39 files contain no personal absolute path"
else
  fail "Issue #39 files contain no personal absolute path"
  printf '%s\n' "$personal_path_result"
fi

stale_status_result="$(python - <<'PY'
import re
from pathlib import Path

paths = (
    "docs/portfolio/model-card.md",
    "reports/phase5/model_card_manifest.json",
    "scripts/audit_phase5_model_card.sh",
    "scripts/build_phase5_model_card.py",
    "tests/test_phase5_model_card.py",
)
words = ("TO" + "DO", "Dra" + "ft", "Provi" + "sional")
matches = []
for path in paths:
    text = Path(path).read_text(encoding="utf-8")
    if any(re.search(rf"\b{word}\b", text) for word in words):
        matches.append(path)
print("matches=" + " | ".join(matches))
print("RESULT=PASS" if not matches else "RESULT=FAIL")
PY
)"
if [[ "$stale_status_result" == *"RESULT=PASS"* ]]; then
  pass "Issue #39 files contain no stale status language"
else
  fail "Issue #39 files contain no stale status language"
  printf '%s\n' "$stale_status_result"
fi

model_card_result="$(python - <<'PY'
from pathlib import Path

document = " ".join(Path("docs/portfolio/model-card.md").read_text().split()).lower()
required = (
    "propensity model, not an uplift or causal model",
    "supported use",
    "out-of-scope use",
    "raw and uncalibrated",
    "consumed final test cannot be reused as a promotion set",
    "pending_labels",
    "randomized campaign experiment",
    "trusted, hash-verified source",
    "does not establish privacy or fairness",
)
missing = [phrase for phrase in required if phrase not in document]
if missing:
    print("missing=" + " | ".join(missing))
    print("RESULT=FAIL")
else:
    print("RESULT=PASS")
PY
)"
if [[ "$model_card_result" == *"RESULT=PASS"* ]]; then
  pass "use, evidence, artifact, monitoring, and risk boundaries remain visible"
else
  fail "use, evidence, artifact, monitoring, and risk boundaries remain visible"
  printf '%s\n' "$model_card_result"
fi

echo
echo "=== Targeted tests ==="
if python -m pytest -q tests/test_phase5_model_card.py; then
  pass "Issue #39 targeted tests pass"
else
  fail "Issue #39 targeted tests pass"
fi

echo
echo "=== Repository quality gate ==="
if bash scripts/quality_gate.sh; then
  pass "shared repository quality gate passes"
else
  fail "shared repository quality gate passes"
fi

if git diff --check "$BASE_COMMIT"..HEAD; then
  pass "committed Issue #39 diff has no whitespace errors"
else
  fail "committed Issue #39 diff has no whitespace errors"
fi

echo
echo "=== Final result ==="
printf 'FAILED_CHECKS=%s\n' "$FAILED_CHECKS"
if [[ "$FAILED_CHECKS" -eq 0 ]]; then
  echo "PHASE5_ISSUE39_AUDIT=PASS"
  exit 0
fi

echo "PHASE5_ISSUE39_AUDIT=FAIL"
exit 1
