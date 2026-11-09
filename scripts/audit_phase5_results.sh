#!/usr/bin/env bash
set -uo pipefail

BASE_COMMIT="6b1f3fce6822b64ebf16b3ce1655452c87f6b045"
REPOSITORY="betteryum/purchase-propensity-ml"
FAILED_CHECKS=0

pass() {
  printf 'PASS: %s\n' "$1"
}

fail() {
  printf 'FAIL: %s\n' "$1"
  FAILED_CHECKS=$((FAILED_CHECKS + 1))
}

echo "=== Environment and repository state ==="
if [[ "${CONDA_DEFAULT_ENV:-}" == "purchase-propensity" ]]; then
  pass "conda environment is purchase-propensity"
else
  fail "conda environment is purchase-propensity (found ${CONDA_DEFAULT_ENV:-unset})"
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

HEAD_COMMIT="$(git rev-parse HEAD)"
printf 'HEAD=%s\n' "$HEAD_COMMIT"

if [[ -z "$(git status --porcelain)" ]]; then
  pass "worktree is clean"
else
  fail "worktree is clean"
  git status --short
fi

REMOTE_HEAD="$(git ls-remote origin refs/heads/main | awk '{print $1}')"
if [[ -n "$REMOTE_HEAD" && "$HEAD_COMMIT" == "$REMOTE_HEAD" ]]; then
  pass "HEAD equals live origin/main"
else
  fail "HEAD equals live origin/main"
  printf 'REMOTE_HEAD=%s\n' "${REMOTE_HEAD:-unavailable}"
fi

echo
echo "=== Issue and CI state ==="
if command -v gh >/dev/null 2>&1; then
  ISSUE_STATE="$(
    gh issue view 38 --repo "$REPOSITORY" --json state --jq '.state' 2>/dev/null
  )"
  if [[ "$ISSUE_STATE" == "OPEN" ]]; then
    pass "Issue #38 remains open"
  else
    fail "Issue #38 remains open (found ${ISSUE_STATE:-unavailable})"
  fi

  CI_RUN="$(
    gh run list \
      --repo "$REPOSITORY" \
      --commit "$HEAD_COMMIT" \
      --limit 20 \
      --json databaseId,status,conclusion,headSha \
      --jq ".[] | select(.headSha == \"$HEAD_COMMIT\" and .status == \"completed\" and .conclusion == \"success\") | .databaseId" \
      2>/dev/null | head -n 1
  )"
  if [[ -n "$CI_RUN" ]]; then
    pass "exact HEAD has a successful completed CI run ($CI_RUN)"
  else
    fail "exact HEAD has a successful completed CI run"
  fi
else
  fail "GitHub CLI is available for issue and CI checks"
fi

echo
echo "=== Required tracked files ==="
REQUIRED_FILES=(
  "docs/assets/results/bootstrap-uncertainty.svg"
  "docs/assets/results/rolling-weekly-lift-delta.svg"
  "docs/assets/results/validation-model-comparison.svg"
  "docs/portfolio/results-and-uncertainty.md"
  "reports/phase5/results_manifest.json"
  "scripts/audit_phase5_results.sh"
  "scripts/build_phase5_results.py"
  "tests/test_phase5_results.py"
)

for required_file in "${REQUIRED_FILES[@]}"; do
  if git ls-files --error-unmatch "$required_file" >/dev/null 2>&1; then
    pass "$required_file is tracked"
  else
    fail "$required_file is tracked"
  fi
done

echo
echo "=== Issue scope and locked-test boundary ==="
if UNEXPECTED_PATHS="$(
  git diff --name-only "$BASE_COMMIT..HEAD" | awk '
    /^docs\/assets\/results\// { next }
    $0 == "docs/portfolio/results-and-uncertainty.md" { next }
    $0 == "reports/phase5/results_manifest.json" { next }
    $0 == "scripts/audit_phase5_results.sh" { next }
    $0 == "scripts/build_phase5_results.py" { next }
    $0 == "tests/test_phase5_results.py" { next }
    { print }
  '
)"; then
  if [[ -z "$UNEXPECTED_PATHS" ]]; then
    pass "changes since the Issue #41 closeout stay inside Issue #38 scope"
  else
    fail "changes since the Issue #41 closeout stay inside Issue #38 scope"
    printf '%s\n' "$UNEXPECTED_PATHS"
  fi
else
  fail "Issue #38 scope query executes successfully"
fi

if git diff --quiet "$BASE_COMMIT..HEAD" -- \
  reports/final_test \
  reports/metrics \
  reports/phase3a \
  src/purchase_propensity; then
  pass "Phase 3, Phase 3A, and locked-test evidence are unchanged"
else
  fail "Phase 3, Phase 3A, and locked-test evidence are unchanged"
fi

if python - <<'PY'
import json
from pathlib import Path

manifest = json.loads(Path("reports/phase5/results_manifest.json").read_text())
assert manifest["test_accessed"] is False
assert manifest["evaluation_claim"] is False
assert manifest["locked_final_test"]["status"] == "consumed_once"
print("manifest_boundary=PASS")
PY
then
  pass "manifest records presentation-only and consumed-test boundaries"
else
  fail "manifest records presentation-only and consumed-test boundaries"
fi

echo
echo "=== Source hashes and deterministic figures ==="
if python - <<'PY'
import hashlib
import json
from pathlib import Path

manifest = json.loads(Path("reports/phase5/results_manifest.json").read_text())
for source in manifest["sources"]:
    path = Path(source["path"])
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != source["sha256"]:
        raise SystemExit(f"hash mismatch: {path}")
print(f"verified_source_hashes={len(manifest['sources'])}")
PY
then
  pass "all manifest source hashes match committed evidence"
else
  fail "all manifest source hashes match committed evidence"
fi

if python scripts/build_phase5_results.py --check; then
  pass "committed SVG figures match deterministic manifest output"
else
  fail "committed SVG figures match deterministic manifest output"
fi

echo
echo "=== Documentation safeguards ==="
if ! rg -n '/Users/[^/[:space:]]+/|/home/[^/[:space:]]+/' \
  docs/portfolio/results-and-uncertainty.md \
  reports/phase5/results_manifest.json \
  scripts/build_phase5_results.py \
  tests/test_phase5_results.py; then
  pass "Issue #38 files contain no personal absolute path"
else
  fail "Issue #38 files contain no personal absolute path"
fi

if ! rg -n -i '\b(TODO|TBD|Draft|Provisional)\b' \
  docs/portfolio/results-and-uncertainty.md \
  reports/phase5/results_manifest.json; then
  pass "published result artifacts contain no stale status language"
else
  fail "published result artifacts contain no stale status language"
fi

if rg -q 'propensity, not uplift' docs/portfolio/results-and-uncertainty.md && \
  rg -q 'interval includes zero' docs/portfolio/results-and-uncertainty.md && \
  rg -q '2 lower' docs/portfolio/results-and-uncertainty.md && \
  rg -q 'No mature production labels' docs/portfolio/results-and-uncertainty.md; then
  pass "required claim boundaries and unfavorable findings remain visible"
else
  fail "required claim boundaries and unfavorable findings remain visible"
fi

echo
echo "=== Targeted tests ==="
if python -m pytest tests/test_phase5_results.py -q; then
  pass "Issue #38 targeted tests pass"
else
  fail "Issue #38 targeted tests pass"
fi

echo
echo "=== Repository quality gate ==="
if bash scripts/quality_gate.sh; then
  pass "shared repository quality gate passes"
else
  fail "shared repository quality gate passes"
fi

if git diff --check "$BASE_COMMIT..HEAD"; then
  pass "committed Issue #38 diff has no whitespace errors"
else
  fail "committed Issue #38 diff has no whitespace errors"
fi

echo
echo "=== Final result ==="
printf 'FAILED_CHECKS=%d\n' "$FAILED_CHECKS"
if [[ "$FAILED_CHECKS" -eq 0 ]]; then
  echo "PHASE5_ISSUE38_AUDIT=PASS"
  exit 0
fi

echo "PHASE5_ISSUE38_AUDIT=FAIL"
exit 1
