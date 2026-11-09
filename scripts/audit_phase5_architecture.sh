#!/usr/bin/env bash
set -uo pipefail

repository_root="$(git rev-parse --show-toplevel 2>/dev/null || true)"
if [[ -z "$repository_root" ]]; then
  echo "FAIL: current directory is not inside a Git repository"
  echo "FAILED_CHECKS=1"
  echo "PHASE5_ISSUE37_AUDIT=FAIL"
  exit 1
fi
cd "$repository_root"

readonly base_commit="35b546973a59417a8b21403a64e9c7a549a701b9"
readonly expected_repository="betteryum/purchase-propensity-ml"
failures=0

pass() {
  echo "PASS: $1"
}

fail() {
  echo "FAIL: $1"
  failures=$((failures + 1))
}

echo "=== Environment and repository state ==="
if [[ "${CONDA_DEFAULT_ENV:-}" == "purchase-propensity" ]]; then
  pass "conda environment is purchase-propensity"
else
  fail "conda environment is purchase-propensity (found ${CONDA_DEFAULT_ENV:-unset})"
fi

python_version="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)"
if [[ "$python_version" == "3.11" ]]; then
  pass "Python major/minor version is 3.11"
else
  fail "Python major/minor version is 3.11 (found ${python_version:-unavailable})"
fi

branch="$(git branch --show-current)"
if [[ "$branch" == "main" ]]; then
  pass "branch is main"
else
  fail "branch is main (found ${branch:-detached})"
fi

head_sha="$(git rev-parse HEAD)"
echo "HEAD=$head_sha"
if [[ -z "$(git status --short)" ]]; then
  pass "worktree is clean"
else
  fail "worktree is clean"
  git status --short
fi

if git fetch --quiet origin main; then
  origin_sha="$(git rev-parse origin/main)"
  if [[ "$head_sha" == "$origin_sha" ]]; then
    pass "HEAD equals live origin/main"
  else
    fail "HEAD equals live origin/main (origin/main=$origin_sha)"
  fi
else
  fail "origin/main can be fetched"
fi

echo
echo "=== Issue and CI state ==="
if command -v gh >/dev/null 2>&1; then
  issue_state="$(gh issue view 37 --repo "$expected_repository" --json state --jq '.state' 2>/dev/null || true)"
  if [[ "$issue_state" == "OPEN" ]]; then
    pass "Issue #37 remains open"
  else
    fail "Issue #37 remains open (found ${issue_state:-unavailable})"
  fi

  ci_json="$(gh run list \
    --repo "$expected_repository" \
    --commit "$head_sha" \
    --workflow CI \
    --limit 20 \
    --json databaseId,status,conclusion,headSha 2>/dev/null || true)"
  ci_result="$(CI_JSON="$ci_json" HEAD_SHA="$head_sha" python - <<'PY'
import json
import os

try:
    runs = json.loads(os.environ.get("CI_JSON", "[]"))
except json.JSONDecodeError:
    runs = []
matching = [
    run
    for run in runs
    if run.get("headSha") == os.environ["HEAD_SHA"]
    and run.get("status") == "completed"
    and run.get("conclusion") == "success"
]
if matching:
    print(matching[0]["databaseId"])
PY
)"
  if [[ -n "$ci_result" ]]; then
    pass "exact HEAD has a successful completed CI run ($ci_result)"
  else
    fail "exact HEAD has a successful completed CI run"
  fi
else
  fail "GitHub CLI is installed for issue and CI verification"
fi

echo
echo "=== Required tracked files ==="
required_files=(
  "docs/assets/architecture/batch-system-architecture.svg"
  "docs/assets/architecture/engineering-assurance.svg"
  "docs/assets/architecture/evaluation-governance.svg"
  "docs/portfolio/architecture.md"
  "reports/phase5/architecture_manifest.json"
  "scripts/audit_phase5_architecture.sh"
  "scripts/build_phase5_architecture.py"
  "tests/test_phase5_architecture.py"
)
for path in "${required_files[@]}"; do
  if git ls-files --error-unmatch "$path" >/dev/null 2>&1; then
    pass "$path is tracked"
  else
    fail "$path is tracked"
  fi
done

echo
echo "=== Issue scope and locked-test boundary ==="
unexpected=""
while IFS= read -r path; do
  case "$path" in
    docs/assets/architecture/batch-system-architecture.svg | \
      docs/assets/architecture/engineering-assurance.svg | \
      docs/assets/architecture/evaluation-governance.svg | \
      docs/portfolio/architecture.md | \
      reports/phase5/architecture_manifest.json | \
      scripts/audit_phase5_architecture.sh | \
      scripts/build_phase5_architecture.py | \
      tests/test_phase5_architecture.py)
      ;;
    *)
      unexpected+="${path}"$'\n'
      ;;
  esac
done < <(git diff --name-only "$base_commit..HEAD")
if [[ -z "$unexpected" ]]; then
  pass "changes since the Issue #38 closeout stay inside Issue #37 scope"
else
  fail "changes since the Issue #38 closeout stay inside Issue #37 scope"
  printf '%s' "$unexpected"
fi

locked_paths=(
  "configs/phase3_final_test.yaml"
  "src/purchase_propensity/evaluation/run_locked_final_test.py"
  "src/purchase_propensity/evaluation/validate_locked_final_test.py"
  "tests/test_locked_final_test.py"
  "reports/phase3/final_test_receipt.json"
  "reports/phase3/final_test_results.json"
)
if git diff --quiet "$base_commit..HEAD" -- "${locked_paths[@]}"; then
  pass "locked-test configuration, implementation, tests, and evidence are unchanged"
else
  fail "locked-test configuration, implementation, tests, and evidence are unchanged"
  git diff --name-only "$base_commit..HEAD" -- "${locked_paths[@]}"
fi

boundary_result="$(python - <<'PY'
import json
from pathlib import Path

manifest = json.loads(Path("reports/phase5/architecture_manifest.json").read_text())
expected = {
    "test_accessed": False,
    "model_changed": False,
    "features_changed": False,
    "evaluation_claim_added": False,
    "external_system_write": False,
    "production_deployment_claimed": False,
}
print("PASS" if manifest.get("boundaries") == expected else "FAIL")
PY
)"
if [[ "$boundary_result" == "PASS" ]]; then
  pass "manifest records presentation-only and consumed-test boundaries"
else
  fail "manifest records presentation-only and consumed-test boundaries"
fi

echo
echo "=== Evidence hashes and deterministic figures ==="
hash_result="$(python - <<'PY'
import hashlib
import json
from pathlib import Path

manifest = json.loads(Path("reports/phase5/architecture_manifest.json").read_text())
errors = []
for relative, expected in manifest["source_hashes"].items():
    path = Path(relative)
    if not path.is_file():
        errors.append(f"missing {relative}")
        continue
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        errors.append(f"hash mismatch {relative}")
if errors:
    print("\n".join(errors))
    print("RESULT=FAIL")
else:
    print(f"verified_source_hashes={len(manifest['source_hashes'])}")
    print("RESULT=PASS")
PY
)"
printf '%s\n' "$hash_result"
if [[ "$hash_result" == *"RESULT=PASS"* ]]; then
  pass "all manifest source hashes match committed evidence"
else
  fail "all manifest source hashes match committed evidence"
fi

if python scripts/build_phase5_architecture.py --check; then
  pass "committed diagrams and manifest match deterministic generation"
else
  fail "committed diagrams and manifest match deterministic generation"
fi

echo
echo "=== Documentation safeguards ==="
published_files=(
  "docs/portfolio/architecture.md"
  "reports/phase5/architecture_manifest.json"
  "docs/assets/architecture/batch-system-architecture.svg"
  "docs/assets/architecture/engineering-assurance.svg"
  "docs/assets/architecture/evaluation-governance.svg"
)
if rg -n '/(Users|home)/[^/[:space:]]+/' "${published_files[@]}"; then
  fail "published architecture artifacts contain no personal absolute path"
else
  pass "published architecture artifacts contain no personal absolute path"
fi

if rg -ni '\b(TODO|TBD|Draft|Provisional)\b' "${published_files[@]}"; then
  fail "published architecture artifacts contain no stale status language"
else
  pass "published architecture artifacts contain no stale status language"
fi

boundary_visibility="$(python - <<'PY'
from pathlib import Path

document = " ".join(
    Path("docs/portfolio/architecture.md").read_text(encoding="utf-8").split()
)
required = (
    "production-style batch pipeline",
    "not a claim that a company is running it as a production service",
    "pending_labels",
    "future-only",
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
  pass "scope, monitoring, and future-only boundaries remain visible"
else
  fail "scope, monitoring, and future-only boundaries remain visible"
  printf '%s\n' "$boundary_visibility"
fi

echo
echo "=== Targeted tests ==="
if python -m pytest tests/test_phase5_architecture.py; then
  pass "Issue #37 targeted tests pass"
else
  fail "Issue #37 targeted tests pass"
fi

echo
echo "=== Repository quality gate ==="
if bash scripts/quality_gate.sh; then
  pass "shared repository quality gate passes"
else
  fail "shared repository quality gate passes"
fi

if git diff --check "$base_commit..HEAD"; then
  pass "committed Issue #37 diff has no whitespace errors"
else
  fail "committed Issue #37 diff has no whitespace errors"
fi

echo
echo "=== Final result ==="
echo "FAILED_CHECKS=$failures"
if [[ "$failures" -eq 0 ]]; then
  echo "PHASE5_ISSUE37_AUDIT=PASS"
  exit 0
fi
echo "PHASE5_ISSUE37_AUDIT=FAIL"
exit 1
