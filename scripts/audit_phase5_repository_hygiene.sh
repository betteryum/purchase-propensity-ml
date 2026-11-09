#!/usr/bin/env bash
set -uo pipefail

repository_root="$(git rev-parse --show-toplevel)"
cd "$repository_root"

readonly expected_environment="purchase-propensity"
readonly expected_branch="main"
readonly repository="betteryum/purchase-propensity-ml"
readonly issue_number="41"
readonly phase4_closeout_commit="ee575f6a587d3209cbdaee1a06e5a92da08b7100"
readonly max_blob_bytes=$((5 * 1024 * 1024))

failed_checks=0

pass_check() {
  printf 'PASS: %s\n' "$1"
}

fail_check() {
  printf 'FAIL: %s\n' "$1"
  failed_checks=$((failed_checks + 1))
}

section() {
  printf '\n=== %s ===\n' "$1"
}

section "Environment and repository state"

if [[ "${CONDA_DEFAULT_ENV:-}" == "$expected_environment" ]]; then
  pass_check "conda environment is $expected_environment"
else
  fail_check "expected conda environment $expected_environment; found ${CONDA_DEFAULT_ENV:-<unset>}"
fi

current_branch="$(git branch --show-current)"
if [[ "$current_branch" == "$expected_branch" ]]; then
  pass_check "branch is $expected_branch"
else
  fail_check "expected branch $expected_branch; found ${current_branch:-<detached>}"
fi

head_sha="$(git rev-parse HEAD)"
printf 'HEAD=%s\n' "$head_sha"

worktree_status="$(git status --porcelain=v1 --untracked-files=all)"
if [[ -z "$worktree_status" ]]; then
  pass_check "worktree is clean"
else
  fail_check "worktree is not clean"
  printf '%s\n' "$worktree_status"
fi

live_origin_main="$(git ls-remote --heads origin refs/heads/main | awk 'NR == 1 {print $1}')"
if [[ -n "$live_origin_main" && "$head_sha" == "$live_origin_main" ]]; then
  pass_check "HEAD equals live origin/main"
else
  fail_check "HEAD does not equal live origin/main"
  printf 'LIVE_ORIGIN_MAIN=%s\n' "${live_origin_main:-<unavailable>}"
fi

section "Issue and CI state"

issue_state="$(
  gh issue view "$issue_number" \
    --repo "$repository" \
    --json state \
    --jq '.state' 2>/dev/null || true
)"
if [[ "$issue_state" == "OPEN" ]]; then
  pass_check "Issue #$issue_number remains open"
else
  fail_check "Issue #$issue_number must remain open during audit"
fi

ci_success_count="$(
  gh run list \
    --repo "$repository" \
    --commit "$head_sha" \
    --limit 20 \
    --json status,conclusion,headSha \
    --jq '[.[] | select(.headSha == "'"$head_sha"'" and .status == "completed" and .conclusion == "success")] | length' \
    2>/dev/null || printf '0'
)"
if [[ "$ci_success_count" =~ ^[0-9]+$ ]] && ((ci_success_count >= 1)); then
  pass_check "exact HEAD has a successful completed CI run"
else
  fail_check "exact HEAD does not yet have a successful completed CI run"
fi

section "Issue scope and locked-test boundary"

allowed_changed_paths="$(
  git diff --name-only "$phase4_closeout_commit..HEAD" | sort
)"
unexpected_changed_paths="$(
  printf '%s\n' "$allowed_changed_paths" |
    grep -Ev '^$|^\.gitignore$|^docs/phases/phase-5-evidence-map\.md$|^docs/phases/phase-5-repository-hygiene\.md$|^scripts/audit_phase5_repository_hygiene\.sh$|^tests/test_phase5_repository_hygiene\.py$' || true
)"
if [[ -z "$unexpected_changed_paths" ]]; then
  pass_check "changes since Phase 4 closeout stay inside Issue #41 scope"
else
  fail_check "unexpected paths changed since Phase 4 closeout"
  printf '%s\n' "$unexpected_changed_paths"
fi

if git diff --quiet "$phase4_closeout_commit..HEAD" -- \
  configs/phase3_final_test.yaml \
  reports/final_test \
  src/purchase_propensity/experiments/locked_final_test.py; then
  pass_check "locked-test configuration, evidence, and implementation are unchanged"
else
  fail_check "locked-test paths changed"
fi

section "Required tracked files"

required_files=(
  ".gitignore"
  "docs/phases/phase-5-evidence-map.md"
  "docs/phases/phase-5-repository-hygiene.md"
  "scripts/audit_phase5_repository_hygiene.sh"
  "tests/test_phase5_repository_hygiene.py"
)
for required_file in "${required_files[@]}"; do
  if git ls-files --error-unmatch "$required_file" >/dev/null 2>&1; then
    pass_check "$required_file is tracked"
  else
    fail_check "$required_file is not tracked"
  fi
done

section "Ignore contract"

ignore_probes=(
  ".mlflow/probe"
  ".pytest_cache/probe"
  ".ruff_cache/probe"
  ".venv/probe"
  "artifacts/probe"
  "build/probe"
  "data/raw/probe.parquet"
  "dist/probe.whl"
  "mlruns/probe"
  "src/purchase_propensity/__pycache__/probe.pyc"
)
for probe_path in "${ignore_probes[@]}"; do
  if git check-ignore -q "$probe_path"; then
    pass_check "$probe_path is ignored"
  else
    fail_check "$probe_path is not ignored"
  fi
done

section "Tracked runtime paths"

tracked_runtime_paths="$(
  git ls-files |
    grep -E '^(\.mlflow|\.pytest_cache|\.ruff_cache|\.venv|artifacts|build|data/(raw|interim|processed)|dist|mlruns|venv)/' || true
)"
if [[ -z "$tracked_runtime_paths" ]]; then
  pass_check "no runtime, local-data, environment, or build directory is tracked"
else
  fail_check "runtime or local-data paths are tracked"
  printf '%s\n' "$tracked_runtime_paths"
fi

section "Current tracked file sizes"

large_tracked_files=""
while IFS= read -r -d '' tracked_file; do
  [[ -f "$tracked_file" ]] || continue
  tracked_size="$(wc -c <"$tracked_file" | tr -d ' ')"
  if ((tracked_size >= max_blob_bytes)); then
    large_tracked_files+="${tracked_size} ${tracked_file}"$'\n'
  fi
done < <(git ls-files -z)

if [[ -z "$large_tracked_files" ]]; then
  pass_check "no current tracked file reaches 5 MiB"
else
  fail_check "current tracked files reach or exceed 5 MiB"
  printf '%s' "$large_tracked_files"
fi

section "Historical blob sizes"

large_history_blobs="$(
  git rev-list --objects --all |
    git cat-file --batch-check='%(objecttype) %(objectsize) %(objectname) %(rest)' |
    awk -v limit="$max_blob_bytes" '$1 == "blob" && $2 >= limit {print}' || true
)"
if [[ -z "$large_history_blobs" ]]; then
  pass_check "no historical Git blob reaches 5 MiB"
else
  fail_check "historical Git blobs reach or exceed 5 MiB"
  printf '%s\n' "$large_history_blobs"
fi

section "Current and historical secret patterns"

secret_patterns=(
  'gh''[pousr]_[A-Za-z0-9]{20,}'
  'github''_pat_[A-Za-z0-9_]{20,}'
  'AK''IA[0-9A-Z]{16}'
  'AI''za[0-9A-Za-z_-]{35}'
  '-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----'
)

for secret_pattern in "${secret_patterns[@]}"; do
  current_matches="$(git grep -nI -E "$secret_pattern" -- . 2>/dev/null || true)"
  if [[ -z "$current_matches" ]]; then
    pass_check "current tree has no match for a high-confidence secret pattern"
  else
    fail_check "current tree contains a high-confidence secret-pattern match"
    printf '%s\n' "$current_matches"
  fi

  historical_matches="$(
    git log --all --format='%H' -G"$secret_pattern" -- . 2>/dev/null | sort -u || true
  )"
  if [[ -z "$historical_matches" ]]; then
    pass_check "history has no match for a high-confidence secret pattern"
  else
    fail_check "history contains a high-confidence secret-pattern match"
    printf '%s\n' "$historical_matches"
  fi
done

section "Personal paths"

personal_path_pattern='/Users/''[A-Za-z0-9._-]+/|/home/''[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\''[^\\]+\\'
personal_path_matches="$(
  git grep -nI -E "$personal_path_pattern" -- . 2>/dev/null || true
)"
if [[ -z "$personal_path_matches" ]]; then
  pass_check "current tracked text contains no personal home-directory path"
else
  fail_check "current tracked text contains a personal home-directory path"
  printf '%s\n' "$personal_path_matches"
fi

section "Repository quality gate"

if bash scripts/quality_gate.sh; then
  pass_check "shared repository quality gate passes"
else
  fail_check "shared repository quality gate fails"
fi

if git diff --check "$phase4_closeout_commit..HEAD"; then
  pass_check "committed Issue #41 diff has no whitespace errors"
else
  fail_check "committed Issue #41 diff has whitespace errors"
fi

section "Final result"

printf 'FAILED_CHECKS=%s\n' "$failed_checks"
if ((failed_checks == 0)); then
  printf 'PHASE5_ISSUE41_AUDIT=PASS\n'
  exit 0
fi

printf 'PHASE5_ISSUE41_AUDIT=FAIL\n'
exit 1
