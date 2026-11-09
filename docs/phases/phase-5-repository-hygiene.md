# Phase 5 Repository Hygiene Protocol

**Issue:** #41

**Scope:** Evidence and repository-hygiene guardrails for the portfolio release

## Purpose

The repository is private during this issue, but the eventual release is
intended to be public. This protocol establishes an early guardrail for tracked
data, credentials, runtime artifacts, personal paths, large blobs, and claim
traceability. Issue #47 must repeat the audit against the final release commit
before repository visibility changes.

## Checks

The repository guardrail verifies:

1. runtime artifacts and local data are ignored rather than tracked;
2. the current tracked tree contains no obvious credentials or private keys;
3. Git history contains no matching high-confidence secret pattern;
4. current tracked files and historical blobs stay below 5 MiB;
5. tracked text contains no personal home-directory path;
6. Phase 5 evidence and audit files are tracked;
7. Issue #41 remains open during final acceptance;
8. the exact HEAD has a successful GitHub Actions CI run;
9. local `main`, live `origin/main`, and the clean worktree agree;
10. the Phase 3 locked-test files and results are unchanged.

The scan is a repository-specific safety gate. It complements, but does not
replace, GitHub secret scanning or organizational security controls.

## Thresholds and Intentional Evidence

- Current tracked files at or above 5 MiB fail the audit.
- Historical Git blobs at or above 5 MiB fail the audit.
- Local `.mlflow/`, `artifacts/`, caches, environments, and generated model
  files may exist, but must remain ignored and untracked.
- The small tracked logs under `reports/phase4/` are accepted evidence from the
  clean-environment reproduction; they are not runtime log directories.
- `reports/phase4/clean_environment_freeze.txt` contains a temporary macOS
  build URI. It is retained as exact reproduction evidence and is not a user
  home-directory path.

## Authoritative References

- [GitHub secret scanning](https://docs.github.com/en/code-security/concepts/secret-security/secret-scanning)
  scans known credential formats across Git history.
- [GitHub large-file guidance](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
  recommends keeping large databases and artifacts outside ordinary Git
  history.
- [Git ignore documentation](https://git-scm.com/docs/gitignore) defines
  intentionally untracked paths; ignoring a path does not remove an object that
  is already tracked.
- [GitHub Actions secure-use guidance](https://docs.github.com/en/enterprise-cloud@latest/actions/reference/security/secure-use)
  recommends least-privilege workflow permissions. This repository's CI uses
  read-only repository content permission.

## Local Quality Gate

After applying Issue #41 changes:

```bash
bash -n scripts/audit_phase5_repository_hygiene.sh
bash scripts/quality_gate.sh
git diff --check
```

The new pytest checks are intentionally offline. They do not access BigQuery,
MLflow, production snapshots, or the locked test.

## Final Acceptance

After commit, push, and successful CI for the exact HEAD:

```bash
bash scripts/audit_phase5_repository_hygiene.sh
```

Acceptance requires:

```text
PHASE5_ISSUE41_AUDIT=PASS
FAILED_CHECKS=0
```

The audit must fail when CI is pending, the issue is closed, the worktree is
dirty, live `origin/main` differs, a required file is untracked, or a hygiene
check fails.

## Boundaries

Issue #41 does not:

- make the repository public;
- rewrite Git history;
- delete local MLflow or model artifacts;
- access the locked test;
- run BigQuery or MLflow operations;
- create a new model-performance conclusion;
- replace the final Issue #47 public-readiness audit.
