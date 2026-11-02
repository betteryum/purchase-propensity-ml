from __future__ import annotations

import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MILESTONE = "Phase 3A — Robustness & Uncertainty Audit"
DESCRIPTION = (
    "Retrospective validation-only robustness audits. The Phase 3 final model "
    "and one-time test result are immutable; test access is forbidden."
)
ISSUES = (
    (
        "Run purged rolling-origin temporal backtest",
        ROOT / "docs/issues/phase-3a/01-rolling-origin-backtest.md",
    ),
    (
        "Audit fixed R4 random-seed stability",
        ROOT / "docs/issues/phase-3a/02-r4-seed-stability.md",
    ),
    (
        "Quantify paired model uncertainty with visitor-cluster bootstrap",
        ROOT / "docs/issues/phase-3a/03-cluster-bootstrap.md",
    ),
    (
        "Audit predefined validation slices",
        ROOT / "docs/issues/phase-3a/04-validation-slices.md",
    ),
)


def gh(*arguments: str) -> str:
    return subprocess.run(
        ["gh", *arguments],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()


def api_json(endpoint: str, *arguments: str) -> object:
    output = gh("api", endpoint, *arguments)
    return json.loads(output) if output else None


def ensure_milestone(repository: str) -> int:
    milestones = api_json(
        f"repos/{repository}/milestones?state=all&per_page=100"
    )
    matches = [row for row in milestones if row["title"] == MILESTONE]
    if len(matches) > 1:
        raise RuntimeError(f"Multiple milestones named {MILESTONE!r}.")
    if matches:
        milestone = matches[0]
        if milestone["state"] == "closed":
            milestone = api_json(
                f"repos/{repository}/milestones/{milestone['number']}",
                "--method",
                "PATCH",
                "-f",
                "state=open",
                "-f",
                f"description={DESCRIPTION}",
            )
        print(f"Keeping milestone #{milestone['number']}: {MILESTONE}")
        return int(milestone["number"])
    milestone = api_json(
        f"repos/{repository}/milestones",
        "--method",
        "POST",
        "-f",
        f"title={MILESTONE}",
        "-f",
        f"description={DESCRIPTION}",
    )
    print(f"Created milestone #{milestone['number']}: {MILESTONE}")
    return int(milestone["number"])


def ensure_issues(repository: str) -> None:
    existing = json.loads(
        gh(
            "issue",
            "list",
            "--repo",
            repository,
            "--state",
            "all",
            "--limit",
            "300",
            "--json",
            "number,title,url",
        )
    )
    by_title = {row["title"]: row for row in existing}
    for title, body in ISSUES:
        if not body.exists():
            raise FileNotFoundError(body)
        if title in by_title:
            issue = by_title[title]
            gh(
                "issue",
                "edit",
                str(issue["number"]),
                "--repo",
                repository,
                "--milestone",
                MILESTONE,
                "--body-file",
                str(body),
            )
            print(f"Updated #{issue['number']}: {issue['url']}")
        else:
            url = gh(
                "issue",
                "create",
                "--repo",
                repository,
                "--title",
                title,
                "--milestone",
                MILESTONE,
                "--body-file",
                str(body),
            )
            print(f"Created: {url}")


def main() -> None:
    gh("auth", "status")
    repository = gh("repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner")
    print(f"Repository: {repository}")
    ensure_milestone(repository)
    ensure_issues(repository)
    print("Phase 3A milestone and issue definitions are synchronized.")


if __name__ == "__main__":
    main()
