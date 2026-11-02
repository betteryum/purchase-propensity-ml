from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GITIGNORE = ROOT / ".gitignore"
ENTRIES = (
    "reports/metrics/observation_window_registry.json",
    "reports/metrics/observation_window_decision.json",
)


def main() -> None:
    existing = GITIGNORE.read_text(encoding="utf-8") if GITIGNORE.exists() else ""
    lines = set(existing.splitlines())
    missing = [entry for entry in ENTRIES if entry not in lines]
    if not missing:
        print("Issue #23 generated paths are already ignored")
        return
    block = "\n".join(["# Issue 23 generated registration outputs", *missing])
    GITIGNORE.write_text(existing.rstrip() + "\n\n" + block + "\n", encoding="utf-8")
    print("Updated .gitignore for Issue #23 generated paths")


if __name__ == "__main__":
    main()
