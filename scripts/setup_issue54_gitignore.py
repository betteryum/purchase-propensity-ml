from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GITIGNORE = ROOT / ".gitignore"
HEADER = "# Issue 54 local registration outputs"
ENTRIES = (
    "reports/metrics/deep_sensitivity_registry.json",
    "reports/metrics/deep_sensitivity_screening_decision.json",
)


def main() -> None:
    existing = GITIGNORE.read_text(encoding="utf-8") if GITIGNORE.exists() else ""
    lines = set(existing.splitlines())
    missing = [entry for entry in ENTRIES if entry not in lines]
    if not missing:
        print("Issue #54 generated paths are already ignored")
        return
    updated = existing.rstrip() + "\n\n" + "\n".join([HEADER, *missing]) + "\n"
    GITIGNORE.write_text(updated.lstrip("\n"), encoding="utf-8")
    print("Updated .gitignore for Issue #54 generated paths")


if __name__ == "__main__":
    main()
