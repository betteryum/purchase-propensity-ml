from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GITIGNORE = ROOT / ".gitignore"
ENTRIES = [
    "reports/metrics/calibration_registry.json",
    "reports/metrics/calibration_decision.json",
]


def main() -> None:
    existing = GITIGNORE.read_text(encoding="utf-8") if GITIGNORE.exists() else ""
    lines = existing.splitlines()
    changed = False
    for entry in ENTRIES:
        if entry not in lines:
            lines.append(entry)
            changed = True
    if changed:
        GITIGNORE.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        print("Updated .gitignore for Issue #24 runtime evidence.")
    else:
        print("Issue #24 runtime evidence is already ignored.")


if __name__ == "__main__":
    main()
