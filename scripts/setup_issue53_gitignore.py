from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GITIGNORE = ROOT / ".gitignore"
HEADER = "# Kaggle remote-compute staging and downloaded evidence"
ENTRIES = (
    "kaggle_upload/",
    "kaggle_download/",
    "reports/metrics/ft_transformer_registry.json",
)


def main() -> None:
    existing = GITIGNORE.read_text(encoding="utf-8") if GITIGNORE.exists() else ""
    missing = [entry for entry in ENTRIES if entry not in existing.splitlines()]
    if not missing:
        print("Issue #53 generated paths are already ignored")
        return
    block = "\n".join([HEADER, *missing])
    updated = existing.rstrip() + "\n\n" + block + "\n"
    GITIGNORE.write_text(updated.lstrip("\n"), encoding="utf-8")
    print("Updated .gitignore for Issue #53 generated paths")


if __name__ == "__main__":
    main()
