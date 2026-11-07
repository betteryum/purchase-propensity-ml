from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "purchase_propensity"
OLD_ROOT = "ROOT = Path(__file__).resolve().parents[3]"
NEW_ROOT = "ROOT = project_root()"
IMPORT = "from purchase_propensity.project_paths import project_root"


def migrate_file(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    if OLD_ROOT not in text:
        return False
    if text.count(OLD_ROOT) != 1:
        raise RuntimeError(f"Unexpected ROOT declaration count: {path}")
    text = text.replace(OLD_ROOT, NEW_ROOT)
    if IMPORT not in text:
        root_position = text.index(NEW_ROOT)
        prefix = text[:root_position].rstrip()
        suffix = text[root_position:]
        text = f"{prefix}\n\n{IMPORT}\n\n\n{suffix}"
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    return True


def update_ci() -> None:
    workflow = ROOT / ".github" / "workflows" / "ci.yml"
    text = workflow.read_text(encoding="utf-8")
    editable = 'python -m pip install -e ".[dev,tree-lightgbm]"'
    installed = 'python -m pip install ".[dev,tree-lightgbm]"'
    if editable in text:
        workflow.write_text(text.replace(editable, installed), encoding="utf-8")
    elif installed not in text:
        raise RuntimeError(
            "CI installation command does not match the expected contract."
        )


def update_reproduction_document() -> None:
    document = ROOT / "docs" / "phases" / "phase-4-clean-environment-reproduction.md"
    text = document.read_text(encoding="utf-8")
    heading = "## Portability finding"
    if heading in text:
        return
    section = """
## Portability finding

The first clean run detected that repository assets were resolved relative to
the installed module location. Editable installs had masked this behavior.
Incident 0003 records the failure and remediation. The accepted reproduction
must run only after the shared project-root resolver and non-editable CI
installation pass.

"""
    marker = "## Evidence"
    if marker not in text:
        raise RuntimeError(
            "Could not locate the evidence section in the reproduction doc."
        )
    document.write_text(text.replace(marker, f"{section}{marker}"), encoding="utf-8")


def main() -> None:
    changed = [path for path in SOURCE.rglob("*.py") if migrate_file(path)]
    if not changed:
        print("No module-relative ROOT declarations required migration.")
    else:
        print(f"Migrated {len(changed)} source modules:")
        for path in changed:
            print(f"- {path.relative_to(ROOT)}")
    update_ci()
    update_reproduction_document()
    print("CI now uses a non-editable project installation.")


if __name__ == "__main__":
    main()
