from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT_ENV = "PURCHASE_PROPENSITY_PROJECT_ROOT"


def _is_project_root(path: Path) -> bool:
    return (
        (path / "pyproject.toml").is_file()
        and (path / "configs").is_dir()
        and (path / "src" / "purchase_propensity").is_dir()
    )


def project_root(start: str | Path | None = None) -> Path:
    """Resolve the application repository root without relying on package location."""

    configured = os.environ.get(PROJECT_ROOT_ENV)
    if configured:
        candidate = Path(configured).expanduser().resolve()
        if not _is_project_root(candidate):
            raise RuntimeError(
                f"{PROJECT_ROOT_ENV} does not identify a purchase-propensity checkout: "
                f"{candidate}"
            )
        return candidate

    origins = [Path(start).resolve() if start is not None else Path.cwd().resolve()]
    origins.append(Path(__file__).resolve().parent)

    visited: set[Path] = set()
    for origin in origins:
        for candidate in (origin, *origin.parents):
            if candidate in visited:
                continue
            visited.add(candidate)
            if _is_project_root(candidate):
                return candidate

    raise RuntimeError(
        "Could not locate the purchase-propensity repository root. "
        "Run the command from inside the checkout or set "
        f"{PROJECT_ROOT_ENV} to its absolute path."
    )
