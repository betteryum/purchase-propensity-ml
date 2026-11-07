from __future__ import annotations

from pathlib import Path

import pytest

from purchase_propensity.project_paths import PROJECT_ROOT_ENV, project_root


def make_checkout(path: Path) -> Path:
    (path / "configs").mkdir(parents=True)
    (path / "src" / "purchase_propensity").mkdir(parents=True)
    (path / "pyproject.toml").write_text(
        "[project]\nname = 'purchase-propensity-ml'\n",
        encoding="utf-8",
    )
    return path


def test_project_root_resolves_from_nested_working_path(tmp_path: Path) -> None:
    checkout = make_checkout(tmp_path / "checkout")
    nested = checkout / "reports" / "phase4"
    nested.mkdir(parents=True)
    assert project_root(nested) == checkout


def test_project_root_honors_explicit_environment_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = make_checkout(tmp_path / "checkout")
    monkeypatch.setenv(PROJECT_ROOT_ENV, str(checkout))
    assert project_root(tmp_path) == checkout


def test_project_root_rejects_invalid_environment_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(PROJECT_ROOT_ENV, str(tmp_path))
    with pytest.raises(RuntimeError, match=PROJECT_ROOT_ENV):
        project_root()


def test_source_modules_do_not_infer_root_from_installed_file_location() -> None:
    repository = project_root()
    offenders = []
    pattern = "Path(__file__).resolve().parents[3]"
    for path in (repository / "src" / "purchase_propensity").rglob("*.py"):
        if pattern in path.read_text(encoding="utf-8"):
            offenders.append(path.relative_to(repository).as_posix())
    assert offenders == []


def test_ci_uses_noneditable_installation() -> None:
    repository = project_root()
    workflow = (repository / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    assert 'pip install ".[dev,tree-lightgbm]"' in workflow
    assert 'pip install -e ".[dev,tree-lightgbm]"' not in workflow
