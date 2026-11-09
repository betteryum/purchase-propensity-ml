from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
MAX_TRACKED_BYTES = 5 * 1024 * 1024
REQUIRED_PHASE5_FILES = {
    ".gitignore",
    "docs/phases/phase-5-evidence-map.md",
    "docs/phases/phase-5-repository-hygiene.md",
    "scripts/audit_phase5_repository_hygiene.sh",
    "tests/test_phase5_repository_hygiene.py",
}
FORBIDDEN_TRACKED_PREFIXES = (
    ".mlflow/",
    ".pytest_cache/",
    ".ruff_cache/",
    ".venv/",
    "artifacts/",
    "build/",
    "data/interim/",
    "data/processed/",
    "data/raw/",
    "dist/",
    "mlruns/",
    "venv/",
)
IGNORE_PROBES = (
    ".mlflow/probe",
    ".pytest_cache/probe",
    ".ruff_cache/probe",
    ".venv/probe",
    "artifacts/probe",
    "build/probe",
    "data/raw/probe.parquet",
    "dist/probe.whl",
    "mlruns/probe",
    "src/purchase_propensity/__pycache__/probe.pyc",
)
SECRET_PATTERNS = (
    re.compile(r"gh" + r"[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"github" + r"_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AK" + r"IA[0-9A-Z]{16}"),
    re.compile(r"AI" + r"za[0-9A-Za-z_-]{35}"),
    re.compile(r"-----BEGIN " + r"(?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)
PERSONAL_PATH_PATTERNS = (
    re.compile(r"/Users/" + r"[A-Za-z0-9._-]+/"),
    re.compile(r"/home/" + r"[A-Za-z0-9._-]+/"),
    re.compile(r"[A-Za-z]:\\Users\\" + r"[^\\]+\\"),
)


def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=REPOSITORY_ROOT,
        check=check,
        capture_output=True,
        text=True,
    )


def _tracked_paths() -> list[Path]:
    result = _git("ls-files", "-z")
    return [
        REPOSITORY_ROOT / relative_path
        for relative_path in result.stdout.split("\0")
        if relative_path
    ]


def _text_content(path: Path) -> str | None:
    if not path.is_file() or path.stat().st_size > MAX_TRACKED_BYTES:
        return None
    raw = path.read_bytes()
    if b"\0" in raw:
        return None
    return raw.decode("utf-8", errors="replace")


def test_phase5_hygiene_files_exist_before_commit() -> None:
    missing = sorted(
        relative_path
        for relative_path in REQUIRED_PHASE5_FILES
        if not (REPOSITORY_ROOT / relative_path).is_file()
    )
    assert missing == []


def test_runtime_and_local_data_roots_are_not_tracked() -> None:
    tracked = {
        path.relative_to(REPOSITORY_ROOT).as_posix() for path in _tracked_paths()
    }
    violations = sorted(
        path
        for path in tracked
        if any(path.startswith(prefix) for prefix in FORBIDDEN_TRACKED_PREFIXES)
    )
    assert violations == []


def test_runtime_and_local_data_paths_are_ignored() -> None:
    violations = []
    for probe_path in IGNORE_PROBES:
        result = _git("check-ignore", "-q", probe_path, check=False)
        if result.returncode != 0:
            violations.append(probe_path)
    assert violations == []


def test_no_tracked_file_reaches_portfolio_size_limit() -> None:
    violations = sorted(
        (
            path.relative_to(REPOSITORY_ROOT).as_posix(),
            path.stat().st_size,
        )
        for path in _tracked_paths()
        if path.is_file() and path.stat().st_size >= MAX_TRACKED_BYTES
    )
    assert violations == []


def test_no_obvious_secret_in_current_tracked_text() -> None:
    violations: list[tuple[str, str]] = []
    for path in _tracked_paths():
        content = _text_content(path)
        if content is None:
            continue
        for pattern in SECRET_PATTERNS:
            if pattern.search(content):
                violations.append(
                    (path.relative_to(REPOSITORY_ROOT).as_posix(), pattern.pattern)
                )
    assert violations == []


def test_no_personal_home_path_in_current_tracked_text() -> None:
    violations: list[tuple[str, str]] = []
    for path in _tracked_paths():
        content = _text_content(path)
        if content is None:
            continue
        for pattern in PERSONAL_PATH_PATTERNS:
            if pattern.search(content):
                violations.append(
                    (path.relative_to(REPOSITORY_ROOT).as_posix(), pattern.pattern)
                )
    assert violations == []


def test_evidence_map_preserves_locked_test_boundary() -> None:
    evidence_map = (REPOSITORY_ROOT / "docs/phases/phase-5-evidence-map.md").read_text(
        encoding="utf-8"
    )
    assert "2163929eb79444a3907508c54be514dc" in evidence_map
    assert "The test is consumed" in evidence_map
    assert "may not access" in evidence_map
    assert "Fully production deployed" in evidence_map
