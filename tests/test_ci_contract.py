from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "ci.yml"
QUALITY_GATE_PATH = ROOT / "scripts" / "quality_gate.sh"


def workflow_triggers(workflow: dict) -> dict:
    """Handle PyYAML 1.1 treating the unquoted YAML key `on` as boolean."""

    return workflow.get("on", workflow.get(True, {}))


def test_ci_workflow_has_safe_triggers_and_permissions() -> None:
    workflow = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    triggers = workflow_triggers(workflow)

    assert triggers["push"]["branches"] == ["main"]
    assert triggers["pull_request"]["branches"] == ["main"]
    assert "workflow_dispatch" in triggers
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["concurrency"]["cancel-in-progress"] is True


def test_ci_uses_python_311_and_the_shared_quality_gate() -> None:
    workflow = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    job = workflow["jobs"]["quality-gate"]
    steps = job["steps"]

    assert job["runs-on"] == "ubuntu-latest"
    assert job["timeout-minutes"] == 30
    setup = next(
        step for step in steps if step.get("uses") == "actions/setup-python@v5"
    )
    assert setup["with"]["python-version"] == "3.11"
    assert setup["with"]["cache"] == "pip"
    assert any(step.get("run") == "bash scripts/quality_gate.sh" for step in steps)


def test_local_and_ci_quality_gate_are_identical() -> None:
    script = QUALITY_GATE_PATH.read_text(encoding="utf-8")

    assert "set -euo pipefail" in script
    assert "ruff check --output-format=github ." in script
    assert "ruff format --check ." in script
    assert "pytest" in script
    assert script.index("ruff check") < script.index("ruff format")
    assert script.index("ruff format") < script.index("pytest")
    assert "--fix" not in script
    assert "QUALITY_GATE=PASS" in script
