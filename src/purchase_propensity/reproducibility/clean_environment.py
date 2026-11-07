from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import yaml

from purchase_propensity.deployment.artifact import file_sha256
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import configure_tracking, git_metadata

ROOT = project_root()
DEFAULT_CONFIG = ROOT / "configs" / "phase4_reproduction.yaml"
PROTOCOL = "phase4-clean-environment-v1"


def read_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError("Reproduction configuration must be a mapping.")
    if config.get("version") != PROTOCOL or config.get("issue") != 35:
        raise ValueError("Unexpected clean-environment protocol or issue number.")
    return config


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def command_output(command: list[str], cwd: Path) -> str:
    return subprocess.check_output(command, cwd=cwd, text=True).strip()


def sanitized_environment(forbidden: list[str]) -> tuple[dict[str, str], list[str]]:
    environment = os.environ.copy()
    removed: list[str] = []
    for name in forbidden:
        if name in environment:
            removed.append(name)
            environment.pop(name)
    environment["PYTHONNOUSERSITE"] = "1"
    environment["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    return environment, sorted(removed)


def run_and_tee(
    command: list[str],
    *,
    cwd: Path,
    environment: dict[str, str],
    log_path: Path,
) -> str:
    print(f"$ {' '.join(command)}")
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines: list[str] = []
    if process.stdout is None:
        raise RuntimeError("Subprocess output pipe was not created.")
    for line in process.stdout:
        print(line, end="")
        lines.append(line)
    return_code = process.wait()
    output = "".join(lines)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(output, encoding="utf-8")
    if return_code != 0:
        raise RuntimeError(
            f"Command failed with status {return_code}: {' '.join(command)}"
        )
    return output


def parse_passed_tests(output: str) -> int:
    matches = re.findall(r"(?:^|\s)(\d+) passed(?:,|\s|$)", output)
    if not matches:
        raise ValueError("Could not find a pytest passed-test count in command output.")
    return int(matches[-1])


def ensure_remote_contains_commit(remote: str, commit: str) -> None:
    subprocess.run(
        ["git", "fetch", remote, commit],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    remote_commit = command_output(["git", "rev-parse", "FETCH_HEAD"], ROOT)
    if remote_commit != commit:
        raise RuntimeError("The clean-environment commit is not available remotely.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the Phase 4 package in a fresh clone and venv."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tracking-uri", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = read_config(config_path)
    git = git_metadata(ROOT)
    if config["source"]["require_clean_git"] and git["git.dirty"] != "false":
        raise RuntimeError(
            "Final Issue #35 evidence requires a clean Git worktree. "
            "Commit and push the implementation first."
        )
    if git["git.branch"] != config["source"]["required_branch"]:
        raise RuntimeError("Clean reproduction must start from the main branch.")

    remote = config["source"]["remote"]
    source_commit = git["git.commit"]
    ensure_remote_contains_commit(remote, source_commit)
    remote_url = command_output(["git", "remote", "get-url", remote], ROOT)
    started = datetime.now(UTC)

    output_config = config["outputs"]
    report_path = ROOT / output_config["report_path"]
    receipt_path = ROOT / output_config["receipt_path"]
    freeze_path = ROOT / output_config["freeze_path"]
    quality_log_path = ROOT / output_config["quality_log_path"]
    integration_log_path = ROOT / output_config["integration_log_path"]

    forbidden_environment = config["environment"]["forbidden_environment_variables"]
    environment, removed_environment = sanitized_environment(forbidden_environment)

    with tempfile.TemporaryDirectory(prefix="purchase-propensity-issue35-") as raw:
        workspace = Path(raw)
        clone = workspace / "repository"
        venv = workspace / "venv"
        install_report = workspace / "pip-install-report.json"
        wheelhouse = workspace / "wheelhouse"
        setup_log = workspace / "setup.log"

        run_and_tee(
            ["git", "clone", "--no-checkout", remote_url, str(clone)],
            cwd=workspace,
            environment=environment,
            log_path=setup_log,
        )
        run_and_tee(
            ["git", "checkout", "--detach", source_commit],
            cwd=clone,
            environment=environment,
            log_path=setup_log,
        )
        checked_out = command_output(["git", "rev-parse", "HEAD"], clone)
        if checked_out != source_commit:
            raise RuntimeError("Fresh clone did not check out the requested commit.")
        initial_status = command_output(["git", "status", "--short"], clone)
        if initial_status:
            raise RuntimeError("Fresh clone was unexpectedly dirty before setup.")

        forbidden_paths = config["environment"]["forbidden_clone_paths"]
        present_forbidden = [
            value for value in forbidden_paths if (clone / value).exists()
        ]
        if present_forbidden:
            raise RuntimeError(
                f"Fresh clone contains forbidden runtime paths: {present_forbidden}"
            )

        run_and_tee(
            [sys.executable, "-m", "venv", str(venv)],
            cwd=clone,
            environment=environment,
            log_path=setup_log,
        )
        clean_python = venv / "bin" / "python"
        if not clean_python.exists():
            clean_python = venv / "Scripts" / "python.exe"
        environment["PATH"] = (
            f"{clean_python.parent}{os.pathsep}{environment.get('PATH', '')}"
        )
        run_and_tee(
            [str(clean_python), "-m", "pip", "install", "--upgrade", "pip"],
            cwd=clone,
            environment=environment,
            log_path=setup_log,
        )
        install_spec = config["environment"]["install_spec"]
        run_and_tee(
            [
                str(clean_python),
                "-m",
                "pip",
                "install",
                "--report",
                str(install_report),
                install_spec,
            ],
            cwd=clone,
            environment=environment,
            log_path=setup_log,
        )
        wheelhouse.mkdir()
        run_and_tee(
            [
                str(clean_python),
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--wheel-dir",
                str(wheelhouse),
                ".",
            ],
            cwd=clone,
            environment=environment,
            log_path=setup_log,
        )
        wheels = sorted(wheelhouse.glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"Expected one project wheel, found {len(wheels)}.")
        wheel = wheels[0]

        clean_version = command_output(
            [
                str(clean_python),
                "-c",
                "import platform; print(platform.python_version())",
            ],
            clone,
        )
        expected_python = config["environment"]["python_major_minor"]
        if not clean_version.startswith(f"{expected_python}."):
            raise RuntimeError(
                f"Clean Python differs: {clean_version} does not match {expected_python}."
            )
        package_location = command_output(
            [
                str(clean_python),
                "-c",
                (
                    "import pathlib, purchase_propensity; "
                    "print(pathlib.Path(purchase_propensity.__file__).resolve())"
                ),
            ],
            clone,
        )
        if str(venv.resolve()) not in package_location:
            raise RuntimeError(
                "Project was not imported from the isolated environment."
            )

        quality_command = [
            str(clean_python) if value == "python" else value
            for value in config["commands"]["quality_gate"]
        ]
        quality_output = run_and_tee(
            quality_command,
            cwd=clone,
            environment=environment,
            log_path=quality_log_path,
        )
        repository_tests = parse_passed_tests(quality_output)
        if repository_tests < config["environment"]["minimum_repository_tests"]:
            raise RuntimeError("Clean quality gate ran fewer tests than required.")

        integration_command = [
            str(clean_python) if value == "python" else value
            for value in config["commands"]["integration_test"]
        ]
        integration_output = run_and_tee(
            integration_command,
            cwd=clone,
            environment=environment,
            log_path=integration_log_path,
        )
        integration_tests = parse_passed_tests(integration_output)
        if integration_tests != config["environment"]["required_integration_tests"]:
            raise RuntimeError("Unexpected clean integration-test count.")

        freeze = subprocess.check_output(
            [str(clean_python), "-m", "pip", "freeze", "--exclude-editable"],
            cwd=clone,
            env=environment,
            text=True,
        )
        freeze_path.parent.mkdir(parents=True, exist_ok=True)
        freeze_path.write_text(freeze, encoding="utf-8")
        tracked_status = command_output(
            ["git", "status", "--short", "--untracked-files=no"], clone
        )
        if tracked_status:
            raise RuntimeError(
                "Reproduction modified tracked files in the fresh clone."
            )

        report = {
            "protocol_version": PROTOCOL,
            "issue": 35,
            "started_at_utc": started.isoformat(),
            "completed_at_utc": datetime.now(UTC).isoformat(),
            "status": "pass",
            "source": {
                "remote_url": remote_url,
                "commit": source_commit,
                "branch": git["git.branch"],
                "initial_clone_clean": True,
                "tracked_files_unchanged_after_run": True,
            },
            "host": {
                "python": platform.python_version(),
                "platform": platform.platform(),
            },
            "isolated_environment": {
                "python": clean_version,
                "install_spec": install_spec,
                "package_location": package_location,
                "package_imported_from_venv": True,
                "system_site_packages": False,
                "pip_install_report_created": install_report.exists(),
                "resolved_package_count": len(
                    [line for line in freeze.splitlines() if line.strip()]
                ),
                "removed_sensitive_environment_variables": removed_environment,
            },
            "wheel": {
                "filename": wheel.name,
                "sha256": file_sha256(wheel),
            },
            "checks": {
                "quality_gate_passed": True,
                "repository_tests_passed": repository_tests,
                "integration_test_passed": True,
                "integration_tests_passed": integration_tests,
                "forbidden_runtime_paths_absent": True,
                "external_services_used": False,
                "production_snapshot_used": False,
                "locked_test_accessed": False,
            },
            "labels_included": False,
            "test_accessed": False,
            "evaluation_claim": False,
        }
        write_json(report_path, report)

    client, experiment_id = configure_tracking(
        tracking_uri=args.tracking_uri,
        experiment_name=config["tracking"]["experiment_name"],
    )
    client.set_experiment_tag(experiment_id, "stage", "pipeline")
    client.set_experiment_tag(experiment_id, "issue", "35")
    tags = {
        "project": "purchase-propensity-ml",
        "phase": "phase-4",
        "issue": "35",
        "run_stage": "clean_environment_reproduction",
        "reproduction_status": "pass",
        "source_commit": source_commit,
        "external_services_used": "false",
        "production_snapshot_used": "false",
        "test_accessed": "false",
        "evaluation_claim": "false",
        **git,
    }
    with mlflow.start_run(run_name="phase4_clean_environment", tags=tags) as run:
        run_id = run.info.run_id
        mlflow.log_params(
            {
                "protocol_version": PROTOCOL,
                "python_version": report["isolated_environment"]["python"],
                "install_spec": install_spec,
                "wheel_filename": report["wheel"]["filename"],
            }
        )
        mlflow.log_metrics(
            {
                "repository_tests_passed": repository_tests,
                "integration_tests_passed": integration_tests,
                "resolved_package_count": report["isolated_environment"][
                    "resolved_package_count"
                ],
            }
        )
        receipt = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "issue": 35,
            "protocol_version": PROTOCOL,
            "reproduction_run_id": run_id,
            "status": "pass",
            "source_commit": source_commit,
            "report_path": report_path.relative_to(ROOT).as_posix(),
            "report_sha256": file_sha256(report_path),
            "freeze_path": freeze_path.relative_to(ROOT).as_posix(),
            "freeze_sha256": file_sha256(freeze_path),
            "quality_log_path": quality_log_path.relative_to(ROOT).as_posix(),
            "quality_log_sha256": file_sha256(quality_log_path),
            "integration_log_path": integration_log_path.relative_to(ROOT).as_posix(),
            "integration_log_sha256": file_sha256(integration_log_path),
            "wheel_filename": report["wheel"]["filename"],
            "wheel_sha256": report["wheel"]["sha256"],
            "repository_tests_passed": repository_tests,
            "integration_tests_passed": integration_tests,
            "git": git,
            "labels_included": False,
            "test_accessed": False,
            "evaluation_claim": False,
        }
        write_json(receipt_path, receipt)
        for artifact in (
            config_path,
            report_path,
            receipt_path,
            freeze_path,
            quality_log_path,
            integration_log_path,
        ):
            mlflow.log_artifact(str(artifact), artifact_path="reproduction")

    print("Issue #35 clean-environment reproduction completed")
    print(f"MLflow run: {run_id}")
    print(f"Source commit: {source_commit}")
    print(f"Clean Python: {report['isolated_environment']['python']}")
    print(f"Repository tests: {repository_tests}")
    print(f"Integration tests: {integration_tests}")
    print(
        f"Resolved packages: {report['isolated_environment']['resolved_package_count']}"
    )
    print("External services used: false")
    print("Production snapshot used: false")
    print("Test accessed: false")
    print("Evaluation claim: false")


if __name__ == "__main__":
    main()
