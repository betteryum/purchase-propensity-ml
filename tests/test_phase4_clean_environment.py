from __future__ import annotations

import os

import pytest

from purchase_propensity.reproducibility.clean_environment import (
    parse_passed_tests,
    sanitized_environment,
)
from purchase_propensity.reproducibility.validate_clean_environment import (
    validate_report_payload,
)


def valid_report() -> dict:
    return {
        "protocol_version": "phase4-clean-environment-v1",
        "issue": 35,
        "status": "pass",
        "source": {
            "initial_clone_clean": True,
            "tracked_files_unchanged_after_run": True,
        },
        "isolated_environment": {
            "package_imported_from_venv": True,
            "system_site_packages": False,
        },
        "checks": {
            "quality_gate_passed": True,
            "repository_tests_passed": 209,
            "integration_test_passed": True,
            "integration_tests_passed": 1,
            "forbidden_runtime_paths_absent": True,
            "external_services_used": False,
            "production_snapshot_used": False,
            "locked_test_accessed": False,
        },
        "labels_included": False,
        "test_accessed": False,
        "evaluation_claim": False,
    }


def test_parse_passed_tests_handles_pytest_summary() -> None:
    assert parse_passed_tests("209 passed, 1 warning in 4.71s") == 209
    assert parse_passed_tests(". [100%]\n1 passed in 1.2s") == 1


def test_parse_passed_tests_rejects_missing_summary() -> None:
    with pytest.raises(ValueError, match="passed-test count"):
        parse_passed_tests("QUALITY_GATE=PASS")


def test_sanitized_environment_removes_authorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FINAL_TEST_AUTHORIZATION", "forbidden")
    environment, removed = sanitized_environment(["FINAL_TEST_AUTHORIZATION"])
    assert "FINAL_TEST_AUTHORIZATION" not in environment
    assert removed == ["FINAL_TEST_AUTHORIZATION"]
    assert environment["PYTHONNOUSERSITE"] == "1"
    assert os.environ["FINAL_TEST_AUTHORIZATION"] == "forbidden"


def test_valid_report_contract_passes() -> None:
    validate_report_payload(
        valid_report(),
        minimum_tests=209,
        required_integration_tests=1,
    )


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("checks", "quality_gate_passed", False),
        ("checks", "repository_tests_passed", 208),
        ("checks", "external_services_used", True),
        ("checks", "locked_test_accessed", True),
        ("isolated_environment", "package_imported_from_venv", False),
    ],
)
def test_invalid_reproduction_contract_fails(
    section: str,
    field: str,
    value: object,
) -> None:
    report = valid_report()
    report[section][field] = value
    with pytest.raises(ValueError):
        validate_report_payload(
            report,
            minimum_tests=209,
            required_integration_tests=1,
        )
