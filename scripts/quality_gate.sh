#!/usr/bin/env bash
set -euo pipefail

repository_root="$(git rev-parse --show-toplevel)"
cd "$repository_root"

echo '=== Ruff lint ==='
ruff check --output-format=github .

echo
echo '=== Ruff format ==='
ruff format --check .

echo
echo '=== Pytest ==='
pytest

echo
echo 'QUALITY_GATE=PASS'

