from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

SCORING_PROTOCOL = "phase4-batch-scoring-v1"
SMOKE_INPUT_PROTOCOL = "phase4-scoring-smoke-input-v1"


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_scoring_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if config.get("version") != SCORING_PROTOCOL:
        raise ValueError("Scoring config has an unexpected protocol version.")
    if config.get("issue") != 29:
        raise ValueError("Scoring config is not assigned to Issue #29.")
    top_fraction = float(config["ranking"]["top_fraction"])
    if not 0.0 < top_fraction <= 1.0:
        raise ValueError("ranking.top_fraction must be in (0, 1].")
    return config


def canonical_fingerprint(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
