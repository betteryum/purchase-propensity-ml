from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
ROADMAP = ROOT / "ROADMAP.md"


def replace_once(text: str, old: str, new: str, *, label: str) -> str:
    count = text.count(old)
    if count == 0 and new in text:
        return text
    if count != 1:
        raise RuntimeError(f"Expected exactly one {label}; found {count}.")
    return text.replace(old, new, 1)


def update_readme(text: str) -> str:
    text = replace_once(
        text,
        "| Phase 4 — Production-Style Batch Pipeline | Next | Package the frozen model into a testable batch workflow |",
        "| Phase 4 — Production-Style Batch Pipeline | Complete | Packaged the frozen model into a tested, monitored batch workflow |",
        label="Phase 4 status row",
    )
    text = replace_once(
        text,
        "Phase 4 will convert the frozen workflow into a configuration-driven, testable,\n"
        "and monitored batch-scoring pipeline.",
        "Phase 4 converted the frozen workflow into a configuration-driven, testable,\n"
        "and monitored batch-scoring pipeline. See\n"
        "[the Phase 4 closeout](docs/phases/phase-4-closeout.md) for the evidence,\n"
        "incidents, and remaining operational boundaries.",
        label="Phase 4 reproducibility paragraph",
    )

    old_next = """## Next Step

Phase 4 builds a production-style weekly batch workflow around the frozen model:

1. configuration-driven training and reproduction;
2. a single preprocessing-plus-model artifact;
3. point-in-time scoring inputs;
4. batch scoring;
5. versioned prediction output;
6. automated tests and CI;
7. monitoring and clean-environment reproduction.

The project deliberately uses batch scoring instead of a real-time endpoint
because the business decision is a weekly marketing list.
"""
    new_next = """## Next Step

Phase 5 packages the completed system for independent review:

1. finalize the README and repository navigation;
2. publish architecture and results diagrams;
3. write the model card and reproduction guide;
4. prepare interview notes and evidence-based resume bullets;
5. run a portfolio-readiness audit and publish version 1.0.

Phase 5 is a communication and release phase. It does not reopen model selection,
access the consumed final test, or create new performance claims.
"""
    return replace_once(text, old_next, new_next, label="README Next Step section")


def update_roadmap(text: str) -> str:
    start = text.find("## Phase 4 — Production-Style Batch Pipeline")
    end = text.find("## Phase 5 — Portfolio Release")
    if start < 0 or end < 0 or end <= start:
        raise RuntimeError("Could not locate the Phase 4 roadmap section.")

    current = text[start:end]
    if "**Status:** Complete" in current and "phase-4-closeout.md" in current:
        return text

    replacement = """## Phase 4 — Production-Style Batch Pipeline

**Status:** Complete — closed 2026-11-07  
**Closeout:** [Phase 4 closeout](docs/phases/phase-4-closeout.md)

### Goal

Convert the selected workflow into a testable batch scoring pipeline without
reopening model selection or accessing the consumed final test.

### Delivered

- Configuration-driven training on the permitted fit splits
- One hash-verified preprocessing-plus-model artifact
- Deterministic, label-free batch scoring
- Versioned and idempotent BigQuery prediction output
- Feature-logic unit tests and synthetic train-to-score integration tests
- Read-only GitHub Actions continuous integration
- Pre-label data, feature, prediction, and lineage monitoring
- Non-editable wheel reproduction in a clean Python environment
- Incident records for publishing, quality-gate, and path-resolution failures

### Completion Evidence

- All Issues #27–#35 passed independent acceptance audits and were closed.
- The shared Ruff, format, and pytest quality gate passes locally and in CI.
- Operational receipts record artifact, batch, Git, schema, and MLflow lineage.
- Scoring and monitoring evidence contain no labels and do not access test.
- Clean-environment reproduction uses no external services or production data.
- Limitations and deferred production concerns are explicit in the closeout.

---

"""
    return text[:start] + replacement + text[end:]


def write_if_changed(path: Path, content: str) -> None:
    normalized = (
        "\n".join(line.rstrip() for line in content.rstrip().splitlines()) + "\n"
    )
    if path.read_text(encoding="utf-8") != normalized:
        path.write_text(normalized, encoding="utf-8")
        print(f"Updated: {path.relative_to(ROOT)}")
    else:
        print(f"Already current: {path.relative_to(ROOT)}")


def main() -> None:
    write_if_changed(README, update_readme(README.read_text(encoding="utf-8")))
    write_if_changed(ROADMAP, update_roadmap(ROADMAP.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
