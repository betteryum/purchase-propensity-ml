from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / ".gitignore"
ENTRIES = [
    "reports/metrics/final_validation_scorecard.json",
    "reports/metrics/final_validation_scorecard.csv",
    "reports/metrics/final_model_manifest.json",
]


def main() -> None:
    lines = PATH.read_text(encoding="utf-8").splitlines() if PATH.exists() else []
    for entry in ENTRIES:
        if entry not in lines:
            lines.append(entry)
    PATH.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print("Issue #25 runtime evidence is ignored by Git and retained in MLflow.")


if __name__ == "__main__":
    main()
